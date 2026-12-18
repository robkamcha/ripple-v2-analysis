"""Time N evaluations of a ripple waveform on GPU.

Counterpart to ``lal_timing.py``. Both draw the same parameter sets from
``params.build_params`` and record a fingerprint of them, so the merge step can
verify the two backends really did the same work.

Why this exists rather than just calling ``ripple-benchmark`` from ripple-dev: at
N = 1e6 the batched output alone is roughly 260 GB (1e6 waveforms x ~8190 bins x
complex128 x 2 polarizations). Upstream's OOM fallback halves ``batch_size`` from
1e6 and recompiles at each step, paying a dozen full JIT compilations before it
finds a size that fits. This script sizes the chunk up front from the device's
reported free memory, compiles once, and reuses that executable for every chunk.
"""

import argparse
import json
import logging
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import jax


def _configure_jax(argv) -> None:
    """Apply precision and platform settings before the JAX backend initialises.

    ``jax_enable_x64`` and ``jax_platform_name`` are only honoured if set before
    anything creates an array, which rules out doing this after the real argument
    parser runs -- importing ``ripplegw`` alone is enough to lock them in. Hence the
    throwaway pre-parser over the same flags.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--precision", choices=["float32", "float64"], default="float64")
    pre.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    known, _ = pre.parse_known_args(argv)
    jax.config.update("jax_enable_x64", known.precision == "float64")
    if known.device == "cpu":
        jax.config.update("jax_platform_name", "cpu")


_configure_jax(sys.argv[1:])

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

import ripplegw  # noqa: E402
from params import (  # noqa: E402
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_F_REF,
    DEFAULT_SEED,
    Grid,
    build_params,
    check_cbc,
    default_duration,
    fingerprint,
)
from bench_utils import get_device_name, get_git_hash  # noqa: E402

logger = logging.getLogger(__name__)

# Ceiling on the chunk size regardless of available memory. Beyond ~10k waveforms
# per chunk the GPU is already saturated, and larger chunks only lengthen
# compilation and coarsen the OOM fallback.
DEFAULT_CHUNK_CAP = 10_000


def _is_oom(exc: Exception) -> bool:
    msg = str(exc)
    return "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg


def plan_chunk_size(grid: Grid, n_waveforms: int, itemsize: int, fraction: float) -> int:
    """Choose how many waveforms to evaluate per compiled call.

    Sized from the device's reported free memory. Falls back to the cap when
    ``memory_stats`` is unavailable, which is the case on the CPU backend.
    """
    per_waveform = grid.n_bins * itemsize * 2 * 2  # 2 polarizations, output + scratch
    device = jax.devices()[0]
    try:
        stats = device.memory_stats() or {}
        free = stats["bytes_limit"] - stats["bytes_in_use"]
    except (AttributeError, KeyError, TypeError):
        logger.info("Device reports no memory stats; using chunk cap %d", DEFAULT_CHUNK_CAP)
        return min(DEFAULT_CHUNK_CAP, n_waveforms)

    budget = int(free * fraction)
    chunk = max(1, budget // per_waveform)
    logger.info(
        "Free device memory %.2f GB, %.1f kB per waveform -> chunk %d (cap %d)",
        free / 1e9, per_waveform / 1e3, chunk, DEFAULT_CHUNK_CAP,
    )
    return int(min(chunk, DEFAULT_CHUNK_CAP, n_waveforms))


def _pad_to(params: dict, chunk_size: int) -> tuple[dict, int]:
    """Pad the batch so every chunk has identical shape.

    A ragged final chunk would trigger a second compilation for the sake of a few
    waveforms. Padding repeats earlier parameter sets; ``n_padded`` records how many
    extra evaluations that cost, so the reported per-waveform time can be read
    against the real N.
    """
    n = len(next(iter(params.values())))
    remainder = n % chunk_size
    if remainder == 0:
        return params, 0
    n_pad = chunk_size - remainder
    padded = {k: np.concatenate([v, v[:n_pad]]) for k, v in params.items()}
    return padded, n_pad


def _compile(waveform, axis, sample_chunk):
    """Ahead-of-time compile one chunked, vmapped evaluation."""
    single = lambda p: waveform(axis, p)  # noqa: E731
    return jax.jit(jax.vmap(single)).lower(sample_chunk).compile()


def _run_pass(compiled, chunks) -> float:
    """Evaluate every chunk once; return elapsed wall seconds."""
    start = time.perf_counter()
    for chunk in chunks:
        result = compiled(chunk)
        result["p"].block_until_ready()
        result["c"].block_until_ready()
        result = None  # release device memory before the next chunk
    return time.perf_counter() - start


def run(args) -> dict:
    metadata = check_cbc(args.waveform)
    # 32 s for BBH, 128 s for BNS unless --duration says otherwise.
    duration = args.duration if args.duration else default_duration(args.waveform)
    grid = Grid(
        f_min=args.f_min, f_max=args.f_max, duration=duration, f_ref=args.f_ref
    )
    dtype = np.float64 if args.precision == "float64" else np.float32
    itemsize = 16 if args.precision == "float64" else 8  # complex128 vs complex64

    logger.info("=" * 60)
    logger.info("ripple timing: %s", args.waveform)
    logger.info("=" * 60)
    logger.info("JAX %s, devices: %s", jax.__version__, jax.devices())
    logger.info("Backend: %s, x64: %s", jax.default_backend(), jax.config.jax_enable_x64)
    logger.info("N waveforms: %d, runs: %d", args.n_waveforms, args.n_runs)
    logger.info("Grid: %s", grid.as_dict())

    host_params = build_params(
        args.waveform, args.n_waveforms, seed=args.seed, f_ref=args.f_ref
    )
    params_fingerprint = fingerprint(host_params)
    logger.info("Parameter fingerprint: %s", params_fingerprint)

    waveform = ripplegw.waveform(args.waveform, f_ref=args.f_ref)
    axis = jax.numpy.asarray(grid.axis, dtype=dtype)

    chunk_size = args.chunk_size or plan_chunk_size(
        grid, args.n_waveforms, itemsize, args.memory_fraction
    )

    while True:
        padded, n_padded = _pad_to(host_params, chunk_size)
        n_chunks = len(next(iter(padded.values()))) // chunk_size
        logger.info(
            "Chunking: %d x %d (%d padded evaluations)", n_chunks, chunk_size, n_padded
        )
        chunks = [
            {k: jax.numpy.asarray(v[i * chunk_size : (i + 1) * chunk_size], dtype=dtype)
             for k, v in padded.items()}
            for i in range(n_chunks)
        ]
        try:
            logger.info("Compiling...")
            compile_start = time.perf_counter()
            compiled = _compile(waveform, axis, chunks[0])
            compile_time = time.perf_counter() - compile_start
            logger.info("Compiled in %.2f s; first (warm-up) pass...", compile_time)
            first_run_time = _run_pass(compiled, chunks)
            break
        except Exception as exc:
            if not _is_oom(exc) or chunk_size == 1:
                raise
            chunk_size = max(1, chunk_size // 2)
            logger.warning("OOM; retrying with chunk_size=%d", chunk_size)
            del chunks

    logger.info("First pass: %.3f s. Timed runs (%d):", first_run_time, args.n_runs)
    exec_times = []
    for i in range(args.n_runs):
        elapsed = _run_pass(compiled, chunks)
        exec_times.append(elapsed)
        logger.info("  run %d: %.4f s", i + 1, elapsed)

    times = np.array(exec_times)
    mean_exec = float(times.mean())
    std_exec = float(times.std(ddof=1)) if len(times) > 1 else 0.0

    logger.info("-" * 60)
    logger.info("Mean: %.4f s (+/- %.4f)", mean_exec, std_exec)
    logger.info("Per waveform: %.6f ms", mean_exec / args.n_waveforms * 1000)
    logger.info("Throughput: %.1f waveforms/s", args.n_waveforms / mean_exec)

    return {
        "backend": "ripple",
        "waveform": args.waveform,
        "device": args.device,
        "device_name": get_device_name(),
        "jax_backend": jax.default_backend(),
        "precision": args.precision,
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "n_waveforms": args.n_waveforms,
        "n_runs": args.n_runs,
        "seed": args.seed,
        "params_fingerprint": params_fingerprint,
        "waveform_metadata": metadata,
        **grid.as_dict(),
        "chunk_size": chunk_size,
        "n_chunks": n_chunks,
        "n_padded": n_padded,
        "compile_time_s": compile_time,
        "first_run_time_s": first_run_time,
        "timed_run_times_s": [float(t) for t in exec_times],
        "mean_execution_time_s": mean_exec,
        "std_execution_time_s": std_exec,
        "min_execution_time_s": float(times.min()),
        "max_execution_time_s": float(times.max()),
        "time_per_waveform_ms": mean_exec / args.n_waveforms * 1000,
        "time_per_waveform_std_ms": std_exec / args.n_waveforms * 1000,
        "waveforms_per_second": args.n_waveforms / mean_exec,
        "waveforms_per_second_std": args.n_waveforms * std_exec / mean_exec**2,
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "jax_version": jax.__version__,
        "ripplegw_version": ripplegw.__version__,
        "git_hash": get_git_hash(),
        "timestamp": datetime.now(UTC).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Time N evaluations of a ripple waveform (GPU by default).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("waveform", choices=sorted(ripplegw.list_waveforms(source_type="cbc")))
    parser.add_argument("--n-waveforms", type=int, default=int(1e6))
    parser.add_argument("--n-runs", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--precision", choices=["float32", "float64"], default="float64")
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Segment length in seconds (default: 32 for BBH, 128 for BNS)",
    )
    parser.add_argument("--f-min", type=float, default=DEFAULT_F_MIN)
    parser.add_argument("--f-max", type=float, default=DEFAULT_F_MAX)
    parser.add_argument("--f-ref", type=float, default=DEFAULT_F_REF)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--chunk-size", type=int, default=None,
        help="Waveforms per compiled call (default: sized from free device memory)",
    )
    parser.add_argument(
        "--memory-fraction", type=float, default=0.8,
        help="Fraction of free device memory the chunk planner may use",
    )
    parser.add_argument("--outdir", type=str, default=str(Path(__file__).parent / "results"))
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = run(args)

    if args.output:
        path = Path(args.output)
    else:
        tag = results["duration_tag"]
        path = (Path(args.outdir) / results["device_name"]
                / f"{args.waveform}_{tag}_ripple.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    logger.info("Results written to %s", path)


if __name__ == "__main__":
    main()
