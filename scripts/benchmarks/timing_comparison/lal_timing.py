"""Time N evaluations of a LALSuite waveform on CPU, across many threads.

Counterpart to ``ripple_timing.py``. Draws the same parameter sets from
``params.build_params`` and records the same fingerprint.

LAL releases the GIL inside its C waveform routines, so a ``ThreadPoolExecutor``
gets real parallelism without the pickling cost a process pool would pay on every
parameter set. Two numbers are reported:

- ``total_wall_time_s`` -- how long the whole N took on ``n_threads`` cores.
- ``aggregate_cpu_time_s`` -- the sum of the individual per-block durations, i.e.
  the equivalent single-CPU runtime.

The single-core figure is measured rather than derived as ``wall x n_threads``,
because that product silently absorbs scheduler overhead and memory-bandwidth
contention into what looks like waveform cost. ``parallel_efficiency`` reports the
gap between the two explicitly.
"""

import argparse
import json
import logging
import os
import platform
import multiprocessing as mp
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import lal_backend  # noqa: E402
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
    row,
)

logger = logging.getLogger(__name__)

# Indices per work unit. Large enough that per-future overhead is negligible even
# for the cheapest approximant, small enough that --max-seconds can stop promptly
# and that threads stay balanced when per-waveform cost varies with total mass.
DEFAULT_BLOCK_SIZE = 2000

WARMUP_CALLS = 50


def cpu_model() -> str:
    """The CPU model string, so results from different clusters stay comparable."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return platform.processor() or "unknown"
    match = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else platform.processor() or "unknown"


def _evaluate_block(waveform, params, grid, start, stop):
    """Evaluate parameter sets ``[start, stop)``; return (n_done, n_failed, seconds).

    The returned ``COMPLEX16FrequencySeries`` pair is dropped immediately -- at 1e6
    waveforms, retaining even a fraction of them would exhaust the node's memory.
    """
    n_failed = 0
    t0 = time.perf_counter()
    for i in range(start, stop):
        try:
            lal_backend.generate(waveform, row(params, i), grid)
        except Exception:
            n_failed += 1
    return stop - start, n_failed, time.perf_counter() - t0


# Inputs of the process-pool workers. Set in the parent just before the pool forks, so
# every worker inherits them rather than unpickling a 1e6-row dict on every block.
_WAVEFORM = None
_PARAMS = None
_GRID = None


def _noop() -> None:
    """Submitted once per worker so every process exists before the clock starts."""


def _evaluate_block_global(start, stop):
    """Process-pool entry point: ``_evaluate_block`` on the inherited globals."""
    return _evaluate_block(_WAVEFORM, _PARAMS, _GRID, start, stop)


def run(args) -> dict:
    global _WAVEFORM, _PARAMS, _GRID
    if not lal_backend.available():
        raise RuntimeError(f"lalsuite is not importable: {lal_backend.IMPORT_ERROR}")

    metadata = check_cbc(args.waveform)
    if not lal_backend.supports(args.waveform):
        raise ValueError(
            f"No LAL approximant registered for {args.waveform!r}; "
            f"known: {sorted(lal_backend.APPROXIMANT_NAMES)}"
        )

    # 32 s for BBH, 128 s for BNS unless --duration says otherwise.
    duration = args.duration if args.duration else default_duration(args.waveform)
    grid = Grid(
        f_min=args.f_min, f_max=args.f_max, duration=duration, f_ref=args.f_ref
    )
    n_threads = args.n_threads or len(os.sched_getaffinity(0))

    logger.info("=" * 60)
    logger.info("LAL timing: %s", args.waveform)
    logger.info("=" * 60)
    logger.info("CPU: %s", cpu_model())
    logger.info("Executor: %s pool, %d workers (affinity: %d cores)",
                args.executor, n_threads, len(os.sched_getaffinity(0)))
    logger.info("N waveforms: %d", args.n_waveforms)
    logger.info("Grid: %s", grid.as_dict())

    params = build_params(
        args.waveform, args.n_waveforms, seed=args.seed, f_ref=args.f_ref
    )
    params_fingerprint = fingerprint(params)
    logger.info("Parameter fingerprint: %s", params_fingerprint)

    # Warm up: LAL builds internal lookup tables on first use of an approximant,
    # and that one-off cost would otherwise land in the first block's timing.
    n_warmup = min(WARMUP_CALLS, args.n_waveforms)
    logger.info("Warm-up: %d calls...", n_warmup)
    _evaluate_block(args.waveform, params, grid, 0, n_warmup)

    blocks = [
        (start, min(start + args.block_size, args.n_waveforms))
        for start in range(0, args.n_waveforms, args.block_size)
    ]
    logger.info("Dispatching %d blocks of up to %d...", len(blocks), args.block_size)

    n_completed = 0
    n_failed = 0
    aggregate_cpu_time = 0.0
    truncated = False

    if args.executor == "process":
        # LAL calls hold the GIL for part of their runtime, so a thread pool stops
        # scaling once a call is short (a few ms at 4 s). Processes do not share a
        # GIL. fork, not spawn: workers inherit the warmed-up LAL state and params.
        _WAVEFORM, _PARAMS, _GRID = args.waveform, params, grid
        context = mp.get_context("fork")
        pool = ProcessPoolExecutor(max_workers=n_threads, mp_context=context)
        # A fork from a multithreaded parent (JAX is imported) can deadlock; fail
        # loudly rather than eating the whole walltime.
        for ready in [pool.submit(_noop) for _ in range(n_threads)]:
            ready.result(timeout=args.pool_startup_timeout)
        submit = lambda start, stop: pool.submit(_evaluate_block_global, start, stop)  # noqa: E731
    else:
        pool = ThreadPoolExecutor(max_workers=n_threads)
        submit = lambda start, stop: pool.submit(  # noqa: E731
            _evaluate_block, args.waveform, params, grid, start, stop
        )

    wall_start = time.perf_counter()
    with pool:
        futures = [submit(start, stop) for start, stop in blocks]
        for index, future in enumerate(futures):
            if args.max_seconds and time.perf_counter() - wall_start > args.max_seconds:
                # Cancel what has not started; already-running blocks still finish,
                # so the recorded n_completed stays truthful.
                truncated = True
                for pending in futures[index:]:
                    pending.cancel()
                logger.warning(
                    "--max-seconds budget (%.0f s) exhausted after %d/%d blocks",
                    args.max_seconds, index, len(blocks),
                )
                break
            done, failed, seconds = future.result()
            n_completed += done
            n_failed += failed
            aggregate_cpu_time += seconds
    total_wall_time = time.perf_counter() - wall_start

    if n_completed == 0:
        raise RuntimeError("No waveforms completed; nothing to report.")

    wall_per_wf_ms = total_wall_time / n_completed * 1000
    single_per_wf_ms = aggregate_cpu_time / n_completed * 1000
    efficiency = aggregate_cpu_time / (total_wall_time * n_threads)

    logger.info("-" * 60)
    logger.info("Completed: %d (%d failed)", n_completed, n_failed)
    logger.info("Total wall time (%d workers): %.2f s", n_threads, total_wall_time)
    logger.info("Aggregate CPU time (single-core equivalent): %.2f s", aggregate_cpu_time)
    logger.info("Per waveform, wall:        %.4f ms", wall_per_wf_ms)
    logger.info("Per waveform, single core: %.4f ms", single_per_wf_ms)
    logger.info("Throughput: %.1f/s parallel, %.1f/s single core",
                n_completed / total_wall_time, n_completed / aggregate_cpu_time)
    logger.info("Parallel efficiency: %.2f", efficiency)

    return {
        "backend": "lal",
        "waveform": args.waveform,
        "approximant": lal_backend.APPROXIMANT_NAMES[args.waveform],
        "device": "cpu",
        "n_waveforms": args.n_waveforms,
        "n_completed": n_completed,
        "n_failed": n_failed,
        "truncated": truncated,
        "executor": args.executor,
        "n_threads": n_threads,
        "block_size": args.block_size,
        "n_warmup": n_warmup,
        "seed": args.seed,
        "params_fingerprint": params_fingerprint,
        "waveform_metadata": metadata,
        **grid.as_dict(),
        "total_wall_time_s": total_wall_time,
        "aggregate_cpu_time_s": aggregate_cpu_time,
        "wall_time_per_waveform_ms": wall_per_wf_ms,
        "single_core_time_per_waveform_ms": single_per_wf_ms,
        "waveforms_per_second": n_completed / total_wall_time,
        "waveforms_per_second_single_core": n_completed / aggregate_cpu_time,
        "parallel_efficiency": efficiency,
        "cpu_model": cpu_model(),
        "n_cores_available": len(os.sched_getaffinity(0)),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "lalsuite_version": lal_backend.lalsuite_version(),
        "timestamp": datetime.now(UTC).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Time N evaluations of a LALSuite waveform across CPU cores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("waveform", choices=sorted(lal_backend.APPROXIMANT_NAMES))
    parser.add_argument("--n-waveforms", type=int, default=int(1e6))
    parser.add_argument(
        "--n-threads", type=int, default=None,
        help="Worker threads (default: the job's CPU affinity)",
    )
    parser.add_argument(
        "--executor", choices=["thread", "process"], default="process",
        help="Worker pool type; --n-threads sets its size either way. LAL holds the GIL for "
             "part of each call, so a 'thread' pool overstates the time per core.",
    )
    parser.add_argument(
        "--pool-startup-timeout", type=float, default=300.0,
        help="Seconds to wait for every process worker to come up (process pool only)",
    )
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument(
        "--max-seconds", type=float, default=None,
        help="Stop dispatching after this many seconds and report partial coverage, "
             "rather than being killed at walltime with nothing written",
    )
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Segment length in seconds (default: 32 for BBH, 128 for BNS)",
    )
    parser.add_argument("--f-min", type=float, default=DEFAULT_F_MIN)
    parser.add_argument("--f-max", type=float, default=DEFAULT_F_MAX)
    parser.add_argument("--f-ref", type=float, default=DEFAULT_F_REF)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--outdir", type=str, default=str(Path(__file__).parent / "results"))
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = run(args)

    if args.output:
        path = Path(args.output)
    else:
        tag = results["duration_tag"]
        path = Path(args.outdir) / "cpu" / f"{args.waveform}_{tag}_lal.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    logger.info("Results written to %s", path)


if __name__ == "__main__":
    main()
