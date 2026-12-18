"""ripple vs LAL mismatch, maximised over coalescence time and phase, with pycbc.

The paper's accuracy run uses ripple's test-suite
overlap loss, ``1 - Re<h1|h2> / sqrt(<h1|h1><h2|h2>)`` with **no** maximisation: it
asks whether ripple reproduces LAL's waveform exactly, time and phase included. This
script adds the conventional match on the same draws, from ``pycbc.filter.match``,

    1 - max_{t_c, phi_c} |<h1 | h2 exp(2 pi i f t_c)>| / sqrt(<h1|h1><h2|h2>),

per polarisation, alongside the unmaximised loss, so the two can be compared draw by
draw. Neither ripple (its ``get_match_arr`` was removed in Feb 2026) nor bilby
(``bilby.gw.utils.overlap`` is unmaximised) provides a maximised match.

Everything that defines the comparison is imported from ripple's own test suite
(``tests/`` of the ripple checkout given by ``--ripple-src``), not copied: the parameter
sampler (``random_params_batch``, seed 42), the grid (``default_grid``: 5 Hz to 2048 Hz
at 32 s for BBH, to 4096 Hz at 128 s for BNS, f_ref = 5 Hz), the LAL call flags
(``LALBackend``), the ET-D PSD, the Nyquist mask and the unmaximised metrics.

pycbc. phi_c is the modulus of the complex SNR, t_c its peak over an inverse FFT of
length 2 f_u T (sample spacing 1 / (2 f_u): 244 us for BBH, 122 us for BNS).
``mm_*`` use ``subsample_interpolation=True`` (a quadratic fit through the three
samples around the peak), ``mmgrid_*`` the bare grid peak. ``olpc_*`` is pycbc's
unmaximised ``overlap_cplx``, the like-for-like baseline: same sums, same arithmetic.
All three are ``1 - x`` with x near 1, so they share a floor of ~1e-16.

``ol_dist_*`` are the unmaximised loss in distance form, 0.5 ||x - y||^2 of the
normalised, whitened series: equal to 1 - overlap, without the ~1e-16 floor.

``mmol_*`` are the test suite's ``overlap_loss``, the definition behind ``ol_*``, applied
after shifting LAL by the best t_c and phi_c. pycbc's quadratic fit does not reach that
optimum when it falls between samples, so it is located separately (``TcPhicOptimiser``).

One process per worker (``spawn``): each compiles ripple once per model, then
evaluates LAL and ripple for one draw at a time. Finished draws are appended to
``<stem>.csv.partial``, so a stopped run resumes where it left off.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- setup


def _bootstrap(ripple_src: str) -> None:
    """Make ``tests.*`` importable and turn on float64 before ripple is imported."""
    if ripple_src not in sys.path:
        sys.path.insert(0, ripple_src)
    import jax

    jax.config.update("jax_enable_x64", True)


def _setup_model(name: str):
    """Waveform, grid and parameter draw, exactly as ``run_overlap_test`` builds them."""
    import ripplegw
    from tests.cross_validation.runner import anchor_to_band_edge, default_grid

    wf = ripplegw.waveform(name, f_ref=5.0)
    grid = default_grid(wf)
    wf = anchor_to_band_edge(wf, grid)
    return wf, grid


def _models(selection: list[str]) -> list[str]:
    import ripplegw
    from tests.cross_validation.reference import get_backend

    lal = get_backend("lal")
    available = [n for n in ripplegw.list_waveforms(domain="FD") if lal.supports(n)]
    if selection == ["all"]:
        return available
    unknown = [n for n in selection if n not in available]
    if unknown:
        raise SystemExit(f"not an FD model LAL supports: {unknown}. Available: {available}")
    return selection


# ------------------------------------------------------------------- the metric


class PycbcScorer:
    """pycbc's match and overlap on the test grid. Built once per worker per model.

    pycbc wants one-sided series that start at f = 0, so the grid values go into bins
    n = f / df of a series of length f_u T + 1, the rfft length of a T-second series
    sampled at 2 f_u. Bins off the grid, and the two Nyquist-masked ones, are zero in
    both waveforms; the PSD there is 1 only to keep 0/0 out of pycbc's sums.
    """

    def __init__(self, freqs: np.ndarray, psd: np.ndarray, mask: np.ndarray, df: float,
                 f_u: float):
        from pycbc.types import FrequencySeries

        self.df, self.T = df, 1.0 / df
        self.n = np.rint(freqs / df).astype(np.int64)
        self.N = int(round(f_u / df)) + 1
        self.mask = mask
        full = np.ones(self.N)
        full[self.n] = psd
        self.psd = FrequencySeries(full, delta_f=df)

    def _series(self, h):
        from pycbc.types import FrequencySeries

        full = np.zeros(self.N, dtype=complex)
        full[self.n] = h * self.mask
        return FrequencySeries(full, delta_f=self.df)

    def score(self, h1, h2) -> dict:
        """Loss of h1 (ripple) against h2 (LAL), unmaximised and maximised."""
        from pycbc.filter import match, overlap_cplx

        a, b = self._series(h1), self._series(h2)
        ov = overlap_cplx(a, b, psd=self.psd, normalized=True)
        m, idx, phi = match(a, b, psd=self.psd, subsample_interpolation=True,
                            return_phase=True)
        m_grid, _ = match(a, b, psd=self.psd)
        t = float(idx) * self.T / (2 * (self.N - 1))
        if t >= self.T / 2:
            t -= self.T
        return {"olpc": 1.0 - float(ov.real), "mm": 1.0 - float(m),
                "mmgrid": 1.0 - float(m_grid), "tc": t, "phic": float(phi)}


class TcPhicOptimiser:
    """The t_c, phi_c that maximise Re<h1 | h2 exp(i (2 pi f t_c + phi_c))>.

    This only locates the optimum; the loss there is then evaluated by the caller. phi_c is
    analytic, and t_c is a bounded Brent search within one pycbc sample of its peak. The
    search minimises 0.5 ||x - y'||^2 of the normalised, whitened series (trapezoid
    weights, as in the test metric), which equals 1 - overlap but is not limited to
    ~1e-16, so rounding noise does not stall it. The offset from the starting point is
    searched, not t_c itself, because Brent's tolerance is relative to its variable.
    """

    def __init__(self, freqs: np.ndarray, psd: np.ndarray, mask: np.ndarray, dt: float):
        w = np.zeros_like(freqs)
        half = 0.5 * np.diff(freqs)
        w[:-1] += half
        w[1:] += half
        self.u = np.sqrt(4 * w / psd) * mask
        self.omega, self.dt = 2 * np.pi * freqs, dt

    def distance(self, h1, h2) -> float:
        """Unmaximised loss of h1 against h2 in distance form."""
        x, y = self.u * h1, self.u * h2
        d = x / np.linalg.norm(x) - y / np.linalg.norm(y)
        return float(0.5 * np.vdot(d, d).real)

    def shift(self, h1, h2, t0: float) -> tuple[np.ndarray, float]:
        """h2 shifted onto h1, and the t_c used. t0 is a guess within dt of the peak."""
        from scipy.optimize import minimize_scalar

        x, y = self.u * h1, self.u * h2
        x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
        cross = np.conj(x) * y

        def at(t):
            rot = np.exp(1j * self.omega * t)
            rot *= np.exp(-1j * np.angle(cross @ rot))
            d = x - y * rot
            return 0.5 * np.vdot(d, d).real, rot

        res = minimize_scalar(lambda s: at(t0 + s)[0], bounds=(-self.dt, self.dt),
                              method="bounded", options={"xatol": 1e-15})
        # t_c = 0 as a safeguard: never worse than not shifting in time at all.
        t = min((t0 + float(res.x), 0.0), key=lambda v: at(v)[0])
        return h2 * at(t)[1], t


# ---------------------------------------------------------------- mode removal
#
# --drop-modes removes higher modes from XHM and XPHM on both sides, without touching
# any other setting. ripple: every XHM/XPHM mode comes out of
# XLALSimIMRPhenomXHMGethlmModes and is then summed, so returning a dropped mode as
# zeros removes exactly that term (adding zero leaves the other bits unchanged). LAL: the
# backend's own calls go through a proxy of lalsimulation that skips activating a
# dropped mode in XPHM's mode array, and gives XHM (called with no LAL dict, i.e. LAL's
# defaults) a mode array of its default modes minus the dropped ones. XHM needs both
# (l, m) and (l, -m) switched on: a positive-m-only array is not LAL's default, and
# changes the waveform by O(1). A dropped mode is dropped for both signs of m.

MODE_MODELS = ("IMRPhenomXHM", "IMRPhenomXPHM")
XHM_DEFAULT_MODES = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4)]


def _parse_modes(specs: list[str]) -> list[tuple[int, int]]:
    """``["32", "44"]`` -> ``[(3, 2), (4, 4)]``."""
    return [(int(s[0]), int(s[1:])) for s in specs]


class _LalsimWithoutModes:
    """lalsimulation, except that the modes in ``drop`` are never switched on."""

    def __init__(self, real, drop):
        self._real, self._drop = real, set(drop)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def SimInspiralModeArrayActivateMode(self, mode_array, ell, emm):
        if (ell, abs(emm)) in self._drop:
            return mode_array
        return self._real.SimInspiralModeArrayActivateMode(mode_array, ell, emm)

    def SimInspiralChooseFDWaveform(self, *args):
        args = list(args)
        if args[-1] == self._real.IMRPhenomXHM:
            import lal

            laldict = args[-2] if args[-2] is not None else lal.CreateDict()
            mode_array = self._real.SimInspiralCreateModeArray()
            for ell, emm in XHM_DEFAULT_MODES:
                self.SimInspiralModeArrayActivateMode(mode_array, ell, emm)
                self.SimInspiralModeArrayActivateMode(mode_array, ell, -emm)
            self._real.SimInspiralWaveformParamsInsertModeArray(laldict, mode_array)
            args[-2] = laldict
        return self._real.SimInspiralChooseFDWaveform(*args)


def _drop_modes(drop: list[tuple[int, int]]) -> None:
    import jax.numpy as jnp
    import tests.cross_validation.reference.lal as lal_ref
    from ripplegw.waveforms.cbc.IMRPhenomX import IMRPhenomXHM as xhm
    from ripplegw.waveforms.cbc.IMRPhenomX import IMRPhenomXPHM as xphm

    original = xhm.XLALSimIMRPhenomXHMGethlmModes

    def without(*a, **k):
        hlm = original(*a, **k)
        return {lm: jnp.zeros_like(h) if lm in drop else h for lm, h in hlm.items()}

    xhm.XLALSimIMRPhenomXHMGethlmModes = without
    xphm.XLALSimIMRPhenomXHMGethlmModes = without
    lal_ref.lalsim = _LalsimWithoutModes(lal_ref.lalsim, drop)


def _tag(drop: list[tuple[int, int]]) -> str:
    return "".join(f"_no{ell}{emm}" for ell, emm in drop)


# ----------------------------------------------------------------------- worker

_W: dict = {}


def _worker_init(ripple_src: str, name: str, drop: list[tuple[int, int]]) -> None:
    _bootstrap(ripple_src)
    import jax
    import jax.numpy as jnp
    from tests.cross_validation.reference import get_backend
    from tests.cross_validation.runner import load_psd
    from tests.helpers.metrics import get_nyquist_mask

    if drop:
        _drop_modes(drop)
    wf, grid = _setup_model(name)
    psd_freqs, psd_vals = load_psd()
    # The same PSD construction as run_overlap_test, so the unmaximised columns match it.
    psd = jnp.interp(grid.axis, jnp.asarray(psd_freqs), jnp.asarray(psd_vals))
    mask = get_nyquist_mask(grid.axis)
    _W.update(
        name=name,
        wf=wf,
        grid=grid,
        lal=get_backend("lal"),
        fn=jax.jit(lambda axis, p: wf(axis, p)),
        psd=psd,
        mask=mask,
        scorer=PycbcScorer(np.asarray(grid.axis), np.asarray(psd), np.asarray(mask),
                           grid.df, grid.f_u),
        optimiser=TcPhicOptimiser(np.asarray(grid.axis), np.asarray(psd), np.asarray(mask),
                                  1.0 / (2 * grid.f_u)),
    )


def _evaluate(task) -> dict:
    import jax.numpy as jnp
    from tests.helpers.metrics import (
        combined_overlap_loss,
        noise_weighted_inner_product,
        overlap_loss,
    )

    i, p = task
    row = {"index": i, "status": "ok", "error": ""}
    try:
        ref = _W["lal"].generate(_W["name"], p, _W["grid"])
    except Exception as exc:  # noqa: BLE001 - one bad draw must not kill the run
        expected = _W["lal"].expected_failure(_W["name"], exc)
        row.update(status="expected_failure" if expected else "lal_error", error=str(exc)[:200])
        return row
    out = _W["fn"](_W["grid"].axis, {k: jnp.float64(v) for k, v in p.items()})
    rip = {k: np.asarray(out[k]) for k in ("p", "c")}
    if not all(np.isfinite(rip[k]).all() for k in rip):
        row.update(status="nonfinite_ripple")
        return row

    mask, psd, axis = _W["mask"], _W["psd"], _W["grid"].axis
    hr = {k: jnp.asarray(rip[k]) * mask for k in ("p", "c")}
    hl = {k: jnp.asarray(ref[k]) * mask for k in ("p", "c")}
    for k in ("p", "c"):
        row[f"ol_{k}"] = float(overlap_loss(hr[k], hl[k], psd, axis))
        s = _W["scorer"].score(rip[k], np.asarray(ref[k]))
        row[f"ol_dist_{k}"] = _W["optimiser"].distance(rip[k], np.asarray(ref[k]))
        for name in ("olpc", "mm", "mmgrid", "tc", "phic"):
            row[f"{name}_{k}"] = s[name]
        shifted, row[f"tcol_{k}"] = _W["optimiser"].shift(rip[k], np.asarray(ref[k]), s["tc"])
        row[f"mmol_{k}"] = float(
            overlap_loss(hr[k], jnp.asarray(shifted) * mask, psd, axis)
        )
        # LAL's noise-weighted power: the weight of each polarisation in the combination,
        # as in combined_overlap_loss.
        row[f"power_{k}"] = float(noise_weighted_inner_product(hl[k], hl[k], psd, axis))
    row["ol_combined"] = float(
        combined_overlap_loss(hr["p"], hr["c"], hl["p"], hl["c"], psd, axis)
    )
    wp, wc = row["power_p"], row["power_c"]
    for name in ("mm", "mmol"):
        row[f"{name}_combined"] = (wp * row[f"{name}_p"] + wc * row[f"{name}_c"]) / (wp + wc)
    for name in ("ol", "olpc", "mm", "mmgrid", "mmol"):
        row[f"{name}_max"] = max(row[f"{name}_p"], row[f"{name}_c"])
    return row


METRIC_COLS = [
    "ol_p", "ol_c", "ol_max", "ol_combined",
    "ol_dist_p", "ol_dist_c",
    "olpc_p", "olpc_c", "olpc_max",
    "mm_p", "mm_c", "mm_max", "mm_combined",
    "mmgrid_p", "mmgrid_c", "mmgrid_max",
    "tc_p", "tc_c", "phic_p", "phic_c", "power_p", "power_c",
    "mmol_p", "mmol_c", "mmol_max", "mmol_combined", "tcol_p", "tcol_c",
]


# ------------------------------------------------------------------------ driver


def _summary(values: np.ndarray) -> dict:
    v = values[np.isfinite(values)]
    if not v.size:
        return {"n": 0}
    q = np.quantile(v, [0.5, 0.9, 0.99, 0.999])
    return {
        "n": int(v.size), "mean": float(v.mean()), "median": float(q[0]),
        "q90": float(q[1]), "q99": float(q[2]), "q999": float(q[3]),
        "min": float(v.min()), "max": float(v.max()),
    }


def _hardware() -> dict:
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"host": platform.node(), "cpu": cpu, "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version()}


def run_model(name: str, args) -> dict:
    import jax
    import lal
    import pycbc
    import ripplegw
    from tests.helpers.params import random_params_batch

    wf, grid = _setup_model(name)
    T = round(1.0 / grid.df)
    stem = f"{name}{_tag(args.drop)}_n{args.n_samples}_T{T}_maxmatch"
    final = args.outdir / f"{stem}.csv"
    partial = args.outdir / f"{stem}.csv.partial"
    if final.exists() and not args.overwrite:
        print(f"[{name}] {final} exists, skipping (--overwrite to redo)", flush=True)
        return json.loads((args.outdir / f"{stem}.json").read_text())

    batch = random_params_batch(wf, args.n_samples, seed=args.seed)
    pnames = list(wf.parameter_names)
    draws = [{k: float(batch[k][i]) for k in pnames} for i in range(args.n_samples)]
    cols = ["index", "status", "error", *pnames, *METRIC_COLS]

    done: set[int] = set()
    if partial.exists():
        with partial.open() as fh:
            done = {int(r["index"]) for r in csv.DictReader(fh)}
    todo = [(i, draws[i]) for i in range(args.n_samples) if i not in done]
    print(f"[{name}] T={T} s, {len(grid.axis)} bins, {len(todo)} draws to do "
          f"({len(done)} checkpointed), {args.workers} workers", flush=True)

    t_start = time.time()
    new_file = not partial.exists()
    with partial.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_worker_init,
                      initargs=(str(args.ripple_src), name, args.drop)) as pool:
            for k, row in enumerate(pool.imap_unordered(_evaluate, todo, chunksize=1), 1):
                row.update({n: draws[row["index"]][n] for n in pnames})
                writer.writerow(row)
                if k % 250 == 0 or k == len(todo):
                    fh.flush()
                    el = time.time() - t_start
                    eta = el / k * (len(todo) - k)
                    print(f"[{name}] {k}/{len(todo)} draws, {el:.0f} s elapsed, "
                          f"~{eta:.0f} s to go", flush=True)
    runtime = time.time() - t_start

    with partial.open() as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(r["index"]))
    with final.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    partial.unlink()

    status = [r["status"] for r in rows]
    ok = [r for r in rows if r["status"] == "ok"]
    meta = {
        "waveform": name + _tag(args.drop),
        "dropped_modes": [f"{ell}{emm}" for ell, emm in args.drop],
        "n_samples": args.n_samples,
        "seed": args.seed,
        "T": float(T),
        "grid": {"f_l": grid.f_l, "f_u": grid.f_u, "df": grid.df, "f_ref": grid.f_ref,
                 "n_bins": len(grid.axis)},
        "psd": "tests/psds/ET_D_psd.txt (ET-D)",
        "n_ok": len(ok),
        "n_expected_failure": status.count("expected_failure"),
        "n_lal_error": status.count("lal_error"),
        "n_nonfinite_ripple": status.count("nonfinite_ripple"),
        "summary": {c: _summary(np.array([float(r[c]) for r in ok]))
                    for c in ("ol_max", "ol_combined", "olpc_max", "mm_max", "mm_combined",
                              "mmgrid_max", "mmol_max", "mmol_combined")},
        "ripplegw": ripplegw.__version__,
        "ripple_commit": os.environ.get("RIPPLE_COMMIT", "unknown"),
        "lalsuite": lal.VERSION,
        "pycbc": pycbc.__version__,
        "metric": "pycbc.filter.match (subsample_interpolation=True for mm_*, False for mmgrid_*)",
        "metric_mmol": "tests.helpers.metrics.overlap_loss at the best t_c, phi_c (TcPhicOptimiser)",
        "jax": jax.__version__,
        "workers": args.workers,
        "runtime_s": round(runtime, 1),
        "hardware": _hardware(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
    }
    (args.outdir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    s, u = meta["summary"]["mm_max"], meta["summary"]["ol_max"]
    o = meta["summary"]["mmol_max"]
    print(f"[{name}] median mmol_max {o.get('median', float('nan')):.3e}, "
          f"max {o.get('max', float('nan')):.3e}", flush=True)
    print(f"[{name}] done in {runtime:.0f} s: median mm_max {s.get('median', float('nan')):.3e} "
          f"(unmaximised {u.get('median', float('nan')):.3e}), max {s.get('max', float('nan')):.3e}",
          flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="+", help="model names, or 'all' (every FD model LAL supports)")
    ap.add_argument("--n-samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42, help="run_overlap_test's default seed")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--ripple-src", type=Path, required=True,
                    help="ripple checkout whose tests/ defines the comparison; must be the "
                         "same commit as the installed ripplegw")
    ap.add_argument("--outdir", type=Path, default=Path("outdir/waveforms/pycbc"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--drop-modes", nargs="+", default=[], metavar="LM",
                    help="remove these modes from XHM/XPHM in both ripple and LAL, e.g. 32; "
                         "outputs are tagged _no<LM>")
    args = ap.parse_args()
    args.drop = _parse_modes(args.drop_modes)

    args.ripple_src = args.ripple_src.resolve()
    _bootstrap(str(args.ripple_src))
    args.outdir.mkdir(parents=True, exist_ok=True)
    models = _models(args.models)
    if args.drop and set(models) - set(MODE_MODELS):
        raise SystemExit(f"--drop-modes only applies to {MODE_MODELS}, got {models}")
    print(f"models: {' '.join(models)}"
          + (f", dropping modes {args.drop_modes}" if args.drop else ""), flush=True)

    # Merged, so a run over a subset of models does not drop the others.
    summary_path = args.outdir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for m in (run_model(name, args) for name in models):
        summary[m["waveform"]] = {k: m[k] for k in ("n_ok", "n_expected_failure", "n_lal_error",
                                                    "n_nonfinite_ripple", "summary")}
        summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
