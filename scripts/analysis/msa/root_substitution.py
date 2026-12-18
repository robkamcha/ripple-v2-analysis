"""ripple against LAL, and ripple against ripple with LAL's spin roots, for every BNS draw.

LAL gets the roots S3^2 <= S-^2 <= S+^2 of the spin cubic (arXiv:1703.03967) from a trigonometric
formula that loses precision for nearly aligned spins; ripple deflates the cubic instead. Here
ripple's IMRPhenomX_Return_Roots_MSA is replaced by LAL's formula, so the unstable roots go
everywhere ripple uses roots: the MSA initialisation (and so every precession-angle coefficient,
psi0, the averaged spins) and the per-frequency solve (|S|, cos theta_L, the MSA corrections).
Nothing else in ripple changes and nothing is fitted.

The formula is evaluated outside XLA (jax.pure_callback), in float64 and in LAL's operation order,
because for an ill-conditioned formula the last bits of the arithmetic change the answer. For the
same reason the initialisation roots, which are the ones that matter, are computed with ripple's
initialisation run op by op (jax.disable_jit, so XLA fuses nothing), from the inputs ripple itself
computes, and then passed into the compiled waveform. Scalar calls use glibc's acos and cos, as
LAL; the per-frequency arrays use NumPy's.

-> outdir/msa/lal_roots_propagated.csv, one row per draw:
    Om0_ripple     ripple's Omega_z,0 (as shipped)
    Om0_lalroots   ripple's Omega_z,0 with LAL's roots
    mm_roots       ripple with LAL's roots against ripple as shipped
    mm_std         ripple as shipped against LAL
    mm_resid       ripple with LAL's roots against LAL
    overlap_loss   the accuracy run's value, for reference

The roots are close to LAL's own but not bit-identical on every draw (ripple's cube root, for
one, is not glibc's); mm_resid shows what that leaves. Each worker compiles ripple twice.

    python -m scripts.analysis.msa.root_substitution --workers 32 [--rows 0,1,2]
"""

import argparse
import contextlib
import math
import multiprocessing as mproc
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# Read while ripple runs or JAX traces it: whether to use LAL's roots, the initialisation roots to
# put in (a traced argument, or None to evaluate them), and the ones last evaluated.
_STATE = {"lal_roots": False, "init_roots": None, "evaluated": None}
_P = {}
# acos and cos for the per-frequency arrays (root_rounding swaps in glibc's)
ARRAY_ACOS, ARRAY_COS = np.arccos, np.cos


def lal_roots(coefficients, *args):
    """LAL's IMRPhenomX_Return_Roots_MSA on NumPy float64, with the arguments of ripple's version
    and ripple's fallback for invalid input. ``coefficients`` computes B, C, D."""
    LNorm, JNorm, S1n2, S2n2, q, eta, delta, Seff, dot1, dot2, S0 = (
        np.asarray(a, dtype=np.float64) for a in args
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        B, C, D = coefficients(LNorm, JNorm, S1n2, S2n2, q, eta, delta, Seff)
        B2 = B * B
        B3 = B2 * B
        BC = B * C
        p = C - B2 / 3.0
        qc = (2.0 / 27.0) * B3 - BC / 3.0 + D
        sqrtarg = np.sqrt(-p / 3.0)
        acosarg = np.clip(1.5 * qc / p / sqrtarg, -1.0, 1.0)
        if np.ndim(acosarg) == 0:  # glibc, as LAL; NumPy's own may differ in the last bit
            acos = lambda x: np.float64(math.acos(x))
            cos = lambda x: np.float64(math.cos(x))
        else:
            acos, cos = ARRAY_ACOS, ARRAY_COS
        theta = acos(acosarg) / 3.0
        t1 = 2.0 * sqrtarg * cos(theta - 4.0 * math.pi / 3.0) - B / 3.0
        t2 = 2.0 * sqrtarg * cos(theta - 2.0 * math.pi / 3.0) - B / 3.0
        t3 = 2.0 * sqrtarg * cos(theta) - B / 3.0
        hi = np.maximum(np.maximum(t1, t2), t3)
        lo = np.minimum(np.minimum(t1, t2), t3)
        # LAL picks the middle root out of the three rather than computing it from their sum
        mid = np.where(
            (hi - t3 > 0) & (lo - t3 < 0), t3, np.where((hi - t1 > 0) & (lo - t1 < 0), t1, t2)
        )
    invalid = (
        np.isnan(theta)
        | np.isnan(sqrtarg)
        | (np.abs(dot1) == 1.0)
        | (np.abs(dot2) == 1.0)
        | (S1n2 == 0.0)
        | (S2n2 == 0.0)
    )
    S0sq = S0**2 * np.ones_like(LNorm)
    return np.stack(
        [
            np.where(invalid, 0.0, lo),
            np.where(invalid, S0sq, np.abs(mid)),
            np.where(invalid, S0sq + 1e-9, np.abs(hi)),
        ]
    ).astype(np.float64)


def _init():
    import jax

    # Before any ripple import: ripple builds its coefficient tables when imported, and in float32
    # they put a floor of about 8e-15 under every mismatch against LAL.
    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp
    import ripplegw.waveforms.cbc.IMRPhenomX.initialize_MSA_system as msa

    from scripts.analysis.msa import common

    # Both of ripple's root solves look this name up in the module, so replacing it here
    # covers the initialisation and the per-frequency call.
    deflated = msa.IMRPhenomX_Return_Roots_MSA
    coefficients = msa.IMRPhenomX_Return_Spin_Evolution_Coefficients_MSA

    def roots(*args):
        if not _STATE["lal_roots"]:
            return deflated(*args)
        at_init = sys._getframe(1).f_code.co_name == "IMRPhenomX_Initialize_MSA_System"
        if at_init and _STATE["init_roots"] is not None:
            return _STATE["init_roots"]
        shape = jax.ShapeDtypeStruct((3, *jnp.shape(args[0])), jnp.float64)
        out = jax.pure_callback(
            lambda *a: lal_roots(coefficients, *a), shape, *args, vmap_method="sequential"
        )
        if at_init:
            _STATE["evaluated"] = out
        return out

    msa.IMRPhenomX_Return_Roots_MSA = roots

    gen = common.Generators()
    axis = jnp.asarray(gen.axis)

    @contextlib.contextmanager
    def lal(init_roots=None):
        _STATE.update(lal_roots=True, init_roots=init_roots, evaluated=None)
        try:
            yield
        finally:
            _STATE.update(lal_roots=False, init_roots=None)

    def initialise(m1, m2, *spins):
        return msa.IMRPhenomX_Initialize_MSA_System(m1, m2, *spins, common.F_REF)

    def init_roots(m1, m2, *spins):
        """LAL's roots from ripple's initialisation, run op by op."""
        with jax.disable_jit(), lal():
            initialise(m1, m2, *spins)
            return _STATE["evaluated"]

    def waveform(p):
        h = gen.wf(axis, p)
        return h["p"], h["c"]

    def waveform_lal(p, roots_at_init):
        with lal(roots_at_init):
            return waveform(p)

    def om0(m1, m2, *spins):
        init = initialise(m1, m2, *spins)
        return init[0] / (3.0 * init[12])

    def om0_lal(roots_at_init, m1, m2, *spins):
        with lal(roots_at_init):
            return om0(m1, m2, *spins)

    _P.update(
        common=common,
        gen=gen,
        jnp=jnp,
        init_roots=init_roots,
        waveform=jax.jit(waveform),
        waveform_lal=jax.jit(waveform_lal),
        om0=jax.jit(om0),
        om0_lal=jax.jit(om0_lal),
    )


def analyse(task):
    row, sig = task
    common, gen, jnp = _P["common"], _P["gen"], _P["jnp"]

    def run(function, params, *args):
        out = function({k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()}, *args)
        return tuple(np.asarray(h) * gen.nyquist for h in out)

    try:
        inputs = {k: float(sig[k]) for k in common.ALL_INPUTS}
        nat = common.native_params(inputs)
        # the masses the waveform sees, i.e. after the (M_c, eta) round trip
        m1, m2 = (float(x) for x in common.Mc_eta_to_ms(np.array([nat["M_c"], nat["eta"]])))
        spins = (sig.s1x, sig.s1y, sig.s1z, sig.s2x, sig.s2y, sig.s2z)
        roots = _P["init_roots"](m1, m2, *spins)
        h0 = run(_P["waveform"], nat)
        h1 = run(_P["waveform_lal"], nat, roots)
        h_lal = gen.lal(nat)
        return dict(
            row=row,
            ok=True,
            err="",
            Om0_ripple=float(_P["om0"](m1, m2, *spins)),
            Om0_lalroots=float(_P["om0_lal"](roots, m1, m2, *spins)),
            mm_roots=gen.score(h1, h0)["max"],
            mm_std=gen.score(h0, h_lal)["max"],
            mm_resid=gen.score(h1, h_lal)["max"],
        )
    except Exception as exc:  # noqa: BLE001
        return dict(row=row, ok=False, err=f"{type(exc).__name__}: {exc}"[:200])


def main() -> None:
    from scripts.analysis.msa import common

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rows", help="comma-separated rows of the draws file (default: all)")
    ap.add_argument("--out", type=Path, default=common.DATA / "lal_roots_propagated.csv")
    a = ap.parse_args()
    acc = pd.read_csv(common.DRAWS_CSV)
    acc = acc[acc.overlap_loss.notna()]  # 2 rows are the MSA fallback, no mismatch
    if a.rows:
        acc = acc.loc[[int(r) for r in a.rows.split(",")]]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=mproc.get_context("spawn"), initializer=_init
    ) as pool:
        futs = [pool.submit(analyse, t) for t in acc.iterrows()]
        for n, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if n % 200 == 0 or n == len(futs):
                el = time.time() - t0
                left = el / n * (len(futs) - n) / 60
                print(f"{n}/{len(futs)} done, {el / 60:.1f} min, ~{left:.0f} min left", flush=True)
    df = pd.DataFrame(res).merge(acc[["overlap_loss"]], left_on="row", right_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("row").to_csv(a.out, index=False)
    print(f"wrote {a.out}: {df.ok.sum()}/{len(df)} ok")


if __name__ == "__main__":
    main()
