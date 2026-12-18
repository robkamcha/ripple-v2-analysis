"""Grid, PSD, LAL call and mismatch of the BNS accuracy run, shared by the MSA scripts.

IMRPhenomXP_NRTidalv3 on 5-4096 Hz at T = 128 s, f_ref = 5 Hz, ET-D PSD. The mismatch is the
overlap loss with no maximisation, the maximum over the two polarisations.
"""

# ruff: noqa: E402  (float64 has to be on before the imports that use jax)

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import lal
import lalsimulation as lalsim
import ripplegw
from ripplegw.conversions import Mc_eta_to_ms, ms_to_Mc_eta

from scripts.shared.paths import BASE_DIR, OUTDIR, paper_config

WAVEFORM = "IMRPhenomXP_NRTidalv3"
# The draws of the BNS accuracy run (one row per signal) and its PSD, tracked in the repository.
DRAWS_CSV = BASE_DIR / paper_config()["msa"]["draws"]
PSD_PATH = BASE_DIR / paper_config()["msa"]["psd"]
DATA = OUTDIR / "msa"

# Same grid as ripple's default_grid() for a BNS: (5, 4096) Hz, T = 128 s, f_ref = 5 Hz.
F_L, F_U, F_SAMPLING, T, F_REF = 5.0, 4096.0, 8192.0, 128.0, 5.0

# CSV column -> ripple-native name, for the inputs that are not (M_c, eta).
CSV_TO_NATIVE = {
    "s1x": "s1_x",
    "s1y": "s1_y",
    "s1z": "s1_z",
    "s2x": "s2_x",
    "s2y": "s2_y",
    "s2z": "s2_z",
    "lambda1": "lambda_1",
    "lambda2": "lambda_2",
    "dist_mpc": "d_L",
    "phi_ref": "phase_c",
    "inclination": "iota",
}
# Inputs the "all" experiment perturbs, in CSV naming.
ALL_INPUTS = ["m1", "m2", *CSV_TO_NATIVE]


def _inner(h1, h2, psd, freqs):
    return 4 * np.trapezoid(np.conj(h1) * h2 / psd, x=freqs)


def overlap_loss(h1, h2, psd, freqs):
    """``1 - overlap`` in the cancellation-free form ripple's tests use."""
    a = _inner(h1, h1, psd, freqs).real
    b = _inner(h2, h2, psd, freqs).real
    c = _inner(h1, h2, psd, freqs).real
    denom = np.sqrt(a * b)
    return max((a * b - c**2) / (denom * (denom + c)), 0.0)


def losses(h1, h2, psd, freqs) -> dict:
    """Per-polarisation, worst-of-two and SNR-weighted loss of ``h1`` against ``h2``.

    ``h`` are ``(hp, hc)`` pairs; ``h2`` is the reference whose power sets the weights.
    """
    p = overlap_loss(h1[0], h2[0], psd, freqs)
    c = overlap_loss(h1[1], h2[1], psd, freqs)
    wp = _inner(h2[0], h2[0], psd, freqs).real
    wc = _inner(h2[1], h2[1], psd, freqs).real
    return {"p": p, "c": c, "max": max(p, c), "combined": (wp * p + wc * c) / (wp + wc)}


def make_grid():
    freqs = np.fft.rfftfreq(round(T * F_SAMPLING), 1 / F_SAMPLING)
    return freqs[(freqs > F_L) & (freqs < F_U)]


def lal_waveform(p: dict, axis: np.ndarray, df: float):
    """LAL IMRPhenomXP_NRTidalv3 as ripple's reference backend calls it.

    ``p`` is ripple-native (M_c, eta, ...); (m1, m2) are rebuilt from it the same way,
    so ripple and LAL see the same (M_c, eta) round trip as in the accuracy run.
    """
    m1, m2 = Mc_eta_to_ms(np.array([p["M_c"], p["eta"]]))
    l1, l2 = float(p["lambda_1"]), float(p["lambda_2"])
    d = lal.CreateDict()
    lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(d, 222)
    lalsim.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(d, 0.0)
    lalsim.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(d, 0.0)
    lalsim.SimInspiralWaveformParamsInsertTidalLambda1(d, l1)
    lalsim.SimInspiralWaveformParamsInsertTidalLambda2(d, l2)
    lalsim.SimInspiralWaveformParamsInsertdQuadMon1(
        d, lalsim.SimUniversalRelationQuadMonVSlambda2Tidal(l1) - 1
    )
    lalsim.SimInspiralWaveformParamsInsertdQuadMon2(
        d, lalsim.SimUniversalRelationQuadMonVSlambda2Tidal(l2) - 1
    )
    hp, hc = lalsim.SimInspiralChooseFDWaveform(
        float(m1) * lal.MSUN_SI,
        float(m2) * lal.MSUN_SI,
        p["s1_x"],
        p["s1_y"],
        p["s1_z"],
        p["s2_x"],
        p["s2_y"],
        p["s2_z"],
        p["d_L"] * 1e6 * lal.PC_SI,
        p["iota"],
        p["phase_c"],
        0,
        0,
        0,
        df,
        F_L,
        F_U,
        F_REF,
        d,
        lalsim.SimInspiralGetApproximantFromString(WAVEFORM),
    )
    freqs = np.arange(len(hp.data.data)) * df
    mask = (freqs > F_L) & (freqs < F_U)
    return hp.data.data[mask], hc.data.data[mask]


class Generators:
    """Both backends on one grid, with the Nyquist mask and PSD applied once."""

    def __init__(self):
        self.axis = make_grid()
        self.df = 1.0 / T
        psd_f, psd_v = np.loadtxt(PSD_PATH, unpack=True)
        self.psd = np.interp(self.axis, psd_f, psd_v)
        self.nyquist = np.where(np.arange(len(self.axis)) < len(self.axis) - 2, 1.0, 0.0)
        self.wf = ripplegw.waveform(WAVEFORM, f_ref=F_REF)
        axis = jnp.asarray(self.axis)
        self._ripple = jax.jit(lambda p: tuple(self.wf(axis, p)[k] for k in ("p", "c")))

    def ripple(self, p: dict):
        out = self._ripple({k: jnp.asarray(v, dtype=jnp.float64) for k, v in p.items()})
        return tuple(np.asarray(h) * self.nyquist for h in out)

    def lal(self, p: dict):
        hp, hc = lal_waveform(p, self.axis, self.df)
        if len(hp) != len(self.axis):
            raise RuntimeError(f"LAL gave {len(hp)} bins, grid has {len(self.axis)}")
        return hp * self.nyquist, hc * self.nyquist

    def score(self, h1, h2) -> dict:
        return losses(h1, h2, self.psd, self.axis)


def native_params(inputs: dict) -> dict:
    """CSV-named physical inputs (m1, m2, spins, ...) -> ripple's (M_c, eta, ...)."""
    m_c, eta = ms_to_Mc_eta(jnp.array([inputs["m1"], inputs["m2"]]))
    out = {"M_c": float(m_c), "eta": float(eta)}
    out.update({native: float(inputs[col]) for col, native in CSV_TO_NATIVE.items()})
    return out
