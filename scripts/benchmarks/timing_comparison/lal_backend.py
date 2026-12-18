"""LALSuite waveform generation, for timing.

Adapted from ``tests/cross_validation/reference/lal.py`` on ripple's ``ripple-dev``
branch. That module lives under ``tests/`` and is therefore not shipped by
``pip install ripplegw``, so its call logic has to be carried here rather than
imported.

The generic path is ``SimInspiralChooseFDWaveform``. Four families need more, and
each of the deviations below changes how much work LAL does -- so they matter for a
timing benchmark, not just for accuracy:

- **IMRPhenomXP** sets ``PhenomXPrecVersion=222``, which makes an MSA-init failure
  explicit instead of silently falling back to the cheaper NNLO approximation (223).
  Without it, some samples would quietly take a different code path.
- **IMRPhenomXPHM** calls ``SimIMRPhenomXPHM`` directly to configure the mode array,
  ``TwistPhenomHM=0`` (the XHM co-precessing seed ripple matches), and to disable
  multibanding. Note its argument order is ``f_l, f_u, df, f_ref`` -- *not*
  ``SimInspiralChooseFDWaveform``'s ``df, f_l, f_u, f_ref``.
- **IMRPhenomXHM** disables multibanding, which is a real speed knob: leaving it on
  makes LAL substantially faster than the ripple implementation it is being compared
  against, so the two would not be doing equivalent work.
- **IMRPhenomNSBH** has a single deformable body (the NS, body 2): only
  ``TidalLambda2`` is inserted.
- **Tidal models** insert ``TidalLambda{1,2}`` plus the ``dQuadMon`` universal
  relation that ripple assumes internally.
"""

import numpy as np

from ripplegw.conversions import Mc_eta_to_ms

try:
    import lal
    import lalsimulation as lalsim

    IMPORT_ERROR: Exception | None = None
except ImportError as exc:  # pragma: no cover - reported by available()
    lal = None
    lalsim = None
    IMPORT_ERROR = exc

# ripple waveform name -> LAL approximant name. Identical for every built-in CBC
# family, but kept explicit so a future name mismatch is visible rather than silent.
APPROXIMANT_NAMES = {
    "TaylorF2": "TaylorF2",
    "IMRPhenomD": "IMRPhenomD",
    "IMRPhenomD_NRTidalv2": "IMRPhenomD_NRTidalv2",
    "IMRPhenomHM": "IMRPhenomHM",
    "IMRPhenomNSBH": "IMRPhenomNSBH",
    "IMRPhenomPv2": "IMRPhenomPv2",
    "IMRPhenomPv2_NRTidalv2": "IMRPhenomPv2_NRTidalv2",
    "IMRPhenomXAS": "IMRPhenomXAS",
    "IMRPhenomXAS_NRTidalv3": "IMRPhenomXAS_NRTidalv3",
    "IMRPhenomXHM": "IMRPhenomXHM",
    "IMRPhenomXP": "IMRPhenomXP",
    "IMRPhenomXPHM": "IMRPhenomXPHM",
    "IMRPhenomXP_NRTidalv3": "IMRPhenomXP_NRTidalv3",
}

XPHM_MODES = [(2, 1), (2, 2), (3, 2), (3, 3), (4, 4)]


def available() -> bool:
    """Whether lalsuite imported successfully."""
    return IMPORT_ERROR is None


def supports(waveform: str) -> bool:
    """Whether this backend knows a LAL approximant for ``waveform``."""
    return waveform in APPROXIMANT_NAMES


def lalsuite_version() -> str:
    if not available():
        return "unavailable"
    return getattr(lal, "VERSION", "unknown")


def _laldict_tidal(params: dict, m1: float, m2: float):
    """A LAL dict carrying tidal deformabilities and the matching quadrupole moments."""
    laldict = lal.CreateDict()
    l1, l2 = float(params["lambda_1"]), float(params["lambda_2"])
    lalsim.SimInspiralWaveformParamsInsertTidalLambda1(laldict, l1)
    lalsim.SimInspiralWaveformParamsInsertTidalLambda2(laldict, l2)
    quad1 = lalsim.SimUniversalRelationQuadMonVSlambda2Tidal(l1)
    quad2 = lalsim.SimUniversalRelationQuadMonVSlambda2Tidal(l2)
    lalsim.SimInspiralWaveformParamsInsertdQuadMon1(laldict, quad1 - 1)
    lalsim.SimInspiralWaveformParamsInsertdQuadMon2(laldict, quad2 - 1)
    return laldict


def _spins(params: dict) -> tuple[float, ...]:
    """Six spin components, zero-filling the transverse parts for aligned models."""
    return tuple(
        float(params.get(key, 0.0))
        for key in ("s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z")
    )


def generate(waveform: str, params: dict, grid) -> tuple:
    """Generate one LAL waveform.

    Args:
        waveform: A ripple waveform name present in ``APPROXIMANT_NAMES``.
        params: One parameter set in ripple's naming (see ``params.row``).
        grid: A ``params.Grid``.

    Returns:
        The ``(hp, hc)`` pair LAL returned. The timing loop drops it immediately;
        it is returned rather than discarded here so the smoke tests can check
        output lengths.
    """
    if not available():
        raise RuntimeError(f"lalsuite is not importable: {IMPORT_ERROR}")
    if not supports(waveform):
        raise ValueError(
            f"No LAL approximant registered for {waveform!r}. "
            f"Known: {sorted(APPROXIMANT_NAMES)}"
        )

    m1, m2 = Mc_eta_to_ms(np.array([params["M_c"], params["eta"]]))
    m1_kg, m2_kg = float(m1) * lal.MSUN_SI, float(m2) * lal.MSUN_SI
    distance = float(params["d_L"]) * 1e6 * lal.PC_SI
    phi_ref, inclination = float(params["phase_c"]), float(params["iota"])
    s1x, s1y, s1z, s2x, s2y, s2z = _spins(params)
    df, f_l, f_u, f_ref = grid.df, grid.f_min, grid.f_max, grid.f_ref
    approximant = lalsim.SimInspiralGetApproximantFromString(
        APPROXIMANT_NAMES[waveform]
    )
    is_tidal = "lambda_1" in params

    if waveform == "IMRPhenomXPHM":
        p = lal.CreateDict()
        mode_array = lalsim.SimInspiralCreateModeArray()
        for ell, emm in XPHM_MODES:
            lalsim.SimInspiralModeArrayActivateMode(mode_array, ell, emm)
        lalsim.SimInspiralWaveformParamsInsertModeArray(p, mode_array)
        lalsim.SimInspiralWaveformParamsInsertPhenomXPHMTwistPhenomHM(p, 0)
        lalsim.SimInspiralWaveformParamsInsertPhenomXPHMMBandVersion(p, 0)
        lalsim.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(p, 0.0)
        # The co-precessing modes go through the XHM path, so the XHM threshold has
        # to be zeroed too -- the XPHM flags alone leave multibanding partly on.
        lalsim.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(p, 0.0)
        lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(p, 222)
        # Argument order here is f_l, f_u, df, f_ref -- different from ChooseFD.
        return lalsim.SimIMRPhenomXPHM(
            m1_kg, m2_kg, s1x, s1y, s1z, s2x, s2y, s2z,
            distance, inclination, phi_ref,
            f_l, f_u, df, f_ref,
            p,
        )

    if waveform in ("IMRPhenomXP", "IMRPhenomXP_NRTidalv3"):
        laldict = _laldict_tidal(params, m1, m2) if is_tidal else lal.CreateDict()
        lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(laldict, 222)
    elif waveform == "IMRPhenomXHM":
        laldict = lal.CreateDict()
        lalsim.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(laldict, 0.0)
    elif waveform == "IMRPhenomNSBH":
        # Only the NS (body 2) deforms: LAL requires lambda_1 == 0 and derives the
        # quadrupole-monopole term itself, so no dQuadMon inserts (unlike the
        # generic tidal path). ripple's parameter set has lambda_2 only, hence
        # `is_tidal` above is False for this model.
        laldict = lal.CreateDict()
        lalsim.SimInspiralWaveformParamsInsertTidalLambda2(
            laldict, float(params["lambda_2"])
        )
    elif is_tidal:
        laldict = _laldict_tidal(params, m1, m2)
    else:
        laldict = None

    return lalsim.SimInspiralChooseFDWaveform(
        m1_kg, m2_kg, s1x, s1y, s1z, s2x, s2y, s2z,
        distance, inclination, phi_ref,
        0, 0, 0,  # longAscNodes, eccentricity, meanPerAno
        df, f_l, f_u, f_ref,
        laldict, approximant,
    )
