"""Settings shared by bilby_run_gw170817.py and jim_run_gw170817.py.

Everything that has to be identical for the two samplers to see the same posterior lives
here: the analysis segment, frequency band, window, prior bounds and the fiducial point of
the relative-binning likelihood.  The data and the PSD are *not* re-derived by each script;
fetch_gw170817_data.py estimates them once and both samplers read the same file.

Deliberately imports neither jax nor bilby, so either environment can import it.

Parameter names are jim's.  bilby_run_gw170817.py maps them (M_c -> chirp_mass, q ->
mass_ratio, s1_z -> chi_1, iota -> theta_jn, ...).  t_c is an offset from TRIGGER_TIME,
which is how jim defines it; bilby's geocent_time is TRIGGER_TIME + t_c.
"""

from pathlib import Path

import numpy as np

# Waveform models the two GW170817 scripts accept via --approximant.  Both are ripple/LAL
# names; XP is the precessing one (see the precessing priors below).
APPROXIMANTS = ("IMRPhenomXAS_NRTidalv3", "IMRPhenomXP_NRTidalv3")
DEFAULT_APPROXIMANT = "IMRPhenomXAS_NRTidalv3"


def is_precessing(approximant):
    return approximant == "IMRPhenomXP_NRTidalv3"


def run_label(approximant):
    """Output-file label, e.g. GW170817_XAS_NRTidalv3 / GW170817_XP_NRTidalv3."""
    return "GW170817_" + approximant.removeprefix("IMRPhenom")

DETECTORS = ("H1", "L1", "V1")

# L1 has a loud glitch about 1.1 s before the merger, so its analysis segment comes from GWOSC's
# glitch-subtracted file (DCC P1700349).
L1_CLEAN_URL = (
    "https://dcc.ligo.org/public/0146/P1700349/001/L-L1_LOSC_CLN_4_V1-1187007040-2048.hdf5"
)

# GWOSC trigger time (the jim example uses the same value).  t_c is searched in +-0.1 s of it.
TRIGGER_TIME = 1187008882.43

# 256 s, not the 128 s of jim's GW170817 example: from 20 Hz the signal lasts ~160 s, so a
# 128 s segment ending 2 s after the merger would wrap the start of the waveform around.
# (This is the same reason the injection runs in this directory use 256 s.)
DURATION = 256.0
POST_TRIGGER = 2.0
SEGMENT_START = TRIGGER_TIME + POST_TRIGGER - DURATION
SAMPLING_FREQUENCY = 4096.0

FMIN = 20.0
FMAX = 2048.0
F_REF = 50.0

# Tukey roll-off applied to the analysis data before the FFT.  bilby's own default is 0.2 s
# and jim's is 0.4 s, so both scripts set this explicitly.  The same window shape is used
# for the PSD estimate (see fetch_gw170817_data.py).
ROLL_OFF = 0.4

# PSD: median-averaged Welch estimate from PSD_DURATION seconds ending where the analysis
# segment starts, with FFT length DURATION so its frequency grid is the data's.  2048 s is
# what jim's example uses: a 4096 s stretch has a gap in V1.
PSD_DURATION = 2048.0
PSD_OVERLAP = DURATION / 2

# --- Priors (the same in both codes) ---
MC_RANGE = (1.185, 1.210)  # detector-frame chirp mass; the posterior is ~1.1977 +- 0.0003
Q_RANGE = (0.125, 1.0)  # flat in q.  bilby's BNS default is uniform in component masses
# (UniformInComponentsMassRatio), which jim has no prior for.
CHI_MAX = 0.05  # aligned spins, flat in [-CHI_MAX, CHI_MAX]
# Precessing model: both spins are free vectors.  The magnitudes are flat in [0, A_MAX] and
# the orientations isotropic (tilt_i ~ Sine, phi_12 and phi_jl flat in [0, 2 pi)), the
# standard prior.  A_MAX = CHI_MAX caps |chi| at the same value as the aligned prior, but the
# induced prior on the aligned component chi_z is no longer flat.  theta_jn (isotropic)
# replaces the aligned model's iota.
A_MAX = CHI_MAX
LAMBDA_RANGE = (0.0, 5000.0)
DL_RANGE = (10.0, 100.0)  # Mpc, flat in d_L
T_C_RANGE = (-0.1, 0.1)  # seconds, relative to TRIGGER_TIME

# --- Relative binning ---
EPSILON = 0.01

# Reference point for the relative-binning likelihood: the maximum-likelihood point found by
# `bilby_run_gw170817.py --find-fiducial` on the data written by fetch_gw170817_data.py
# (sky position confined to within ~3 degrees of NGC 4993, d_L to 20-60 Mpc, lambda to
# 0-2000, otherwise the prior range).  ln L = 608.6 there (glitch-subtracted L1), SNR ~ 35.  The
# bins are only accurate while the data stay close to this waveform, so if the data, PSD,
# band or segment above change, re-run it and paste the result in; `--dry-run` in either
# script prints ln L at this point (it should be ~ SNR^2 / 2).
FIDUCIAL = dict(
    M_c=1.19757,
    q=0.791278,
    s1_z=0.0413567,
    s2_z=-0.0323911,
    lambda_1=297.36,
    lambda_2=1500.21,
    d_L=49.7578,
    iota=2.97984,
    phase_c=5.16913,
    psi=1.32444,
    ra=3.43957,
    dec=-0.381127,
    t_c=-0.00339365,
)

# The same, for IMRPhenomXP_NRTidalv3 (jim's names; spins as magnitudes and angles, theta_jn
# in place of iota).  Found by `bilby_run_gw170817.py --find-fiducial --approximant
# IMRPhenomXP_NRTidalv3` with the same bounds as above plus the full spin-angle ranges, on the
# same data with glitch-subtracted L1: ln L = 612.9.  Re-run it, like
# FIDUCIAL, if the data, PSD, band or segment change.  Set to None to fall back to
# get_fiducial()'s derivation from the aligned point.
FIDUCIAL_PRECESSING = dict(
    M_c=1.19757,
    q=0.802442,
    lambda_1=7.56947,
    lambda_2=1239.79,
    d_L=50.7909,
    phase_c=4.69131,
    psi=0.48187,
    ra=3.449,
    dec=-0.401126,
    a_1=0.0247372,
    a_2=0.0202458,
    tilt_1=1.09707,
    tilt_2=1.455,
    phi_12=3.97921,
    phi_jl=1.94382,
    theta_jn=3.08094,
    t_c=-0.00114799,
)


def get_fiducial(approximant):
    """Fiducial point in jim's parameter names for ``approximant``."""
    if not is_precessing(approximant):
        return dict(FIDUCIAL)
    if FIDUCIAL_PRECESSING is not None:
        return dict(FIDUCIAL_PRECESSING)
    # derived: each spin keeps its magnitude with tilt 0 (pi for a negative chi), so XP is in
    # its aligned limit there, and J is along L so theta_jn = iota
    fid = dict(FIDUCIAL)
    s1, s2, iota = fid.pop("s1_z"), fid.pop("s2_z"), fid.pop("iota")
    fid.update(
        a_1=abs(s1),
        a_2=abs(s2),
        tilt_1=0.0 if s1 >= 0 else np.pi,
        tilt_2=0.0 if s2 >= 0 else np.pi,
        phi_12=0.0,
        phi_jl=0.0,
        theta_jn=iota,  # J is along L when the spins are aligned, so theta_jn = iota
    )
    return fid


DEFAULT_DATA = Path(__file__).resolve().parents[3] / "outdir" / "pe" / "data" / "GW170817.npz"


def load_data(path):
    """Read the file written by fetch_gw170817_data.py.

    Returns ``{ifo: {"strain", "psd_frequencies", "psd"}}`` as numpy arrays, after checking
    that the file was made with the segment settings above and the glitch-subtracted L1 strain.
    """
    out = {}
    with np.load(path) as f:
        if "l1_analysis_source" not in f.files or str(f["l1_analysis_source"]) != L1_CLEAN_URL:
            raise ValueError(
                f"{path} does not record the glitch-subtracted L1 strain; delete it and re-run "
                "fetch_gw170817_data.py"
            )
        for key, expected in (
            ("segment_start", SEGMENT_START),
            ("duration", DURATION),
            ("sampling_frequency", SAMPLING_FREQUENCY),
        ):
            if not np.isclose(float(f[key]), expected, rtol=0, atol=1e-6):
                raise ValueError(
                    f"{path} has {key}={float(f[key])}, gw170817_common.py expects {expected}; "
                    "re-run fetch_gw170817_data.py"
                )
        for ifo in DETECTORS:
            out[ifo] = {
                "strain": f[f"{ifo}_strain"],
                "psd_frequencies": f[f"{ifo}_psd_frequencies"],
                "psd": f[f"{ifo}_psd"],
            }
    return out
