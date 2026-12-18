#!/usr/bin/env python3
"""
Ripple/LAL vs TEOBResumS-NR hybrid mismatch (CoRe database).

Self-contained: it has its own copies of the CoRe download and metadata parsing, the NR
frequency-domain projection, ripple/LAL generation and the pycbc-match mismatch code of
``ripple_nr_comparison.py``.

Why a fixed catalogue list instead of a live enumerator
--------------------------------------------------------
The CoRe database's own index (DB_NR.json, which
``nr_catalog_comparison.py`` reads) lists 297 BNS
entries as of 2026-09-14, all BAM or THC -- zero with the "Hyb" (EOB-NR
hybrid, i.e. TEOBResumS-NR) prefix. The Hyb repos still exist and are
individually fetchable by ID, they are just absent from the enumerable
index. Querying the CoRe GitLab group's project list directly for "Hyb"
(2026-09-14) turned up exactly 18: Hyb:0001 through Hyb:0018. That fixed
list is DEFAULT_HYB_IDS below; pass --discover to re-query the GitLab API
in case the catalogue has grown since, or --ids to name specific ones.

Models
------
Runs both aligned-spin BNS tidal models by default -- IMRPhenomD_NRTidalv2
and IMRPhenomXAS_NRTidalv3 -- against every hybrid, into one CSV distinguished by the `model` column
(same convention as the SXS result files, which
hold several models together). --waveform restricts to a
single model.

Frequency grid
--------------
Fixed at [30, 4096] Hz (--f-low/--f-high default). The NR BNS set of
nr_catalog_comparison.py stops at 2048 Hz. Per simulation, the low-frequency
cutoff is still raised above the NR (2,2) mode's own starting GW frequency
when necessary (nr_f22_start_hz below) so the mismatch band always contains
real NR signal -- the requested 30 Hz is the floor, not a value every row is
forced onto regardless of what the NR data actually covers.

Usage
-----
Set up the environment of environments/nr.txt, which pins the ripple commit of
the saved results, and clone ripple to ripple/ at the repository root (or set
RIPPLE_SRC) for the ET-D PSD; see README.md. Then, from the repository root:

    python scripts/analysis/nr/bns_hybrid_nr_comparison.py \
        --results outdir/nr/hybrids.csv

    # Single model, single hybrid, smoke test:
    python scripts/analysis/nr/bns_hybrid_nr_comparison.py --ids Hyb:0001 \
        --waveform IMRPhenomXAS_NRTidalv3 --results outdir/nr/smoke.csv --overwrite
"""

import argparse
import csv
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from scipy.interpolate import interp1d
from pycbc.filter import match as pycbc_match
from pycbc.types import FrequencySeries

import ripplegw
from ripplegw.conversions import ms_to_Mc_eta
from ripplegw.constants import C, G, MPC, MSUN, MTSUN
from ripplegw.utils.spherical_harmonics import (
    compute_sminus2_l2,
    compute_sminus2_l3,
    compute_sminus2_l4,
)

_HERE = Path(__file__).resolve().parent
# The ET-D PSD of a ripple checkout: RIPPLE_SRC, or ripple/ at the repository root.
_RIPPLE_ROOT = Path(os.environ.get("RIPPLE_SRC", _HERE.parents[2] / "ripple"))
_PSD_FILE = _RIPPLE_ROOT / "tests" / "psds" / "ET_D_psd.txt"

DEFAULT_F_LOW = 30.0
DEFAULT_F_HIGH = 4096.0
DEFAULT_WAVEFORMS = ["IMRPhenomD_NRTidalv2", "IMRPhenomXAS_NRTidalv3"]
DEFAULT_HYB_IDS = [f"Hyb:{i:04d}" for i in range(1, 19)]  # see module docstring
DEFAULT_SELFCHECK_THRESHOLD = 1e-3

_CORE_BASE = "https://core-gitlfs.tpi.uni-jena.de/core_database"
_CORE_PROJECTS_API = (
    "https://core-gitlfs.tpi.uni-jena.de/api/v4/groups/core_database/projects"
)


# ---------------------------------------------------------------------------
# Catalogue discovery
# ---------------------------------------------------------------------------

def discover_hyb_ids(timeout: int = 30) -> list[str]:
    """Query the CoRe GitLab group for every Hyb_* repo (TEOBResumS-NR hybrids).

    The database's own catalogue index doesn't list these (see module
    docstring) -- this hits the GitLab project listing directly, which does.
    """
    url = f"{_CORE_PROJECTS_API}?per_page=100&search=Hyb"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        projects = json.loads(resp.read())
    ids = []
    for p in projects:
        m = re.match(r"^Hyb_(\d+)$", p["path"])
        if m:
            ids.append(f"Hyb:{int(m.group(1)):04d}")
    return sorted(ids)


# ---------------------------------------------------------------------------
# CoRe (BAM / THC / Hyb) loading
#
# A copy of ripple_nr_comparison.py's CoRe support; the SXS
# loader isn't needed here since this script is BNS/CoRe-only.
# ---------------------------------------------------------------------------

def _core_repo_name(core_id: str) -> tuple[str, str]:
    """Normalise 'Hyb:1' -> ('Hyb:0001', 'Hyb_0001')."""
    code, _, num = core_id.partition(":")
    canonical = {"BAM": "BAM", "THC": "THC", "HYB": "Hyb"}.get(code.upper())
    if canonical is None or not num.strip().isdigit():
        raise ValueError(
            f"Invalid CoRe ID '{core_id}' (expected BAM:NNNN, THC:NNNN or Hyb:NNNN)"
        )
    dbkey = f"{canonical}:{int(num):04d}"
    return dbkey, dbkey.replace(":", "_")


def _core_fetch(repo: str, relpath: str, cache_dir: Path) -> Path:
    """Download one file from the CoRe GitLab (cached)."""
    dest = cache_dir / repo / relpath
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_CORE_BASE}/{repo}/-/raw/master/{relpath}"
    print(f"  Downloading {url} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def _parse_core_metadata(path: Path) -> dict:
    """Parse a CoRe metadata_main.txt / metadata.txt into a flat dict."""
    md = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        md[key.strip()] = val.strip()
    return md


def _parse_vector(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split(",")], dtype=float)


class _CoReModes:
    """Adapter exposing CoRe strain modes through the sxs WaveformModes
    interface used by the projection helpers (.t, .LM, .index, [:, idx])."""

    def __init__(self, t: np.ndarray, modes: dict):
        self.t = t
        self._keys = sorted(modes.keys())
        self._data = np.column_stack([modes[k] for k in self._keys])
        self.LM = np.array(self._keys)

    def index(self, ell: int, m: int) -> int:
        try:
            return self._keys.index((ell, m))
        except ValueError:
            raise ValueError(f"Mode ({ell},{m}) not available") from None

    def __getitem__(self, key):
        _, idx = key
        return self._data[:, idx]


def _load_core_modes(h5_path: Path) -> _CoReModes:
    """Read rh_lm groups from a CoRe data.h5 into a _CoReModes object.

    Each group holds one dataset per extraction radius named like
    'Rh_l2_m2_r00850.txt' with columns [u/M, Re(Rh/M), Im(Rh/M), ...]; the
    outermost radius is used. Missing negative-m modes are filled via
    equatorial symmetry h_{l,-m} = (-1)^l conj(h_{lm}).
    """
    import h5py

    modes: dict = {}
    t_ref = None
    with h5py.File(h5_path, "r") as f:
        for group in f:
            if not group.startswith("rh_"):
                continue
            best = None
            for name in f[group]:
                mm = re.match(r"Rh_l(\d+)_m(-?\d+)_r(\d+)", name)
                if mm and (best is None or int(mm.group(3)) > best[3]):
                    best = (name, int(mm.group(1)), int(mm.group(2)), int(mm.group(3)))
            if best is None:
                continue
            name, ell, m, _ = best
            data = f[group][name][:]
            t, h_lm = data[:, 0], data[:, 1] + 1j * data[:, 2]
            if t_ref is None:
                t_ref = t
            elif len(t) != len(t_ref):
                print(f"  Warning: skipping mode ({ell},{m}) -- time grid differs")
                continue
            modes[(ell, m)] = h_lm

    if t_ref is None:
        raise ValueError(f"No rh_lm strain groups found in {h5_path}")

    for (ell, m), h_lm in list(modes.items()):
        if (ell, -m) not in modes:
            modes[(ell, -m)] = (-1) ** ell * np.conj(h_lm)

    return _CoReModes(t_ref, modes)


def load_core_simulation(core_id: str, core_run: str | None, core_cache: str) -> dict:
    """Load one CoRe (BAM/THC/Hyb) simulation into a metadata/waveform dict.

    BNS simulations carry a fixed physical mass, taken from the metadata.
    """
    dbkey, repo = _core_repo_name(core_id)
    cache_dir = Path(core_cache).expanduser()
    print(f"  Loading {dbkey} from CoRe (cache: {cache_dir})...")

    md = _parse_core_metadata(_core_fetch(repo, "metadata_main.txt", cache_dir))

    runs = [r.strip() for r in md.get("available_runs", "R01").split(",")]
    run = core_run or runs[0]
    if run not in runs:
        raise ValueError(f"{dbkey}: run '{run}' not in available runs {runs}")

    h5_path = _core_fetch(repo, f"{run}/data.h5", cache_dir)
    h = _load_core_modes(h5_path)

    M_tot = float(md["id_mass"])

    mA = float(md["id_mass_starA"])
    mB = float(md["id_mass_starB"])
    chiA = _parse_vector(md.get("id_spin_starA", "0, 0, 0"))
    chiB = _parse_vector(md.get("id_spin_starB", "0, 0, 0"))
    lamA = _parse_vector(md.get("id_Lambdaell_starA", "0"))[0]  # l=2 deformability
    lamB = _parse_vector(md.get("id_Lambdaell_starB", "0"))[0]

    # Order so that m1 >= m2
    if mA >= mB:
        m1, m2, chi1, chi2, lam1, lam2 = mA, mB, chiA, chiB, lamA, lamB
    else:
        m1, m2, chi1, chi2, lam1, lam2 = mB, mA, chiB, chiA, lamB, lamA

    chi1 /= m1**2
    chi2 /= m2**2
    Mc_arr, eta_arr = ms_to_Mc_eta(jnp.array([m1, m2]))

    return {
        "nr_id": dbkey,
        "source": f"CoRe/{run}",
        "h": h,
        "m1": m1,
        "m2": m2,
        "M_tot": M_tot,
        "Mc": float(Mc_arr),
        "eta": float(eta_arr),
        "q": m1 / m2,
        "chi1": chi1,
        "chi2": chi2,
        "lambda1": float(lam1),
        "lambda2": float(lam2),
        "relax_t": float(h.t[0]),  # no junk cut; Tukey taper handles the edges
        "eos": md.get("id_eos"),
    }


# ---------------------------------------------------------------------------
# NR modes -> frequency domain
# ---------------------------------------------------------------------------

def _strain_scale(M_tot_solar: float, dist_mpc: float) -> float:
    """Dimensionless -> physical strain prefactor: G*M / (c^2 * D)."""
    return G * M_tot_solar * MSUN / (C**2 * dist_mpc * MPC)


def _swsh(ell: int, m: int, iota: float) -> float:
    """Spin-weight -2 spherical harmonic _{-2}Y_{lm}(iota, phi=0), real-valued."""
    fns = {2: compute_sminus2_l2, 3: compute_sminus2_l3, 4: compute_sminus2_l4}
    return float(fns[ell](float(iota), m))


def _project_22_mode(h, keep: np.ndarray, iota: float) -> np.ndarray:
    """Project (2,2) and (2,-2) modes to the complex strain h+ - i*hx."""
    Y22 = _swsh(2, 2, iota)
    Y2m2 = _swsh(2, -2, iota)
    h22 = np.array(h[:, h.index(2, 2)], dtype=complex)[keep]
    h2m2 = np.array(h[:, h.index(2, -2)], dtype=complex)[keep]
    return Y22 * h22 + Y2m2 * h2m2


def _project_all_modes(h, keep: np.ndarray, iota: float) -> np.ndarray:
    """Sum all available l=2,3,4 modes weighted by _{-2}Y_{lm}(iota, 0)."""
    hpc = np.zeros(int(keep.sum()), dtype=complex)
    for ell, m in h.LM:
        ell, m = int(ell), int(m)
        if ell not in (2, 3, 4):
            continue
        try:
            idx = h.index(ell, m)
        except (ValueError, KeyError):
            continue
        Y = _swsh(ell, m, iota)
        hpc += Y * np.array(h[:, idx], dtype=complex)[keep]
    return hpc


def nr_to_frequency_domain(
    params: dict, inclination_deg: float, distance_mpc: float,
    f_low: float, f_high: float, all_modes: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert NR WaveformModes to frequency-domain (hp, hc).

    Returns freqs (Hz, masked to [f_low, f_high]), hp_fd, hc_fd.
    """
    h = params["h"]
    iota = np.radians(inclination_deg)
    scale = _strain_scale(params["M_tot"], distance_mpc)

    t_M = np.array(h.t, dtype=float)
    t_sec = t_M * params["M_tot"] * MTSUN

    keep = t_M >= params["relax_t"]
    t_sec = t_sec[keep]

    hpc = _project_22_mode(h, keep, iota) if not all_modes else _project_all_modes(h, keep, iota)

    hp_td = scale * hpc.real
    hc_td = -scale * hpc.imag

    dt_min = np.min(np.diff(t_sec))
    dt = max(dt_min, 0.5 / f_high)
    t_uniform = np.arange(t_sec[0], t_sec[-1], dt)
    n = len(t_uniform)

    interp_kw = dict(kind="cubic", fill_value=0.0, bounds_error=False)
    hp_uniform = interp1d(t_sec, hp_td, **interp_kw)(t_uniform)
    hc_uniform = interp1d(t_sec, hc_td, **interp_kw)(t_uniform)

    # Asymmetric Tukey-style taper: cap the rise at ~10 GW cycles at f_low
    # (a fixed-fraction window is unsafe for long hybrids) and keep the fall
    # short since merger/ringdown sits at the end of the array.
    T_sig = n * dt
    n_rise = max(int(min(0.025 * T_sig, 10.0 / f_low) / dt), 2)
    n_fall = max(int(min(0.025 * T_sig, 0.01) / dt), 2)
    win = np.ones(n)
    win[:n_rise] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_rise) / n_rise))
    win[-n_fall:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_fall)[::-1] / n_fall))
    hp_uniform *= win
    hc_uniform *= win

    hp_fd_full = np.fft.rfft(hp_uniform) * dt
    hc_fd_full = np.fft.rfft(hc_uniform) * dt
    freqs_full = np.fft.rfftfreq(n, dt)

    mask = (freqs_full >= f_low) & (freqs_full <= f_high)
    return freqs_full[mask], hp_fd_full[mask], hc_fd_full[mask]


def nr_f22_start_hz(params: dict) -> float:
    """Instantaneous (2,2) GW frequency just after the relaxation time [Hz]."""
    h = params["h"]
    t_M = np.asarray(h.t, dtype=float)
    keep = t_M >= params["relax_t"]
    t_sec = t_M[keep] * params["M_tot"] * MTSUN
    h22 = np.asarray(h[:, h.index(2, 2)], dtype=complex)[keep]
    if len(t_sec) < 10:
        return 0.0
    phase = np.unwrap(np.angle(h22))
    f = np.abs(np.gradient(phase, t_sec)) / (2.0 * np.pi)
    return float(np.median(f[: max(5, len(f) // 50)]))


# ---------------------------------------------------------------------------
# Ripple waveform
# ---------------------------------------------------------------------------

def check_is_precessing(waveform_name: str) -> bool:
    return bool(ripplegw.get_waveform_metadata(waveform_name).get("is_precessing", False))


def check_is_tidal(waveform_name: str) -> bool:
    return bool(ripplegw.get_waveform_metadata(waveform_name).get("is_tidal", False))


def generate_ripple_waveform(
    waveform: str, params: dict, freqs: np.ndarray,
    inclination_deg: float, distance_mpc: float, f_ref: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ripple frequency-domain waveform on the NR frequency grid."""
    iota = np.radians(inclination_deg)
    chi1, chi2 = params["chi1"], params["chi2"]

    all_params = {
        "M_c": params["Mc"], "eta": params["eta"],
        "s1_x": float(chi1[0]), "s1_y": float(chi1[1]), "s1_z": float(chi1[2]),
        "s2_x": float(chi2[0]), "s2_y": float(chi2[1]), "s2_z": float(chi2[2]),
        "lambda_1": params.get("lambda1", 0.0), "lambda_2": params.get("lambda2", 0.0),
        "d_L": distance_mpc, "phase_c": 0.0, "iota": iota,
    }

    wf = ripplegw.waveform(waveform, f_ref=f_ref)
    theta = {name: all_params[name] for name in wf.parameter_names}

    fs = jnp.array(freqs)
    result = jax.jit(wf)(fs, theta)
    return np.array(result["p"]), np.array(result["c"])


# ---------------------------------------------------------------------------
# LAL waveform
# ---------------------------------------------------------------------------

def generate_lal_waveform(
    waveform: str, params: dict, freqs: np.ndarray,
    inclination_deg: float, distance_mpc: float, f_ref: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Generate a LALSuite frequency-domain waveform on the NR frequency grid.

    Exact-index slice onto ``freqs`` -- NOT a mask + np.interp resample. An
    earlier version of this (in ripple_nr_comparison.py) built a
    remapped 0-based frequency array and interpolated the LAL output onto
    ``freqs`` through it; when LAL's returned array fell one bin short of
    what that remap expected (float noise in the boundary comparison, or
    LAL's own internal chirp-length rounding), np.interp silently clamped
    the top bin to a stale value instead of raising. That top bin sits right
    at merger for exactly the systems most likely to trip this (high mass
    ratio, near-extremal anti-aligned spin, low merger frequency), and a
    single corrupted bin there was enough to collapse the reported match by
    tens of percent. Since df/f_low/f_high here are derived FROM freqs in the first
    place, the correspondence to LAL's own 0-based grid is an exact integer
    index, not a resampling problem -- so slice it directly and fail loudly
    if LAL's array is too short, rather than silently extrapolating.

    Returns (hp, hc) on the ``freqs`` grid, or None if LALSuite is absent or
    generation fails.
    """
    try:
        import lal
        import lalsimulation as lalsim
    except ImportError:
        print("  LALSuite not available -- skipping LAL comparison")
        return None

    m1_kg = params["m1"] * MSUN
    m2_kg = params["m2"] * MSUN
    chi1, chi2 = params["chi1"], params["chi2"]
    dist_m = distance_mpc * MPC
    iota = np.radians(inclination_deg)
    df = float(freqs[1] - freqs[0])
    f_low = float(freqs[0])
    f_high = float(freqs[-1])

    # TaylorF2 fills the half-open range [f_low/df, f_high/df): with f_high exactly on
    # the grid its array is one bin short at the top, and whenever f_low/df rounds up
    # past its integer it drops the bin at f_low -- where the PSD weight is largest
    # (9 of the 18 hybrids, a ~1e-4 ripple-vs-LAL mismatch). Moving both edges half a
    # bin outwards fixes both; the waveform is pointwise in frequency, so the bins
    # themselves are unchanged (as for IMRPhenomHM in ripple_nr_comparison.py).
    f_high_lal = f_high + 0.5 * df if waveform == "TaylorF2" else f_high
    f_low_lal = f_low - 0.5 * df if waveform == "TaylorF2" else f_low

    is_prec = check_is_precessing(waveform)
    s1x = float(chi1[0]) if is_prec else 0.0
    s1y = float(chi1[1]) if is_prec else 0.0
    s1z = float(chi1[2])
    s2x = float(chi2[0]) if is_prec else 0.0
    s2y = float(chi2[1]) if is_prec else 0.0
    s2z = float(chi2[2])

    try:
        approx = lalsim.SimInspiralGetApproximantFromString(waveform)
        lalparams = lal.CreateDict()
        if waveform in ("IMRPhenomXP", "IMRPhenomXP_NRTidalv3"):
            lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(lalparams, 222)
        if check_is_tidal(waveform):
            lalsim.SimInspiralWaveformParamsInsertTidalLambda1(
                lalparams, float(params.get("lambda1", 0.0)))
            lalsim.SimInspiralWaveformParamsInsertTidalLambda2(
                lalparams, float(params.get("lambda2", 0.0)))
        hp_lal, hc_lal = lalsim.SimInspiralChooseFDWaveform(
            m1_kg, m2_kg,
            s1x, s1y, s1z,
            s2x, s2y, s2z,
            dist_m, iota, 0.0,
            0.0, 0.0, 0.0,
            df, f_low_lal, f_high_lal, f_ref,
            lalparams, approx,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  LAL waveform generation failed: {exc}")
        return None

    i0 = int(round(f_low / df))
    n_needed = len(freqs)
    if len(hp_lal.data.data) < i0 + n_needed:
        print(
            f"  LAL waveform too short for the requested band: got "
            f"{len(hp_lal.data.data)} bins, needed {i0 + n_needed} "
            f"(f_low={f_low:.3f} Hz, df={df:.6f} Hz) -- skipping LAL "
            f"comparison rather than silently extrapolating"
        )
        return None

    hp_out = np.array(hp_lal.data.data[i0 : i0 + n_needed])
    hc_out = np.array(hc_lal.data.data[i0 : i0 + n_needed])
    return hp_out, hc_out


# ---------------------------------------------------------------------------
# PSD, mismatch, residuals
# ---------------------------------------------------------------------------

def load_etd_psd(freqs: np.ndarray) -> np.ndarray:
    """Interpolate the ET-D PSD to the given frequency grid."""
    psd_f, psd_v = np.loadtxt(str(_PSD_FILE), unpack=True)
    return np.interp(freqs, psd_f, psd_v)


def compute_mismatches(
    hp_nr: np.ndarray, hc_nr: np.ndarray,
    hp_mod: np.ndarray, hc_mod: np.ndarray,
    psd: np.ndarray, freqs: np.ndarray,
) -> dict:
    """Noise-weighted mismatch for h+, hx, and optimal combination.

    Uses pycbc.filter.match, which maximises over time shift and overall
    phase. The band-limited arrays (starting at f_low) are zero-padded down
    to DC so PyCBC's uniform DC-anchored frequency grid is satisfied; the
    band limits are enforced via the match cutoff arguments.
    """
    df = float(freqs[1] - freqs[0])
    f0_idx = int(round(freqs[0] / df))
    n_half = int(round(freqs[-1] / df)) + 1

    def _embed(h: np.ndarray) -> FrequencySeries:
        full = np.zeros(n_half, dtype=complex)
        full[f0_idx : f0_idx + len(freqs)] = h
        return FrequencySeries(full, delta_f=df)

    psd_full = np.ones(n_half)
    psd_full[f0_idx : f0_idx + len(freqs)] = psd
    psd_series = FrequencySeries(psd_full, delta_f=df)

    def _mismatch(h_nr: np.ndarray, h_mod: np.ndarray) -> float:
        m, _ = pycbc_match(
            _embed(h_nr), _embed(h_mod),
            psd=psd_series,
            low_frequency_cutoff=float(freqs[0]),
            high_frequency_cutoff=float(freqs[-1]),
            subsample_interpolation=True,
        )
        return float(1.0 - m)

    return {
        "hp": _mismatch(hp_nr, hp_mod),
        "hc": _mismatch(hc_nr, hc_mod),
        "opt": _mismatch(hp_nr + 1j * hc_nr, hp_mod + 1j * hc_mod),
    }


def residual_summary(h_nr: np.ndarray, h_mod: np.ndarray, freqs: np.ndarray) -> dict:
    """Amplitude and (detrended) phase residuals over the significant band."""
    amp_nr = np.abs(h_nr)
    amp_mod = np.abs(h_mod)
    m = amp_nr > 1e-2 * amp_nr.max()
    if m.sum() < 8:
        m = np.ones_like(amp_nr, dtype=bool)

    amp_rel = np.abs((amp_nr[m] - amp_mod[m]) / amp_nr[m])

    dphi = np.unwrap(np.angle(h_nr))[m] - np.unwrap(np.angle(h_mod))[m]
    A = np.vstack([freqs[m], np.ones(int(m.sum()))]).T
    coef, *_ = np.linalg.lstsq(A, dphi, rcond=None)
    dphi_res = np.mod(dphi - A @ coef + np.pi, 2.0 * np.pi) - np.pi

    return {
        "res_mean": float(amp_rel.mean()),
        "res_min": float(amp_rel.min()),
        "res_max": float(amp_rel.max()),
        "dphi_mean": float(np.abs(dphi_res).mean()),
        "dphi_min": float(dphi_res.min()),
        "dphi_max": float(dphi_res.max()),
    }


# ---------------------------------------------------------------------------
# One comparison
# ---------------------------------------------------------------------------

_FIELDS = [
    "nr_id", "source", "catalog", "model", "nr_modes", "status",
    "q", "eta", "Mc", "M_tot",
    "s1x", "s1y", "s1z", "s2x", "s2y", "s2z",
    "chi1_perp", "chi2_perp", "chi_eff",
    "lambda1", "lambda2", "eos",
    "inclination", "distance", "phase_c", "f_ref",
    "f_low", "f_low_eff", "f_high", "n_bins",
    "mismatch_hp", "mismatch_hc", "mismatch_opt",
    "res_mean", "res_min", "res_max",
    "dphi_mean", "dphi_min", "dphi_max",
    "mismatch_lal_hp", "mismatch_lal_hc", "mismatch_lal_opt",
    "lal_res_mean", "lal_res_min", "lal_res_max",
    "ripple_lal_selfcheck_opt", "ripple_lal_flag",
    "error",
]


def _blank(nr_id: str, model: str, nr_modes: str, args: argparse.Namespace) -> dict:
    rec = {k: "" for k in _FIELDS}
    rec.update(
        nr_id=nr_id, catalog="bns", model=model, nr_modes=nr_modes, status="error",
        inclination=round(args.inclination, 3), distance=args.distance,
        phase_c=0.0, f_ref=args.f_ref, f_low=args.f_low, f_high=args.f_high,
    )
    return rec


def run_one(nr_id: str, waveform: str, args: argparse.Namespace) -> list[dict]:
    """Return one results row per NR mode content ("22", "full") for this
    (simulation, model) pair."""

    def _blank_here(nr_modes="") -> dict:
        return _blank(nr_id, waveform, nr_modes, args)

    try:
        params = load_core_simulation(nr_id, args.core_run, args.core_cache)
    except Exception as exc:  # noqa: BLE001
        r = _blank_here()
        r["error"] = f"load: {exc}"
        return [r]

    chi1, chi2 = params["chi1"], params["chi2"]
    m1, m2 = params["m1"], params["m2"]
    chi_eff = (m1 * float(chi1[2]) + m2 * float(chi2[2])) / (m1 + m2)
    common = dict(
        source=params["source"],
        q=round(params["q"], 5), eta=round(params["eta"], 6),
        Mc=round(params["Mc"], 5), M_tot=round(params["M_tot"], 4),
        s1x=round(float(chi1[0]), 5), s1y=round(float(chi1[1]), 5),
        s1z=round(float(chi1[2]), 5),
        s2x=round(float(chi2[0]), 5), s2y=round(float(chi2[1]), 5),
        s2z=round(float(chi2[2]), 5),
        chi1_perp=round(float(np.hypot(chi1[0], chi1[1])), 5),
        chi2_perp=round(float(np.hypot(chi2[0], chi2[1])), 5),
        chi_eff=round(chi_eff, 5),
        lambda1=round(params.get("lambda1", 0.0), 3),
        lambda2=round(params.get("lambda2", 0.0), 3),
        eos=params.get("eos") or "",
    )

    # Low-frequency cutoff above the NR (2,2) start, same safety margin as
    # nr_catalog_comparison.py: the requested --f-low is a floor, raised only
    # when the NR data itself doesn't reach down that far.
    f_low_eff = args.f_low
    if not args.no_flow_autobump:
        try:
            f_start = nr_f22_start_hz(params)
            if f_start > 0 and 1.08 * f_start > f_low_eff:
                f_low_eff = float(np.ceil(1.08 * f_start))
        except Exception:  # noqa: BLE001
            pass

    if f_low_eff >= 0.9 * args.f_high:
        r = _blank_here()
        r.update(common, f_low_eff=f_low_eff,
                 error=f"NR starts too high (f_low_eff={f_low_eff:.0f} Hz)")
        return [r]

    f_ref = max(args.f_ref, f_low_eff)

    try:
        freqs, hp22, hc22 = nr_to_frequency_domain(
            params, args.inclination, args.distance, f_low_eff, args.f_high, all_modes=False)
        _, hpf, hcf = nr_to_frequency_domain(
            params, args.inclination, args.distance, f_low_eff, args.f_high, all_modes=True)
    except Exception as exc:  # noqa: BLE001
        r = _blank_here()
        r.update(common, f_low_eff=f_low_eff, f_ref=f_ref, error=f"nr_fd: {exc}")
        return [r]

    if len(freqs) < 16 or len(hpf) != len(freqs):
        r = _blank_here()
        r.update(common, f_low_eff=f_low_eff, f_ref=f_ref, n_bins=len(freqs),
                 error=f"NR grid unusable ({len(freqs)} bins)")
        return [r]

    psd = load_etd_psd(freqs)
    nr_targets = {"22": (hp22, hc22), "full": (hpf, hcf)}

    try:
        hp_rip, hc_rip = generate_ripple_waveform(
            waveform, params, freqs, args.inclination, args.distance, f_ref)
    except Exception as exc:  # noqa: BLE001
        rows = []
        for nm in nr_targets:
            r = _blank_here(nm)
            r.update(common, f_low_eff=f_low_eff, f_ref=f_ref, n_bins=len(freqs),
                     error=f"ripple: {exc}")
            rows.append(r)
        return rows

    lal_hp = lal_hc = None
    if not args.no_lal:
        lal_res = generate_lal_waveform(
            waveform, params, freqs, args.inclination, args.distance, f_ref)
        if lal_res is not None:
            lal_hp, lal_hc = lal_res

    # Self-check: ripple directly against LAL, not against NR. This is exactly
    # the check that would have caught the bug described above immediately.
    selfcheck_opt = ""
    selfcheck_flag = ""
    if lal_hp is not None:
        try:
            sc = compute_mismatches(hp_rip, hc_rip, lal_hp, lal_hc, psd, freqs)
            selfcheck_opt = f"{sc['opt']:.6e}"
            if sc["opt"] > args.selfcheck_threshold:
                selfcheck_flag = "FLAGGED"
                print(
                    f"  WARNING: ripple/LAL self-check {sc['opt']:.3e} exceeds "
                    f"threshold {args.selfcheck_threshold:.1e} for {nr_id} "
                    f"{waveform} -- mismatch_lal_* below is unreliable"
                )
        except Exception as exc:  # noqa: BLE001
            selfcheck_flag = f"error: {exc}"

    rows: list[dict] = []
    for nm, (hp_nr, hc_nr) in nr_targets.items():
        r = _blank_here(nm)
        r.update(common, f_low_eff=f_low_eff, f_ref=f_ref, n_bins=len(freqs),
                 ripple_lal_selfcheck_opt=selfcheck_opt, ripple_lal_flag=selfcheck_flag)
        try:
            mm = compute_mismatches(hp_nr, hc_nr, hp_rip, hc_rip, psd, freqs)
            rs = residual_summary(hp_nr + 1j * hc_nr, hp_rip + 1j * hc_rip, freqs)
            r.update(
                status="ok",
                mismatch_hp=f"{mm['hp']:.6e}", mismatch_hc=f"{mm['hc']:.6e}",
                mismatch_opt=f"{mm['opt']:.6e}",
                res_mean=f"{rs['res_mean']:.6e}", res_min=f"{rs['res_min']:.6e}",
                res_max=f"{rs['res_max']:.6e}",
                dphi_mean=f"{rs['dphi_mean']:.6e}", dphi_min=f"{rs['dphi_min']:.6e}",
                dphi_max=f"{rs['dphi_max']:.6e}",
            )
            if lal_hp is not None:
                mml = compute_mismatches(hp_nr, hc_nr, lal_hp, lal_hc, psd, freqs)
                rsl = residual_summary(hp_nr + 1j * hc_nr, lal_hp + 1j * lal_hc, freqs)
                r.update(
                    mismatch_lal_hp=f"{mml['hp']:.6e}",
                    mismatch_lal_hc=f"{mml['hc']:.6e}",
                    mismatch_lal_opt=f"{mml['opt']:.6e}",
                    lal_res_mean=f"{rsl['res_mean']:.6e}",
                    lal_res_min=f"{rsl['res_min']:.6e}",
                    lal_res_max=f"{rsl['res_max']:.6e}",
                )
        except Exception as exc:  # noqa: BLE001
            r["error"] = f"compare: {exc}"
        rows.append(r)

    return rows


# ---------------------------------------------------------------------------
# Results IO
# ---------------------------------------------------------------------------

def load_done(path: Path) -> set[tuple[str, str]]:
    """(nr_id, model) pairs already present, so a rerun can skip them."""
    if not path.exists():
        return set()
    with path.open() as f:
        return {
            (row["nr_id"], row["model"])
            for row in csv.DictReader(f)
            if row.get("nr_id")
        }


def append_rows(path: Path, recs: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(recs)


def summarize(path: Path) -> None:
    if not path.exists():
        return
    with path.open() as f:
        rows = list(csv.DictReader(f))
    ok = [r for r in rows if r["status"] == "ok" and r["mismatch_opt"]]
    n_fail = sum(r["status"] != "ok" for r in rows)
    flagged = sorted({r["nr_id"] for r in rows if r.get("ripple_lal_flag")})
    print(f"\n{'=' * 68}\n  Summary: {path}")
    print(f"  {len(rows)} rows, {len(ok)} scored, {n_fail} failed")
    if flagged:
        print(f"  {len(flagged)} nr_id(s) FLAGGED (ripple/LAL disagree with "
              f"each other -- mismatch_lal_* unreliable): {', '.join(flagged)}")
    if not ok:
        return

    groups: dict[tuple[str, str], list[float]] = {}
    for r in ok:
        groups.setdefault((r["model"], r["nr_modes"]), []).append(float(r["mismatch_opt"]))
    print(f"  {'model':<24s} {'NR':<6s} {'N':>5s}  {'median':>10s} "
          f"{'90th pct':>10s} {'max':>10s}")
    for (model, nm), vals in sorted(groups.items()):
        v = np.array(vals)
        print(f"  {model:<24s} {nm:<6s} {len(v):5d}  {np.median(v):10.3e} "
              f"{np.percentile(v, 90):10.3e} {v.max():10.3e}")


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--ids", nargs="+", metavar="ID", default=None,
                   help="CoRe IDs to run (default: the 18 known TEOBResumS-NR "
                        "hybrids, Hyb:0001-0018; see module docstring)")
    p.add_argument("--discover", action="store_true",
                   help="Query the CoRe GitLab API for the current Hyb_* "
                        "project list instead of using the built-in default")
    p.add_argument("--waveform", nargs="+", default=None,
                   help=f"Model(s) to compare (default: {DEFAULT_WAVEFORMS})")

    p.add_argument("--f-low", type=float, default=DEFAULT_F_LOW,
                   help=f"Low-frequency cutoff in Hz (default: {DEFAULT_F_LOW})")
    p.add_argument("--f-high", type=float, default=DEFAULT_F_HIGH,
                   help=f"High-frequency cutoff in Hz (default: {DEFAULT_F_HIGH})")
    p.add_argument("--f-ref", type=float, default=None,
                   help="Reference frequency in Hz (default: match f-low)")
    p.add_argument("--no-flow-autobump", action="store_true",
                   help="Do not raise f-low above the NR (2,2) start frequency")

    p.add_argument("--distance", type=float, default=500.0,
                   help="Luminosity distance in Mpc (default 500; irrelevant to mismatch)")
    p.add_argument("--inclination", type=float, default=60.0,
                   help="Inclination in degrees (default 60)")

    p.add_argument("--core-run", type=str, default=None,
                   help="CoRe run label (e.g. R01); default: first available")
    p.add_argument("--core-cache", type=str,
                   default=str(Path.home() / ".cache" / "core_db"),
                   help="CoRe download cache dir (default ~/.cache/core_db)")

    p.add_argument("--results", type=str,
                   default="outdir/nr/nr_catalog_comparison_bns_hybrids.csv",
                   help="Results CSV path")
    p.add_argument("--no-lal", action="store_true",
                   help="Skip the LALSuite cross-check (ripple only)")
    p.add_argument("--selfcheck-threshold", type=float, default=DEFAULT_SELFCHECK_THRESHOLD,
                   help="Flag rows where ripple and LAL disagree with EACH "
                        "OTHER (not vs NR) by more than this in mismatch_opt "
                        "terms (default: 1e-3)")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute (nr_id, model) pairs already in the results CSV")
    p.add_argument("--dry-run", action="store_true",
                   help="List the simulations and models, then exit")

    args = p.parse_args()
    if args.f_ref is None:
        args.f_ref = args.f_low
    if args.waveform is None:
        args.waveform = DEFAULT_WAVEFORMS
    return args


def main() -> None:
    args = parse_args()

    if args.ids:
        ids = args.ids
    elif args.discover:
        print("Querying CoRe GitLab for the current Hyb_* project list ...")
        ids = discover_hyb_ids()
        print(f"  found {len(ids)}: {', '.join(ids)}")
    else:
        ids = DEFAULT_HYB_IDS

    print(f"{len(ids)} hybrid(s) x {len(args.waveform)} model(s) selected")

    if args.dry_run:
        for nr_id in ids:
            for waveform in args.waveform:
                print(f"  {nr_id:<12s} -> {waveform}")
        return

    results_path = Path(args.results).resolve()
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and results_path.exists():
        results_path.unlink()
    done = load_done(results_path)
    if done:
        print(f"  {len(done)} (nr_id, model) pair(s) already in "
              f"{results_path.name}; skipping (use --overwrite to redo)")

    import time
    t0 = time.time()
    n_total = len(ids) * len(args.waveform)
    i = 0
    for nr_id in ids:
        for waveform in args.waveform:
            i += 1
            if (nr_id, waveform) in done:
                continue
            dt = time.time() - t0
            print(f"\n[{i}/{n_total}  {dt / 60:.1f} min]  {nr_id}  {waveform}")
            recs = run_one(nr_id, waveform, args)
            append_rows(results_path, recs)
            for r in recs:
                if r["status"] == "ok":
                    print(f"    NR={r['nr_modes']:<4s} mm_opt={r['mismatch_opt']}  "
                          f"lal={r['mismatch_lal_opt'] or 'n/a'}")
                else:
                    print(f"    {r['status']}: {r['error']}")

    summarize(results_path)


if __name__ == "__main__":
    main()
