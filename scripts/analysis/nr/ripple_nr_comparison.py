#!/usr/bin/env python3
"""
Compare ripple JAX waveforms against NR simulations from the SXS catalogue
(BBH) and the CoRe database (BNS; http://www.computational-relativity.org).

NR IDs are dispatched on their prefix:
  SXS:BBH:0305   → SXS catalogue (BBH, scale-free; uses --total-mass)
  BAM:0001       → CoRe database, BAM code (BNS, fixed physical mass)
  THC:0001       → CoRe database, THC code (BNS, fixed physical mass)
  Hyb:0001       → CoRe database, EOB-NR hybrid (BNS, fixed physical mass)

Usage examples
--------------
  # List non-precessing BBH with q <= 2
  python ripple_nr_comparison.py --list-catalog --non-precessing-only --q-max 2

  # Compare aligned-spin simulation with IMRPhenomXAS
  python ripple_nr_comparison.py --nr-ids SXS:BBH:0305 \\
      --waveform IMRPhenomXAS --total-mass 60 --output comparison.png

  # Compare precessing simulation with IMRPhenomXP, all modes
  python ripple_nr_comparison.py --nr-ids SXS:BBH:0308 \\
      --waveform IMRPhenomXP --total-mass 60 --inclination 30 --all-modes

  # Compare a CoRe BNS hybrid with a tidal model (note the BNS-appropriate band)
  python ripple_nr_comparison.py --nr-ids Hyb:0001 \\
      --waveform IMRPhenomXAS_NRTidalv3 --f-low 30 --f-high 2048
"""

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)

# On-disk cache of XLA-compiled programs, shared by every process (and every
# later run) that uses the same jax / jaxlib / hardware.  Set the
# RIPPLE_NR_JAX_CACHE environment variable to move it.  See RippleTemplate.
_JAX_CACHE_DIR = Path(os.environ.get("RIPPLE_NR_JAX_CACHE",
                                      Path.home() / ".cache" / "ripple_nr_jax"))
jax.config.update("jax_compilation_cache_dir", str(_JAX_CACHE_DIR))

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import quaternionic
import sxs
from pycbc.filter import match as pycbc_match
from scipy.optimize import dual_annealing
from pycbc.types import FrequencySeries

# ---------------------------------------------------------------------------
# Ripple imports — resolve paths relative to this file
# ---------------------------------------------------------------------------
# RIPPLE_SRC points at a ripple checkout; default is a ripple/ clone at the repository root.
_RIPPLE_ROOT = Path(os.environ.get("RIPPLE_SRC",
                                   Path(__file__).resolve().parents[3] / "ripple"))
sys.path.insert(0, str(_RIPPLE_ROOT / "src"))

import ripplegw
from ripplegw.conversions import ms_to_Mc_eta
from ripplegw.constants import MPC, MSUN, MTSUN

_PSD_FILE = _RIPPLE_ROOT / "tests" / "psds" / "ET_D_psd.txt"

# All ripple frequency-domain CBC waveforms (registry-discovered — stays in
# sync automatically as models are added/removed upstream).
SUPPORTED_WAVEFORMS = sorted(ripplegw.list_waveforms(domain="FD"))


def all_cbc_waveforms(is_tidal: bool, is_precessing: bool | None = None) -> list[str]:
    """Every registered ripple FD CBC waveform matching this tidal-ness.

    Used as nr_catalog_comparison.py's default model set (run every
    applicable model rather than a single curated pair), so a new model
    added to ripple's registry is picked up automatically.

    ``is_precessing``, when given, additionally restricts the result to
    models whose own ``is_precessing`` registry flag matches -- i.e. only
    precessing models for a precessing NR system, only aligned-spin models
    for an aligned one. Without this filter every registered model of the
    right tidal-ness runs against every simulation, which wastes most of its
    cost: the precessing models (IMRPhenomXP, IMRPhenomXPHM, IMRPhenomPv2)
    are far more expensive per waveform than the aligned-spin ones and are a
    poor comparison anyway for a system whose spins are actually aligned
    (and vice versa).
    """
    out = []
    for name in SUPPORTED_WAVEFORMS:
        meta = ripplegw.get_waveform_metadata(name)
        if meta.get("source_type") != "cbc":
            continue
        if bool(meta.get("is_tidal", False)) != is_tidal:
            continue
        if is_precessing is not None and bool(meta.get("is_precessing", False)) != is_precessing:
            continue
        out.append(name)
    return out


def check_is_precessing(waveform_name: str) -> bool:
    """Check if the given waveform includes precession.

    Args:
        waveform_name: Name of the waveform approximant.

    Returns:
        True if the waveform includes precession, False otherwise.
    """
    return bool(ripplegw.get_waveform_metadata(waveform_name).get("is_precessing", False))


# (l, m) multipoles (positive-m; the -m partner is implied by equatorial
# symmetry) that each higher-mode ripple/LAL waveform family actually
# synthesizes. Every other registered waveform (IMRPhenomD, IMRPhenomXAS,
# IMRPhenomXP, IMRPhenomPv2, TaylorF2 and their tidal variants) is a
# quadrupole-only model: it only ever produces the (2, +-2) mode, so its NR
# comparison target is already the "22" one -- no separate entry needed.
_HM_LM_CONTENT: dict[str, tuple[tuple[int, int], ...]] = {
    "IMRPhenomXHM":  ((2, 1), (2, 2), (3, 2), (3, 3), (4, 4)),
    "IMRPhenomXPHM": ((2, 1), (2, 2), (3, 2), (3, 3), (4, 4)),
    "IMRPhenomHM":   ((2, 1), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4)),
}


def model_lm_content(waveform_name: str) -> tuple[tuple[int, int], ...] | None:
    """(l, m) multipoles this waveform actually synthesizes, or None if it's
    quadrupole-only (i.e. its higher-mode NR target would just duplicate the
    (2,2)-only one). Used to restrict the NR comparison target to exactly the
    modes a higher-mode model can produce, rather than every SXS-available
    l = 2, 3, 4 multipole -- comparing against a mode no model can ever
    synthesize (e.g. (3,1), (4,1), (4,2)) isn't a meaningful test of it.
    """
    return _HM_LM_CONTENT.get(waveform_name)


def check_is_tidal(waveform_name: str) -> bool:
    """Check if the given waveform models tidal deformability.

    Args:
        waveform_name: Name of the waveform approximant.

    Returns:
        True if the waveform is tidal, False otherwise.
    """
    return bool(ripplegw.get_waveform_metadata(waveform_name).get("is_tidal", False))

def compute_overlap_loss(
    h1: jnp.ndarray, h2: jnp.ndarray, psd: jnp.ndarray, frequencies: jnp.ndarray
) -> float:
    """Compute 1 - overlap with improved numerical precision for near-unity overlaps.

    Uses the numerically stable identity:
        1 - C/sqrt(A*B) = (A*B - C²) / (sqrt(A*B) * (sqrt(A*B) + C))
    where A = <h1|h1>, B = <h2|h2>, C = Re(<h1|h2>).

    No maximization over time or phase is performed.
    """
    h1_sq = noise_weighted_inner_product(h1, h1, psd, frequencies)
    h2_sq = noise_weighted_inner_product(h2, h2, psd, frequencies)
    h1_h2 = _noise_weighted_inner_product_complex(h1, h2, psd, frequencies).real
    denom = jnp.sqrt(h1_sq * h2_sq)
    overlap_loss = (h1_sq * h2_sq - h1_h2**2) / (denom * (denom + h1_h2))
    return jnp.clip(overlap_loss, 0.0)

def noise_weighted_inner_product(
    h1: jnp.ndarray, h2: jnp.ndarray, psd: jnp.ndarray, frequencies: jnp.ndarray
) -> float:
    """Compute the noise-weighted inner product between two waveforms.

    Args:
        h1: First waveform.
        h2: Second waveform.
        psd: Power spectral density.
        frequencies: Frequency array.

    Returns:
        Noise-weighted inner product (h1|h2), real part only.
        Use noise_weighted_inner_product_complex for phase-sensitive operations.
    """
    from jax.scipy.integrate import trapezoid

    integrand = jnp.conj(h1) * h2 / psd
    return 4 * trapezoid(integrand, x=frequencies, axis=-1).real


def _noise_weighted_inner_product_complex(
    h1: jnp.ndarray, h2: jnp.ndarray, psd: jnp.ndarray, frequencies: jnp.ndarray
) -> complex:
    """Complex noise-weighted inner product, retaining phase information."""
    from jax.scipy.integrate import trapezoid

    integrand = jnp.conj(h1) * h2 / psd
    return 4 * trapezoid(integrand, x=frequencies, axis=-1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare ripple waveforms to NR simulations (SXS catalogue / CoRe database)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "--nr-ids", "--sxs-ids", dest="nr_ids", nargs="+", metavar="ID",
        help="NR simulation IDs: SXS:BBH:0305, BAM:0001, THC:0001, Hyb:0001 ...",
    )
    p.add_argument("--core-run", type=str, default=None,
                   help="CoRe run to use (e.g. R01). Default: first available run")
    p.add_argument("--core-cache", type=str,
                   default=str(Path.home() / ".cache" / "core_db"),
                   help="Local cache directory for CoRe downloads "
                        "(default: ~/.cache/core_db)")
    p.add_argument("--list-catalog", action="store_true",
                   help="Print filtered SXS catalog and exit")
    p.add_argument("--precessing-only", action="store_true",
                   help="Catalog filter: precessing BBH only")
    p.add_argument("--non-precessing-only", action="store_true",
                   help="Catalog filter: aligned-spin BBH only")
    p.add_argument("--eccentric", action="store_true",
                   help="Include eccentric simulations (default: non-eccentric only)")
    p.add_argument("--q-min", type=float, default=None,
                   help="Minimum mass ratio m1/m2 (≥1) for catalog filter")
    p.add_argument("--q-max", type=float, default=None,
                   help="Maximum mass ratio for catalog filter")

    p.add_argument("--waveform", type=str, default="IMRPhenomXAS",
                   choices=SUPPORTED_WAVEFORMS,
                   help="Ripple waveform model (default: IMRPhenomXAS)")

    p.add_argument("--total-mass", type=float, default=60.0,
                   help="Total mass M_tot in solar masses — sets physical scale (default: 60)")
    p.add_argument("--distance", type=float, default=500.0,
                   help="Luminosity distance in Mpc (default: 500)")
    p.add_argument("--inclination", type=float, default=0.0,
                   help="Inclination angle ι in degrees (default: 0, face-on)")

    p.add_argument("--f-low",  type=float, default=20.0,
                   help="Low-frequency cutoff in Hz (default: 20)")
    p.add_argument("--f-high", type=float, default=1024.0,
                   help="High-frequency cutoff in Hz (default: 1024)")
    p.add_argument("--f-ref",  type=float, default=None,
                   help="Reference frequency for the template in Hz (default: the "
                        "frequency the SXS spins / source frame are defined at, "
                        "i.e. the NR reference GW frequency; f-low for CoRe)")
    p.add_argument("--pad", type=float, default=DEFAULT_PAD_M,
                   help="Pad the preprocessed NR strain by this many M on EACH "
                        f"side before the FFT (default: {DEFAULT_PAD_M:g}, the "
                        "value in the sxs preprocessing tutorial; 0 = none). "
                        "Refines df and gives the match's time-shift room")

    p.add_argument("--all-modes", action="store_true",
                   help="Project all SXS modes l=2,3,4 (default: (2,2)+(2,-2) only)")

    p.add_argument("--output", type=bool, default=True,
                   help="Save figure to this path (.png). If multiple IDs are given, "
                        "a per-ID suffix is appended automatically.")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip plotting; print numerical results only")

    return p.parse_args()


# ---------------------------------------------------------------------------
# SXS catalog browsing
# ---------------------------------------------------------------------------

def load_and_filter_catalog(args: argparse.Namespace) -> None:
    """Print a filtered summary of the SXS catalog."""
    import sxs
    print("Loading SXS catalog (this may take a moment on first run)...")
    simulations = sxs.load("simulations", tag="v3.0.0")
    df = simulations.dataframe.undeprecated.BBH

    if not args.eccentric:
        df = df.noneccentric

    if args.precessing_only:
        df = df.precessing
    elif args.non_precessing_only:
        df = df.nonprecessing

    if args.q_min is not None or args.q_max is not None:
        q_col = "reference_mass_ratio"
        if q_col in df.columns:
            df = df.dropna(subset=[q_col])
            if args.q_min is not None:
                df = df[df[q_col] >= args.q_min]
            if args.q_max is not None:
                df = df[df[q_col] <= args.q_max]

    display_cols = [c for c in [
        "reference_mass_ratio",
        "reference_dimensionless_spin1z",
        "reference_dimensionless_spin2z",
        "reference_chi_eff",
        "reference_chi1_perp",
        "reference_chi2_perp",
        "reference_eccentricity",
    ] if c in df.columns]

    print(f"\n{len(df)} simulations match your criteria:\n")
    print(df[display_cols].to_string(max_rows=60))
    print("\nPass the index values (e.g. SXS:BBH:0305) to --nr-ids.")


# ---------------------------------------------------------------------------
# NR mode selection
# ---------------------------------------------------------------------------

# Default one-sided padding [M] before the FFT: the value used in the sxs
# "Preprocessing for FFTs" tutorial (WaveformModes.preprocess / .pad).
DEFAULT_PAD_M = 6000.0

# The NR signal is the plus polarization (detector with F+ = 1, Fx = 0) seen
# from azimuth pi/2 in the source frame.  In the LAL convention the observer
# sits at azimuth pi/2 - phi_ref, so the nominal template (phi_ref = 0) views
# the source from the same direction.  The template polarization is
# maximised analytically, so the signal's own polarization angle is a choice
# of which detector projection of the NR waveform is compared.
SIGNAL_PHI = np.pi / 2


def nr_source_frame(meta) -> tuple[np.ndarray, float]:
    """Rotation into the LAL / lvcnr source frame at the NR reference time.

    In that frame z is the orbital angular momentum direction and x the
    separation vector pointing from body 2 to body 1.  Both are read from the
    reference-time metadata, which is expressed in the frame the SXS strain
    is delivered in.

    Returns
    -------
    R      : 3x3 matrix with v_source = R @ v_NR
    Mf_ref : M * f_GW at the reference time (dimensionless), from the
             reference orbital frequency
    """
    Omega = np.asarray(meta.reference_orbital_frequency, dtype=float)
    sep = (np.asarray(meta.reference_position1, dtype=float)
           - np.asarray(meta.reference_position2, dtype=float))
    z = Omega / np.linalg.norm(Omega)
    x = sep - (sep @ z) * z
    x /= np.linalg.norm(x)
    R = np.vstack([x, np.cross(z, x), z])
    return R, float(np.linalg.norm(Omega) / np.pi)


def _mode_subset(h: "sxs.WaveformModes", lm_content) -> "sxs.WaveformModes":
    """Copy of ``h`` with every mode outside ``lm_content`` zeroed.

    ``lm_content`` is an iterable of (l, m); each (l, -m) partner is kept
    too.  ``WaveformModes`` has no fancy mode indexing, and zeroing keeps
    the (l, m) layout that ``.evaluate`` expects.
    """
    keep = np.zeros(h.n_modes, dtype=bool)
    for ell, m in lm_content:
        for mm in (m, -m):
            try:
                keep[h.index(ell, mm)] = True
            except (ValueError, KeyError, IndexError):
                pass
    out = h.copy()
    out.ndarray[:, ~keep] = 0.0
    return out


# ---------------------------------------------------------------------------
# Load SXS simulation
# ---------------------------------------------------------------------------

def load_sxs_simulation(sxs_id: str, args: argparse.Namespace) -> dict:
    """Load one SXS simulation and return a metadata/waveform dict."""
    print(f"  Loading {sxs_id}...")
    sim = sxs.load(sxs_id)
    meta = sim.metadata

    m1_frac = float(meta.reference_mass1)   # fraction of total mass
    m2_frac = float(meta.reference_mass2)
    M_tot = args.total_mass
    m1 = m1_frac * M_tot
    m2 = m2_frac * M_tot

    Mc_arr, eta_arr = ms_to_Mc_eta(jnp.array([m1, m2]))
    Mc  = float(Mc_arr)
    eta = float(eta_arr)

    # Put strain and spins in the source frame (z = L_N, x = separation) at
    # the NR reference time; sxs rotates the mode decomposition itself.
    R, Mf_ref = nr_source_frame(meta)
    h = sim.h.rotate(quaternionic.array.from_rotation_matrix(R.T))
    chi1 = R @ np.array(meta.reference_dimensionless_spin1, dtype=float)
    chi2 = R @ np.array(meta.reference_dimensionless_spin2, dtype=float)

    return {
        "nr_id": sxs_id,
        "source": "SXS",
        "h": h,
        # GW frequency at which the spins / frame above are defined [Hz]
        "f_ref_hz": Mf_ref / (M_tot * sxs.m_sun_in_seconds),
        "m1": m1,
        "m2": m2,
        "M_tot": M_tot,
        "Mc": Mc,
        "eta": eta,
        "q": m1 / m2,
        "chi1": chi1,
        "chi2": chi2,
        "lambda1": 0.0,
        "lambda2": 0.0,
        "relax_t": float(meta.relaxation_time),   # in units of M
        "f_start_hz": None,
        # BBH: ringdown is flattened at merger + 100..200 M (sxs default)
        "keep_post_merger": False,
    }


# ---------------------------------------------------------------------------
# Load CoRe simulation (BAM / THC / Hyb)
# ---------------------------------------------------------------------------
#
# The CoRe database (http://www.computational-relativity.org) hosts its
# waveforms as git-LFS repositories on a GitLab instance.  The raw-file
# endpoint resolves LFS pointers server-side, so plain HTTPS downloads work
# without git-lfs or watpy.  Files are cached under --core-cache.

_CORE_BASE = "https://core-gitlfs.tpi.uni-jena.de/core_database"


def _core_repo_name(core_id: str) -> tuple[str, str]:
    """Normalise 'bam:1' → ('BAM:0001', 'BAM_0001')."""
    code, _, num = core_id.partition(":")
    canonical = {"BAM": "BAM", "THC": "THC", "HYB": "Hyb"}.get(code.upper())
    if canonical is None or not num.strip().isdigit():
        raise ValueError(f"Invalid CoRe ID '{core_id}' (expected BAM:NNNN, THC:NNNN or Hyb:NNNN)")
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


def _load_core_modes(h5_path: Path) -> "sxs.WaveformModes":
    """Read rh_lm groups from a CoRe data.h5 into an ``sxs.WaveformModes``.

    Each group holds one dataset per extraction radius named like
    'Rh_l2_m2_r00850.txt' with columns [u/M, Re(Rh/M), Im(Rh/M), ...];
    the outermost radius is used.  Missing negative-m modes are filled
    via equatorial symmetry h_{l,-m} = (-1)^l conj(h_{lm}).  The result has
    the full (l, m) layout for l = 2..l_max (modes CoRe doesn't provide are
    zero), so it can be sliced / evaluated / preprocessed like an SXS
    waveform.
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
                print(f"  Warning: skipping mode ({ell},{m}) — time grid differs")
                continue
            modes[(ell, m)] = h_lm

    if t_ref is None:
        raise ValueError(f"No rh_lm strain groups found in {h5_path}")

    for (ell, m), h_lm in list(modes.items()):
        if (ell, -m) not in modes:
            modes[(ell, -m)] = (-1) ** ell * np.conj(h_lm)

    ell_max = max(ell for ell, _ in modes)
    lm_layout = [(ell, m) for ell in range(2, ell_max + 1) for m in range(-ell, ell + 1)]
    data = np.zeros((len(t_ref), len(lm_layout)), dtype=complex)
    for j, lm in enumerate(lm_layout):
        if lm in modes:
            data[:, j] = modes[lm]

    return sxs.WaveformModes(
        data, time=np.asarray(t_ref, dtype=float), time_axis=0, modes_axis=1,
        ell_min=2, ell_max=ell_max, spin_weight=-2, data_type="h",
        frame_type="inertial",
    )


def load_core_simulation(core_id: str, args: argparse.Namespace) -> dict:
    """Load one CoRe (BAM/THC/Hyb) simulation and return a metadata/waveform dict.

    BNS simulations carry a fixed physical mass, so the metadata mass is
    used and --total-mass is ignored.
    """
    dbkey, repo = _core_repo_name(core_id)
    cache_dir = Path(args.core_cache).expanduser()
    print(f"  Loading {dbkey} from CoRe (cache: {cache_dir})...")

    md = _parse_core_metadata(_core_fetch(repo, "metadata_main.txt", cache_dir))

    runs = [r.strip() for r in md.get("available_runs", "R01").split(",")]
    run = args.core_run or runs[0]
    if run not in runs:
        raise ValueError(f"{dbkey}: run '{run}' not in available runs {runs}")

    h5_path = _core_fetch(repo, f"{run}/data.h5", cache_dir)
    h = _load_core_modes(h5_path)

    M_tot = float(md["id_mass"])
    print(f"  BNS with fixed physical mass: M_tot = {M_tot:.4f} M☉ (--total-mass is ignored)")

    mA = float(md["id_mass_starA"])
    mB = float(md["id_mass_starB"])
    chiA = _parse_vector(md.get("id_spin_starA", "0, 0, 0"))
    chiB = _parse_vector(md.get("id_spin_starB", "0, 0, 0"))
    lamA = _parse_vector(md.get("id_Lambdaell_starA", "0"))[0]  # ℓ=2 deformability
    lamB = _parse_vector(md.get("id_Lambdaell_starB", "0"))[0]

    # Order so that m1 >= m2
    if mA >= mB:
        m1, m2, chi1, chi2, lam1, lam2 = mA, mB, chiA, chiB, lamA, lamB
    else:
        m1, m2, chi1, chi2, lam1, lam2 = mB, mA, chiB, chiA, lamB, lamA

    Mc_arr, eta_arr = ms_to_Mc_eta(jnp.array([m1, m2]))

    try:
        f_start = float(md["id_gw_frequency_Hz"])
    except (KeyError, ValueError):
        f_start = None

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
        "relax_t": float(h.t[0]),   # no junk cut; the taper handles the start
        "f_start_hz": f_start,
        # BNS: keep the post-merger signal; only fade the last ~10 ms (the
        # BBH default of flattening at merger + 100..200 M would discard it)
        "keep_post_merger": True,
    }


# ---------------------------------------------------------------------------
# Load SXS BHNS simulation
# ---------------------------------------------------------------------------
#
# BHNS differs from the scale-free BBH entries in four ways that matter here.
#   * Physical scale.  SpEC's BHNS runs are in G = c = M_sun = 1: the NS mass is
#     1.4 in the metadata, so ``reference_mass{1,2}`` are masses in M_sun and the
#     total mass M_tot = m1 + m2 is fixed, not a free ``--total-mass``.
#   * Mixed units.  The strain's time axis is in units of M_tot (as for BBH), but
#     the metadata times (``relaxation_time``) and the orbital frequency are in
#     the M_sun code units, so they are converted here.
#   * Tides.  The catalogue has no tidal deformability, only the EOS.  Lambda_2 of
#     the NS comes from ``bhns_lambda.py`` (TOV + Love number) via
#     ``bhns_lambda.json``; the BH has no deformability.
#   * Patchy metadata.  Some entries have a scalar or NaN ``reference_orbital_
#     frequency`` / NS spin.  All ten simulations are aligned-spin, so L is along
#     +z in the NR frame and the missing pieces fall back to that.

_BHNS_LAMBDA_FILE = Path(os.environ.get(
    "BHNS_LAMBDA_JSON", Path(__file__).resolve().parent / "bhns_lambda.json"))


def _finite_vector(v) -> np.ndarray | None:
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.size and np.all(np.isfinite(a)) else None


def bhns_source_frame(meta, M_tot: float) -> tuple[np.ndarray, float]:
    """Rotation into the LAL source frame for an aligned-spin BHNS, and f_ref [Hz].

    Same frame as ``nr_source_frame`` (z = orbital angular momentum, x = separation
    from body 2 to body 1), except that ``reference_orbital_frequency`` may be a
    scalar (then L is along +z) and the reference positions may be missing (then x
    is any in-plane axis, which only sets an orbital phase the aligned-spin match
    maximises over anyway).  The frequency is in 1/M_sun, so the GW reference
    frequency is Omega / (pi * M_sun[s]).
    """
    Omega = _finite_vector(meta.get("reference_orbital_frequency"))
    if Omega is None:
        raise ValueError("no reference_orbital_frequency in the metadata")
    if Omega.ndim == 0:
        Omega = np.array([0.0, 0.0, float(Omega)])
    z = Omega / np.linalg.norm(Omega)
    p1, p2 = (_finite_vector(meta.get("reference_position1")),
              _finite_vector(meta.get("reference_position2")))
    sep = p1 - p2 if p1 is not None and p2 is not None else np.array([1.0, 0.0, 0.0])
    x = sep - (sep @ z) * z
    x /= np.linalg.norm(x)
    R = np.vstack([x, np.cross(z, x), z])
    return R, float(np.linalg.norm(Omega) / (np.pi * sxs.m_sun_in_seconds))


def load_bhns_simulation(sxs_id: str, args: argparse.Namespace) -> dict:
    """Load one SXS BHNS simulation and return a metadata/waveform dict."""
    print(f"  Loading {sxs_id}...")
    lam_table = json.loads(_BHNS_LAMBDA_FILE.read_text())
    if sxs_id not in lam_table:
        raise KeyError(f"{sxs_id} has no entry in {_BHNS_LAMBDA_FILE}; run bhns_lambda.py")
    sim = sxs.load(sxs_id)
    meta = sim.metadata

    m1 = float(meta.reference_mass1)       # black hole, M_sun
    m2 = float(meta.reference_mass2)       # neutron star, M_sun
    M_tot = m1 + m2
    Mc_arr, eta_arr = ms_to_Mc_eta(jnp.array([m1, m2]))
    Mc, eta = float(Mc_arr), float(eta_arr)

    R, f_ref_hz = bhns_source_frame(meta, M_tot)
    h = sim.h.rotate(quaternionic.array.from_rotation_matrix(R.T))
    chi1 = R @ np.asarray(meta.reference_dimensionless_spin1, dtype=float)
    spin2 = _finite_vector(meta.get("reference_dimensionless_spin2"))
    if spin2 is None:                      # not measured at the reference time: use the initial data's
        spin2 = _finite_vector(meta.get("initial_dimensionless_spin2"))
    chi2 = R @ (spin2 if spin2 is not None else np.zeros(3))

    return {
        "nr_id": sxs_id,
        "source": "SXS",
        "h": h,
        "f_ref_hz": f_ref_hz,
        "m1": m1,
        "m2": m2,
        "M_tot": M_tot,
        "Mc": Mc,
        "eta": eta,
        "q": m1 / m2,
        "chi1": chi1,
        "chi2": chi2,
        "lambda1": 0.0,
        "lambda2": float(lam_table[sxs_id]["Lambda"]),
        "relax_t": float(meta.relaxation_time) / M_tot,    # M_sun -> units of M_tot
        "f_start_hz": None,
        # same as BBH: the post-merger signal is flattened at merger + 100..200 M,
        # or earlier if the run stops sooner (see nr_to_frequency_domain)
        "keep_post_merger": False,
        "adapt_ringdown": True,
    }


def load_nr_simulation(nr_id: str, args: argparse.Namespace) -> dict:
    """Dispatch an NR ID to the SXS or CoRe loader based on its prefix."""
    prefix = nr_id.split(":")[0].upper()
    if prefix == "SXS" and nr_id.upper().startswith("SXS:BHNS:"):
        return load_bhns_simulation(nr_id, args)
    if prefix == "SXS":
        return load_sxs_simulation(nr_id, args)
    if prefix in ("BAM", "THC", "HYB"):
        return load_core_simulation(nr_id, args)
    raise ValueError(
        f"Unrecognised NR ID '{nr_id}' — expected SXS:BBH:NNNN, BAM:NNNN, "
        f"THC:NNNN or Hyb:NNNN"
    )


# ---------------------------------------------------------------------------
# NR modes → frequency domain
# ---------------------------------------------------------------------------

def nr_to_frequency_domain(
    params: dict,
    args: argparse.Namespace,
    lm_content: tuple[tuple[int, int], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert NR WaveformModes to frequency-domain (hp, hc).

    The NR side is done with sxs itself, following its "Preprocessing for
    FFTs" tutorial: junk is removed by slicing at the relaxation time, the
    observer direction is applied by ``WaveformModes.evaluate`` (via
    ``evaluate_directions``), and ``WaveformModes.preprocess`` runs
    interpolate -> taper -> transition_to_constant -> pad -> line_subtraction.

    ``lm_content``, when given, overrides ``args.all_modes`` and keeps
    exactly those (l, m) multipoles (+ their -m partners) -- see
    ``model_lm_content`` -- instead of the (2,2)-only or every-l=2,3,4-mode
    content.

    Returns
    -------
    freqs   : frequency array in Hz, masked to [f_low, f_high]
    hp_fd   : complex FD h+
    hc_fd   : complex FD h×
    """
    h = params["h"]
    iota = np.radians(args.inclination)

    # h.t is in units of the total mass M; sxs carries the unit conversions
    t_sec_per_M = params["M_tot"] * sxs.m_sun_in_seconds
    scale = (params["M_tot"] * sxs.m_sun_in_meters
             / (args.distance * 1e6 * sxs.parsec_in_meters))

    # Which multipoles make up the target
    if lm_content is not None:
        h = _mode_subset(h, lm_content)
    elif not args.all_modes:
        h = _mode_subset(h, [(2, 2)])
    else:
        h = _mode_subset(h, [(ell, m) for ell in (2, 3, 4) for m in range(-ell, ell + 1)])

    # Drop junk radiation before the relaxation time
    h = h[h.index_closest_to(params["relax_t"]):]
    t_start, t_end = float(h.t[0]), float(h.t[-1])
    T_M = t_end - t_start

    # Uniform time grid -- floor dt at Nyquist = f_high so array size stays
    # manageable (the tutorial default is the smallest existing time step)
    dt_M = max(float(np.min(np.diff(h.t))), 0.5 / args.f_high / t_sec_per_M)

    # Start taper.  A fixed-fraction window is unsafe for long signals (e.g.
    # CoRe hybrids: 2.5% of 64 s would suppress the whole late inspiral and
    # merger), so cap the rise at ~10 GW cycles at f_low.
    rise_M = min(0.025 * T_M, 10.0 / args.f_low / t_sec_per_M)

    # End of the signal.  BBH: the sxs default, flatten the ringdown between
    # merger + 100 M and + 200 M (t3 = t4 = None).  BNS: keep the post-merger
    # signal and only fade over the last ~10 ms.
    if params.get("keep_post_merger"):
        fall_M = min(0.025 * T_M, 0.01 / t_sec_per_M)
        t3, t4 = t_end - fall_M, t_end - dt_M
    elif params.get("adapt_ringdown"):
        # sxs flattens the ringdown between peak + 100 M and peak + 200 M.  Some BHNS
        # runs stop before that (as little as ~35 M after the peak, with the ringdown
        # not yet decayed), which leaves the window outside the data.  There, fade
        # over the second half of what is available.
        t_peak = float(h.max_norm_time())
        if t_end - t_peak < 200.0 + dt_M:
            t3, t4 = t_peak + 0.5 * (t_end - t_peak), t_end - dt_M
        else:
            t3 = t4 = None
    else:
        t3 = t4 = None

    pad_M = float(getattr(args, "pad", DEFAULT_PAD_M))

    s = h.preprocess(
        t1=t_start, t2=t_start + rise_M, t3=t3, t4=t4, dt=dt_M,
        evaluate_directions=(iota, SIGNAL_PHI),
        pad_length=(pad_M, pad_M),
    )

    # s is the complex strain h+ - i hx on a uniform grid
    hpc = scale * np.asarray(s)
    hp_td = hpc.real
    hc_td = -hpc.imag
    dt = float(np.mean(np.diff(s.t))) * t_sec_per_M
    n = len(hp_td)

    # FFT → frequency domain.  (WaveformModes.fourier_transform is not used:
    # it keeps only f >= 0 of the complex strain's transform, whereas the
    # match below needs the transforms of the real h+ and hx separately.)
    hp_fd_full = np.fft.rfft(hp_td) * dt
    hc_fd_full = np.fft.rfft(hc_td) * dt
    freqs_full = np.fft.rfftfreq(n, dt)

    mask  = (freqs_full >= args.f_low) & (freqs_full <= args.f_high)
    return freqs_full[mask], hp_fd_full[mask], hc_fd_full[mask]


# ---------------------------------------------------------------------------
# Ripple waveform
# ---------------------------------------------------------------------------

def resolve_f_ref(args: argparse.Namespace, params: dict, f_low: float) -> float:
    """Reference frequency at which the template's spins / phase are defined.

    An explicit ``args.f_ref`` wins.  Otherwise SXS uses the frequency the NR
    spins and source frame are defined at (which may lie below ``f_low``),
    and the other catalogues use ``f_low``.
    """
    if getattr(args, "f_ref", None) is not None:
        return float(args.f_ref)
    return float(params.get("f_ref_hz") or f_low)


# A ripple waveform is jit-compiled per input *shape* and per compile-time
# *constant*, and compiling the precessing / higher-mode models takes minutes.
# So that one compiled program serves every simulation and every process:
#   * f_ref is passed to the program as a traced value, not baked into it;
#   * the frequency grid is padded to a bucket size -- the waveforms are
#     pointwise in frequency, so the real bins come out unchanged -- which
#     leaves a handful of shapes instead of one per simulation;
#   * JAX's persistent compilation cache (_JAX_CACHE_DIR) shares the
#     XLA-compiled programs between processes and between runs, and -- when
#     the ``flatbuffers`` package is installed -- the *traced* programs are
#     shared too via ``jax.export`` (tracing is about half the cost).

_PROGRAMS: dict = {}
_FINGERPRINT: list = []

# IMRPhenomNSBH anchors its time origin at LAL's upper frequency f_max (ripple's
# ``f_max`` setting), so ripple must be built with the f_max LAL is called with --
# the grid's upper edge, as ripple's own cross-validation does (``anchor_to_band_edge``).
# It is a compile-time constant of the program, so it is set once per run, in every
# worker, by ``set_nsbh_fmax`` and is part of the program key.  Only a pure time shift
# depends on it, which the time-maximised mismatches absorb.
_NSBH_FMAX: float | None = None


def set_nsbh_fmax(f_max: float | None) -> None:
    global _NSBH_FMAX
    _NSBH_FMAX = None if f_max is None else float(f_max)


def _waveform_kwargs(waveform: str) -> dict:
    return {"f_max": _NSBH_FMAX} if waveform == "IMRPhenomNSBH" and _NSBH_FMAX else {}


def bucket_size(n: int, minimum: int = 1024) -> int:
    """Smallest of {2^k, 1.5 * 2^k} that is >= ``n`` (and >= ``minimum``).

    Padding a grid to this size wastes at most 50% of the bins.
    """
    size = minimum
    while size < n:
        size = size * 3 // 2 if (size & (size - 1)) == 0 else size * 4 // 3
    return size


def _source_fingerprint() -> str:
    """Identifies everything a traced ripple program depends on.

    Exported programs are stored on disk, so the key must change whenever
    the ripple source (this repo develops it alongside), the jax version,
    the precision mode or the backend does -- otherwise a stale program
    would be silently reused.
    """
    if not _FINGERPRINT:
        h = hashlib.sha256()
        h.update(f"{jax.__version__}|{jax.config.jax_enable_x64}|{jax.default_backend()}".encode())
        root = Path(ripplegw.__file__).resolve().parent
        for path in sorted(root.rglob("*.py")):
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
        _FINGERPRINT.append(h.hexdigest()[:20])
    return _FINGERPRINT[0]


def _load_or_export(evaluate, waveform: str, size: int, names: tuple):
    """The traced program for (waveform, size), shared through a file.

    Tracing is as expensive as the XLA compilation for the precessing models
    (about a minute for IMRPhenomXPHM) and the persistent cache does not
    cover it, so the traced program is saved with ``jax.export`` and later
    processes load it instead of tracing again.  Needs the ``flatbuffers``
    package; without it returns None and the caller traces per process.
    """
    try:
        from jax import export
        import flatbuffers  # noqa: F401  (serialization dependency)
    except ImportError:
        return None

    tag = "".join(f"-{k}{v:g}" for k, v in _waveform_kwargs(waveform).items())
    path = _JAX_CACHE_DIR / "exported" / f"{waveform}{tag}-{size}-{_source_fingerprint()}.bin"
    if path.exists():
        try:
            return export.deserialize(bytearray(path.read_bytes()))
        except Exception:  # noqa: BLE001  (unreadable / incompatible: re-export)
            pass
    spec = lambda shape: jax.ShapeDtypeStruct(shape, jnp.float64)  # noqa: E731
    exp = export.export(jax.jit(evaluate))(
        spec((size,)), {k: spec(()) for k in names}, spec(()))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")       # atomic: concurrent workers may race
    tmp.write_bytes(exp.serialize())
    os.replace(tmp, path)
    return exp


def _program(waveform: str, size: int):
    """``((freqs, theta, f_ref) -> {"p", "c"}, parameter_names)``, once per process."""
    kwargs = _waveform_kwargs(waveform)
    key = (waveform, size, tuple(kwargs.items()))
    if key not in _PROGRAMS:
        names = tuple(ripplegw.waveform(waveform).parameter_names)

        def evaluate(fs, theta, f_ref):
            return ripplegw.waveform(waveform, f_ref=f_ref, **kwargs)(fs, theta)

        exp = _load_or_export(evaluate, waveform, size, names)
        _PROGRAMS[key] = (jax.jit(exp.call if exp is not None else evaluate), names)
    return _PROGRAMS[key]


class RippleTemplate:
    """A ripple waveform on a fixed frequency grid, cheap to call repeatedly.

    The numerical optimisation calls the template thousands of times with a
    different reference phase / spin rotation on the same grid.  The compiled
    program is shared as described above, so constructing a template for a
    new simulation costs a compilation only the first time a (waveform,
    bucket size) pair is seen anywhere.
    """

    def __init__(self, waveform: str, f_ref: float, freqs: np.ndarray, params: dict,
                 distance: float):
        self._n = len(freqs)
        size = bucket_size(self._n)
        self._eval, self._names = _program(waveform, size)
        if size > self._n:                     # extend the (uniform) grid
            df = float(freqs[1] - freqs[0])
            freqs = np.concatenate([freqs, freqs[-1] + df * np.arange(1, size - self._n + 1)])
        self._fs = jnp.array(freqs)
        self._f_ref = jnp.float64(f_ref)
        self._fixed = {
            "M_c": params["Mc"], "eta": params["eta"],
            "lambda_1": params.get("lambda1", 0.0), "lambda_2": params.get("lambda2", 0.0),
            "d_L": distance,
        }

    def __call__(self, chi1, chi2, iota: float, phase_c: float = 0.0):
        # Superset of every parameter name any registered waveform might ask
        # for; each model's own `parameter_names` selects the relevant subset.
        all_params = dict(
            self._fixed,
            s1_x=float(chi1[0]), s1_y=float(chi1[1]), s1_z=float(chi1[2]),
            s2_x=float(chi2[0]), s2_y=float(chi2[1]), s2_z=float(chi2[2]),
            phase_c=float(phase_c), iota=float(iota),
        )
        theta = {name: jnp.float64(all_params[name]) for name in self._names}
        result = self._eval(self._fs, theta, self._f_ref)
        return np.array(result["p"])[: self._n], np.array(result["c"])[: self._n]


def precompile_ripple(waveforms: list[str], max_bins: int) -> None:
    """Compile every (waveform, bucket size <= max_bins) program once.

    Run this before a multi-process sweep: the programs land in the
    persistent cache, so the workers load them instead of all compiling the
    same thing at the same time.
    """
    import time

    sizes, n = [], 1
    while (n := bucket_size(n + 1)) <= max_bins:
        sizes.append(n)
    dummy = {"Mc": 25.0, "eta": 0.2}
    chi = np.array([0.1, 0.05, 0.2])
    for name in waveforms:
        for size in sizes:
            t0 = time.time()
            freqs = 20.0 + 0.05 * np.arange(size)
            RippleTemplate(name, 15.0, freqs, dummy, 500.0)(chi, chi, 0.7)
            print(f"  compiled {name:<24s} {size:>7d} bins  {time.time() - t0:6.1f} s", flush=True)


def generate_ripple_waveform(
    args: argparse.Namespace,
    params: dict,
    freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ripple frequency-domain waveform on the NR frequency grid."""
    f_ref = resolve_f_ref(args, params, float(freqs[0]))
    template = RippleTemplate(args.waveform, f_ref, freqs, params, args.distance)
    return template(params["chi1"], params["chi2"], np.radians(args.inclination))


# ---------------------------------------------------------------------------
# LAL waveform
# ---------------------------------------------------------------------------

def generate_lal_waveform(
    args: argparse.Namespace,
    params: dict,
    freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Generate a LALSuite frequency-domain waveform on the NR frequency grid.

    Returns (hp, hc) sliced onto exactly *freqs* (see the exact-index-slice
    comment below), or None if LALSuite is absent, waveform generation
    raises, or LAL's returned array doesn't reach far enough to cover the
    requested band. Uses the same approximant name as --waveform.
    IMRPhenomXP/XPHM both get PrecVersion=222 (MSA, raises on failure) to
    match ripple's convention.
    """
    try:
        import lal
        import lalsimulation as lalsim
    except ImportError:
        print("  LALSuite not available — skipping LAL comparison")
        return None

    m1_kg  = params["m1"] * MSUN
    m2_kg  = params["m2"] * MSUN
    chi1   = params["chi1"]
    chi2   = params["chi2"]
    dist_m = args.distance * MPC
    iota   = np.radians(args.inclination)
    df     = float(freqs[1] - freqs[0])
    f_low  = float(freqs[0])
    f_high = float(freqs[-1])
    f_ref  = resolve_f_ref(args, params, f_low)
    phase_c = float(getattr(args, "phase_c", 0.0))

    # Band edges handed to LAL.  IMRPhenomHM (LALSimIMRPhenomHM.c) fills the
    # half-open index range [ceil(f_min/deltaF), ceil(f_max/deltaF)), so with
    # f_min and f_max sitting exactly on the grid it (a) drops the first bin
    # whenever f_min/deltaF rounds up past its integer -- float noise, ~40-50%
    # of rfftfreq-derived grids -- leaving a zero at f_low, which is where the
    # PSD weight is largest, and (b) never fills the last bin.  Moving the
    # edges half a bin outwards makes both ceil()s land on the intended index
    # regardless of rounding; the exact-index slice below still selects the
    # bins of `freqs`.  The other models truncate (size_t)(f_min/deltaF) and
    # fill up to f_max, so they are left alone.
    f_low_lal, f_high_lal = f_low, f_high
    if args.waveform == "IMRPhenomHM":
        f_low_lal -= 0.5 * df
        f_high_lal += 0.5 * df

    is_prec = check_is_precessing(args.waveform)
    s1x = float(chi1[0]) if is_prec else 0.0
    s1y = float(chi1[1]) if is_prec else 0.0
    s1z = float(chi1[2])
    s2x = float(chi2[0]) if is_prec else 0.0
    s2y = float(chi2[1]) if is_prec else 0.0
    s2z = float(chi2[2])

    try:
        if args.waveform == "IMRPhenomXPHM":
            lalparams = lal.CreateDict()
            ModeArray = lalsim.SimInspiralCreateModeArray()
            for el, em in [(2, 1), (2, 2), (3, 2), (3, 3), (4, 4)]:
                lalsim.SimInspiralModeArrayActivateMode(ModeArray, el, em)
            lalsim.SimInspiralWaveformParamsInsertModeArray(lalparams, ModeArray)
            lalsim.SimInspiralWaveformParamsInsertPhenomXPHMTwistPhenomHM(lalparams, 0)
            lalsim.SimInspiralWaveformParamsInsertPhenomXPHMMBandVersion(lalparams, 0)
            lalsim.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(lalparams, 0.0)
            lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(lalparams, 222)
            hp_lal, hc_lal = lalsim.SimIMRPhenomXPHM(
                m1_kg, m2_kg,
                s1x, s1y, s1z,
                s2x, s2y, s2z,
                dist_m, iota, phase_c,
                f_low, f_high, df, f_ref,
                lalparams,
            )
        else:
            approx    = lalsim.SimInspiralGetApproximantFromString(args.waveform)
            lalparams = lal.CreateDict()
            if args.waveform in ("IMRPhenomXP", "IMRPhenomXP_NRTidalv3"):
                lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(lalparams, 222)
            if check_is_tidal(args.waveform):
                lalsim.SimInspiralWaveformParamsInsertTidalLambda1(
                    lalparams, float(params.get("lambda1", 0.0)))
                lalsim.SimInspiralWaveformParamsInsertTidalLambda2(
                    lalparams, float(params.get("lambda2", 0.0)))
            hp_lal, hc_lal = lalsim.SimInspiralChooseFDWaveform(
                m1_kg, m2_kg,
                s1x, s1y, s1z,
                s2x, s2y, s2z,
                dist_m, iota, phase_c,
                0.0, 0.0, 0.0,
                df, f_low_lal, f_high_lal, f_ref,
                lalparams,
                approx,
            )
    except Exception as exc:
        print(f"  LAL waveform generation failed: {exc}")
        return None

    # LAL's array sits at exact integer multiples of `df` starting at 0 Hz,
    # and df/f_low/f_high above were themselves derived from `freqs` -- so
    # the correspondence to `freqs` is an *exact* index slice, not a
    # resampling problem. This used to re-derive a frequency mask
    # (`freqs_lal >= f_low) & (freqs_lal <= f_high)`) and feed the result
    # through np.interp, which silently broke whenever LAL's returned array
    # came up even one bin short of `f_high` -- from float noise between two
    # arithmetic paths to the same nominal frequency (`freqs[-1]` vs
    # `arange(n) * df`), or from LAL's own internal chirp-length rounding.
    # np.interp *extrapolates* past the end of its input (clamping to the
    # last in-range value) instead of raising, so that silently froze the
    # highest-frequency bin at a stale value -- right where inspiral phase
    # evolves fastest -- which alone is enough to collapse the reported
    # match by tens of percent even though the underlying ripple and LAL
    # waveforms agree to ~1e-14.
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
# ET-D PSD
# ---------------------------------------------------------------------------

def load_etd_psd(freqs: np.ndarray) -> np.ndarray:
    """Interpolate the ET-D PSD to the given frequency grid."""
    psd_f, psd_v = np.loadtxt(str(_PSD_FILE), unpack=True)
    return np.interp(freqs, psd_f, psd_v)


# ---------------------------------------------------------------------------
# Mismatch and residuals
# ---------------------------------------------------------------------------

def compute_mismatches(
    hp_nr:  np.ndarray, hc_nr:  np.ndarray,
    hp_rip: np.ndarray, hc_rip: np.ndarray,
    psd:    np.ndarray, freqs:  np.ndarray,
) -> dict:
    """Noise-weighted mismatch for h+, h×, and optimal combination.

    Uses pycbc.filter.match, which maximises over time shift and overall
    phase.  The band-limited arrays (starting at f_low) are zero-padded
    down to DC so PyCBC's uniform DC-anchored frequency grid is satisfied;
    the band limits are enforced via the match cutoff arguments.
    """
    df     = float(freqs[1] - freqs[0])
    f0_idx = int(round(freqs[0] / df))
    n_half = int(round(freqs[-1] / df)) + 1   # bins from DC to f_high inclusive

    def _embed(h: np.ndarray) -> FrequencySeries:
        full = np.zeros(n_half, dtype=complex)
        full[f0_idx : f0_idx + len(freqs)] = h
        return FrequencySeries(full, delta_f=df)

    psd_full = np.ones(n_half)               # out-of-band values are unused
    psd_full[f0_idx : f0_idx + len(freqs)] = psd
    psd_series = FrequencySeries(psd_full, delta_f=df)

    def _mismatch(h_nr: np.ndarray, h_rip: np.ndarray) -> float:
        m, _ = pycbc_match(
            _embed(h_nr), _embed(h_rip),
            psd=psd_series,
            low_frequency_cutoff=float(freqs[0]),
            high_frequency_cutoff=float(freqs[-1]),
            subsample_interpolation=True,
        )
        return float(1.0 - m)

    return {
        "hp":  _mismatch(hp_nr, hp_rip),
        "hc":  _mismatch(hc_nr, hc_rip),
        "opt": _mismatch(hp_nr + 1j * hc_nr, hp_rip + 1j * hc_rip),
    }


# ---------------------------------------------------------------------------
# Polarization-maximised match with numerical orientation optimisation
#
# Procedure of Pratten et al., arXiv:2004.06503, Sec. V C: the match is
# maximised over time and phase of coalescence; the template polarization
# angle is maximised analytically (Harry et al., PRD 94, 024012); and the
# template reference phase and a rigid rotation of the in-plane spins at the
# reference frequency are optimised numerically (SciPy dual annealing) with
# unambiguous bounds [0, 2 pi).
# ---------------------------------------------------------------------------

def polmax_match(
    s: np.ndarray, hp: np.ndarray, hc: np.ndarray, psd: np.ndarray, freqs: np.ndarray,
) -> float:
    """Match between a detector signal ``s`` and a template's two polarizations.

    The template is ``h(kappa) = h+ cos(kappa) + hx sin(kappa)``.  The match
    is maximised over the amplitude, the phase of coalescence and ``kappa``
    analytically (Harry et al. 2016, Eqs. 16-27) and over the time shift by
    an inverse FFT, refined by parabolic interpolation of the peak.

    ``s``, ``hp``, ``hc`` are complex frequency-domain arrays on ``freqs``
    (uniform spacing, band-limited); ``psd`` is the noise PSD on ``freqs``.
    """
    df = float(freqs[1] - freqs[0])
    k0 = int(round(freqs[0] / df))
    n_half = int(round(freqs[-1] / df)) + 1
    N = 2 * (n_half - 1)
    w = 4.0 * df / psd

    ss = float(np.sum(w * np.abs(s) ** 2))
    hpp = float(np.sum(w * np.abs(hp) ** 2))
    hcc = float(np.sum(w * np.abs(hc) ** 2))
    # <h+hat | hxhat> = I + iJ; only its real part I enters
    I = float((np.sum(w * np.conj(hp) * hc) / np.sqrt(hpp * hcc)).real)

    def snr_series(h: np.ndarray, norm: float) -> np.ndarray:
        a = np.zeros(N, dtype=complex)
        a[k0:k0 + len(freqs)] = w * np.conj(s) * h
        return N * np.fft.ifft(a) / np.sqrt(norm)      # complex SNR <s|hhat>(t)

    rho_p, rho_c = snr_series(hp, hpp), snr_series(hc, hcc)
    A, B = np.abs(rho_p) ** 2, np.abs(rho_c) ** 2
    gamma = (rho_p * np.conj(rho_c)).real
    disc = (A - B) ** 2 + 4.0 * (I * A - gamma) * (I * B - gamma)
    rho2 = 0.5 * (A - 2.0 * gamma * I + B + np.sqrt(np.maximum(disc, 0.0))) / (1.0 - I * I)

    j = int(np.argmax(rho2))
    best = rho2[j]
    y0, y1, y2 = rho2[(j - 1) % N], rho2[j], rho2[(j + 1) % N]
    curv = y0 - 2.0 * y1 + y2
    if curv < 0.0:
        best = y1 - 0.125 * (y2 - y0) ** 2 / curv
    return float(np.sqrt(min(best / ss, 1.0)))


def rotate_inplane_spin(chi: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the in-plane (x, y) components of a spin about z by ``angle``."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * chi[0] - s * chi[1], s * chi[0] + c * chi[1], chi[2]])


def optimise_template_orientation(
    signal: np.ndarray,
    template: "RippleTemplate",
    chi1: np.ndarray,
    chi2: np.ndarray,
    iota: float,
    psd: np.ndarray,
    freqs: np.ndarray,
    *,
    precessing: bool,
    multimodal: bool,
    seed: int = 0,
    maxiter: int = 100,
) -> dict:
    """Minimise the polarization-maximised mismatch over template orientation.

    Free parameters, each bounded to [0, 2 pi): the template reference phase
    (only for models with more than the (2,2) mode, where it is not a mere
    overall phase) and, for precessing models, a rigid rotation of both
    in-plane spins about z at the reference frequency.  A model with neither
    freedom is evaluated once.

    Returns ``mismatch``, ``phi_ref``, ``spin_rot`` and ``n_evals``.
    """
    n_evals = 0

    def evaluate(phi_ref: float, spin_rot: float) -> float:
        nonlocal n_evals
        n_evals += 1
        hp, hc = template(rotate_inplane_spin(chi1, spin_rot),
                          rotate_inplane_spin(chi2, spin_rot), iota, phi_ref)
        return 1.0 - polmax_match(signal, hp, hc, psd, freqs)

    if not (precessing or multimodal):
        return dict(mismatch=evaluate(0.0, 0.0), phi_ref=0.0, spin_rot=0.0, n_evals=n_evals)

    def objective(x: np.ndarray) -> float:
        return evaluate(x[0], x[1] if precessing else 0.0)

    bounds = [(0.0, 2.0 * np.pi)] * (2 if precessing else 1)
    res = dual_annealing(objective, bounds, maxiter=maxiter, seed=seed)
    return dict(mismatch=float(res.fun), phi_ref=float(res.x[0]),
                spin_rot=float(res.x[1]) if precessing else 0.0, n_evals=n_evals)


def compute_residuals(
    hp_nr:  np.ndarray, hc_nr:  np.ndarray,
    hp_rip: np.ndarray, hc_rip: np.ndarray,
    freqs:  np.ndarray,
) -> dict:
    """Amplitude and phase residuals between NR and ripple waveforms."""
    def _res(h_nr: np.ndarray, h_rip: np.ndarray) -> dict:
        amp_nr  = np.abs(h_nr)
        amp_rip = np.abs(h_rip)
        return {
            "amp_nr":   amp_nr,
            "amp_rip":  amp_rip,
            "damp":     amp_nr - amp_rip,
            "damp_rel": np.where(amp_nr > 0, (amp_nr - amp_rip) / amp_nr, 0.0),
            "residual_rel": (h_nr - h_rip) / h_nr,
            "dphi":     np.unwrap(np.angle(h_nr)) - np.unwrap(np.angle(h_rip)),
        }

    return {"hp": _res(hp_nr, hp_rip), "hc": _res(hc_nr, hc_rip), "freqs": freqs}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_comparison_plot(
    params:          dict,
    residuals:       dict,
    psd:             np.ndarray,
    mismatches:      dict,
    args:            argparse.Namespace,
    residuals_lal:   dict | None = None,
    mismatches_lal:  dict | None = None,
) -> plt.Figure:
    """4-panel comparison figure.

    When *residuals_lal* / *mismatches_lal* are provided (LAL available),
    LAL curves appear in amplitude panels (dotted orange) and the summary
    text shows both ripple and LAL mismatches side-by-side.
    """
    freqs = residuals["freqs"]
    r_hp  = residuals["hp"]
    r_hc  = residuals["hc"]
    asd   = np.sqrt(psd)

    have_lal = (residuals_lal is not None) and (mismatches_lal is not None)

    nr_label = f"NR ({params['source']})"

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"{params['nr_id']}  vs  {args.waveform}"
        f"   (M={params['M_tot']:.2f} M☉,  d={args.distance:.0f} Mpc,"
        f"  ι={args.inclination:.1f}°)",
        fontsize=11,
    )

    # --- (0,0): h+ amplitude ---
    ax = axes[0, 0]
    ax.loglog(freqs, r_hp["amp_nr"],  color="black",       lw=1.5,        label=nr_label)
    ax.loglog(freqs, r_hp["amp_rip"], color="tab:blue",    lw=1.5, ls="--", label=f"{args.waveform} (ripple)")
    if have_lal:
        rl_hp = residuals_lal["hp"]
        ax.loglog(freqs, rl_hp["amp_rip"], color="tab:orange", lw=1.5, ls=":", label=f"{args.waveform} (LAL)")
    ax.loglog(freqs, asd,             color="gray",         lw=1.0, alpha=0.6, label="ET-D ASD")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$|h_+|$  [Hz$^{-1}$]")
    mm_title = f"h+ amplitude   (ripple mismatch = {mismatches['hp']:.3e}"
    if have_lal:
        mm_title += f",  LAL = {mismatches_lal['hp']:.3e}"
    ax.set_title(mm_title + ",  t,φ-max)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    # --- (0,1): h+ relative residual ---
    ax = axes[0, 1]
    ax.semilogx(freqs, r_hp["residual_rel"], color="tab:blue",   lw=1.0, label=f"{args.waveform} (ripple)")
    if have_lal:
        rl_hp = residuals_lal["hp"]
        ax.semilogx(freqs, rl_hp["residual_rel"], color="tab:orange", lw=1.0, ls=":", label=f"{args.waveform} (LAL)")
        ax.legend(fontsize=8)
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$(h_{\mathrm{NR}} - h_{\mathrm{model}}) / h_{\mathrm{NR}}$")
    ax.set_title("h+ relative residual  (NR − model) / NR")
    ax.grid(True, which="both", alpha=0.3)

    # --- (1,0): h× amplitude ---
    ax = axes[1, 0]
    ax.loglog(freqs, r_hc["amp_nr"],  color="black",       lw=1.5,        label=nr_label)
    ax.loglog(freqs, r_hc["amp_rip"], color="tab:green",   lw=1.5, ls="--", label=f"{args.waveform} (ripple)")
    if have_lal:
        rl_hc = residuals_lal["hc"]
        ax.loglog(freqs, rl_hc["amp_rip"], color="tab:orange", lw=1.5, ls=":", label=f"{args.waveform} (LAL)")
    ax.loglog(freqs, asd,             color="gray",         lw=1.0, alpha=0.6, label="ET-D ASD")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$|h_\times|$  [Hz$^{-1}$]")
    mm_title = f"h× amplitude   (ripple mismatch = {mismatches['hc']:.3e}"
    if have_lal:
        mm_title += f",  LAL = {mismatches_lal['hc']:.3e}"
    ax.set_title(mm_title + ",  t,φ-max)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    # --- (1,1): summary text ---
    ax = axes[1, 1]
    ax.axis("off")
    chi1 = params["chi1"]
    chi2 = params["chi2"]
    chi1_perp = np.sqrt(chi1[0]**2 + chi1[1]**2)
    chi2_perp = np.sqrt(chi2[0]**2 + chi2[1]**2)
    modes_tag = "l=2,3,4" if args.all_modes else "(2,2)+(2,-2)"

    if have_lal:
        mm_lines = (
            f"              {'ripple':>12s}   {'LAL':>12s}\n"
            f"Mismatch h+   {mismatches['hp']:12.4e}   {mismatches_lal['hp']:12.4e}  (t,φ-max)\n"
            f"Mismatch h×   {mismatches['hc']:12.4e}   {mismatches_lal['hc']:12.4e}  (t,φ-max)\n"
            # f"Mismatch opt  {mismatches['opt']:12.4e}   {mismatches_lal['opt']:12.4e}  (t,φ-max)\n"
        )
    else:
        mm_lines = (
            f"Mismatch h+  {mismatches['hp']:.4e}  (t,φ-max)\n"
            f"Mismatch h×  {mismatches['hc']:.4e}  (t,φ-max)\n"
            # f"Mismatch opt {mismatches['opt']:.4e}  (t,φ-max)\n"
        )

    tidal_lines = ""
    if params.get("lambda1", 0.0) > 0 or params.get("lambda2", 0.0) > 0:
        tidal_lines = (
            f"Λ₁           {params['lambda1']:.1f}\n"
            f"Λ₂           {params['lambda2']:.1f}\n"
        )

    summary = (
        f"NR ID        {params['nr_id']}  ({params['source']})\n"
        f"Waveform     {args.waveform}\n"
        f"NR modes     {modes_tag}\n"
        f"\n"
        f"q  (m1/m2)   {params['q']:.4f}\n"
        f"Mc           {params['Mc']:.4f} M☉\n"
        f"η            {params['eta']:.4f}\n"
        f"χ₁z          {chi1[2]:+.4f}\n"
        f"χ₂z          {chi2[2]:+.4f}\n"
        f"χ₁⊥          {chi1_perp:.4f}\n"
        f"χ₂⊥          {chi2_perp:.4f}\n"
        + tidal_lines +
        f"\n"
        f"M_tot        {params['M_tot']:.2f} M☉\n"
        f"Distance     {args.distance:.1f} Mpc\n"
        f"Inclination  {args.inclination:.1f}°\n"
        f"Band         [{args.f_low:.0f}, {args.f_high:.0f}] Hz\n"
        f"\n"
        + mm_lines
    )
    ax.text(
        0.05, 0.95, summary,
        transform=ax.transAxes, fontsize=9,
        verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
    )

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.list_catalog:
        load_and_filter_catalog(args)
        return

    if not args.nr_ids:
        print("Error: provide --nr-ids <ID ...> or use --list-catalog")
        sys.exit(1)

    for nr_id in args.nr_ids:
        print(f"\n{'='*60}\n  {nr_id}\n{'='*60}")

        try:
            params = load_nr_simulation(nr_id, args)
        except Exception as exc:
            print(f"  Failed to load {nr_id}: {exc}")
            continue

        f_start = params.get("f_start_hz")
        if f_start is not None and args.f_low < f_start:
            print(f"  WARNING: --f-low ({args.f_low:.0f} Hz) is below the NR starting "
                  f"GW frequency ({f_start:.0f} Hz); the band below {f_start:.0f} Hz "
                  f"contains no NR signal and will contaminate the mismatch.")

        print("  Converting NR modes to frequency domain...")
        freqs, hp_nr, hc_nr = nr_to_frequency_domain(params, args)
        df = freqs[1] - freqs[0] if len(freqs) > 1 else float("nan")
        print(f"  NR grid: {len(freqs)} bins, df = {df:.4f} Hz")

        psd = load_etd_psd(freqs)

        print(f"  Generating {args.waveform} waveform (ripple)...")
        hp_rip, hc_rip = generate_ripple_waveform(args, params, freqs)

        mm  = compute_mismatches(hp_nr, hc_nr, hp_rip, hc_rip, psd, freqs)
        res = compute_residuals(hp_nr, hc_nr, hp_rip, hc_rip, freqs)

        print(f"  Generating {args.waveform} waveform (LAL)...")
        lal_result = generate_lal_waveform(args, params, freqs)
        if lal_result is not None:
            hp_lal, hc_lal = lal_result
            mm_lal  = compute_mismatches(hp_nr, hc_nr, hp_lal, hc_lal, psd, freqs)
            res_lal = compute_residuals(hp_nr, hc_nr, hp_lal, hc_lal, freqs)
        else:
            mm_lal  = None
            res_lal = None

        print(f"\n  Results for {nr_id}:")
        print(f"    q = {params['q']:.4f}   χ₁z = {params['chi1'][2]:+.4f}   χ₂z = {params['chi2'][2]:+.4f}")
        if mm_lal is not None:
            print(f"    {'':20s}  {'ripple':>12s}  {'LAL':>12s}")
            print(f"    Mismatch h+  :  {mm['hp']:12.4e}  {mm_lal['hp']:12.4e}")
            print(f"    Mismatch h×  :  {mm['hc']:12.4e}  {mm_lal['hc']:12.4e}")
            # print(f"    Mismatch opt :  {mm['opt']:12.4e}  {mm_lal['opt']:12.4e}")
        else:
            print(f"    Mismatch h+  :  {mm['hp']:.4e}")
            print(f"    Mismatch h×  :  {mm['hc']:.4e}")
            # print(f"    Mismatch opt :  {mm['opt']:.4e}")

        if not args.no_plot:
            fig = make_comparison_plot(
                params, res, psd, mm, args,
                residuals_lal=res_lal, mismatches_lal=mm_lal,
            )

            if args.output:
                out = f"{args.waveform}_{params['nr_id'].replace(':', '_')}_comparison.png"
                fig.savefig(out, dpi=150, bbox_inches="tight")
                print(f"  Figure saved → {out}")
            else:
                plt.show()

            plt.close(fig)


if __name__ == "__main__":
    main()
