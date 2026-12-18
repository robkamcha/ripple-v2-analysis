#!/usr/bin/env python3
"""
Batch NR-vs-model comparison over a whole NR catalogue.

Thin driver around ``ripple_nr_comparison.py`` (imported as a module for the
heavy lifting: NR loading, FD conversion, ripple/LAL generation, mismatch).
It sweeps every simulation in a catalogue and, for each one, compares
waveform models against the NR strain, writing one results row per
(simulation, model, NR mode content).  No figures are produced.

Two catalogues
--------------
  (default)  SXS BBH  — full non-deprecated, non-eccentric BBH catalogue
                        (``sxs.load("simulations")``), scale-free, physical
                        scale set by ``--total-mass``.
  --bns      CoRe BNS — every BNS entry in the CoRe database index
                        (BAM / THC repos), each at its own fixed physical mass,
                        compared against a tidal model.

Models compared per simulation
-------------------------------
  Default: every registered ripple FD CBC waveform whose tidal-ness AND
  precession-ness both match the simulation -- all non-tidal models for
  BBH, all tidal models for BNS, and *within* that, only the precessing
  models (IMRPhenomXP, IMRPhenomXPHM, IMRPhenomPv2, IMRPhenomXP_NRTidalv3)
  for a precessing simulation or only the aligned-spin ones otherwise
  (``ripple_nr_comparison.all_cbc_waveforms``; "precessing" is the sxs
  catalogue's own ``SimulationsDataFrame.precessing`` subset, i.e. the sum
  of the in-plane spin magnitudes at the reference time is at least 1e-3;
  the same criterion is applied to CoRe's spin vectors). A model added to
  ripple's registry is picked up automatically, no edit needed here.

  --waveform NAME       Force a single model for every simulation.
  --precession-pair     Restore the old curated pair instead of all
                        matching models:
                           BBH, (nearly) aligned spin  ->  IMRPhenomXAS, IMRPhenomXHM
                           BBH, precessing             ->  IMRPhenomXP,  IMRPhenomXPHM
                           BNS, (nearly) aligned spin  ->  IMRPhenomXAS_NRTidalv3
                           BNS, precessing             ->  IMRPhenomXP_NRTidalv3

Each model is compared against a (2, +-2)-only NR target (nr_modes = "22"),
and, for higher-mode models only, ALSO against an NR target built from
exactly the (l, m) multipoles that model family itself synthesizes
(nr_modes = "hm") -- not every SXS-available l = 2, 3, 4 mode, since a model
can't be faulted for missing power in a multipole it was never meant to
contain:
  IMRPhenomXHM, IMRPhenomXPHM  ->  21, 22, 32, 33, 44
  IMRPhenomHM                  ->  21, 22, 32, 33, 43, 44
A quadrupole-only model (IMRPhenomXAS, IMRPhenomD, IMRPhenomXP, ...) gets
only the "22" row, since an "hm" row for it would just duplicate "22".

Inclination
-----------
  Fixed at --inclination (default 60 deg), or drawn per simulation from an
  isotropic distribution (uniform in cos iota) with --random-inclination.
  All models / mode contents for one simulation share the same inclination.

Per simulation the low-frequency cutoff of the match integral is the minimum
of --f-low and the NR (2,2) starting GW frequency (Pratten et al.,
arXiv:2004.06503, Sec. V C 1).  If the NR starts above --f-low the cutoff is
instead raised to just above the NR start so the band contains NR signal
(--no-flow-autobump keeps --f-low).

NR frame and mismatch definition
--------------------------------
SXS strain and spins are rotated (sxs ``WaveformModes.rotate``) into the LAL
source frame at the NR reference time (z = orbital angular momentum, x = the
separation vector), and the template's f_ref defaults to the NR reference GW
frequency, where those spins are defined.  The NR signal is the plus
polarization seen from the direction (iota, pi/2) in that frame.

The headline number, ``mismatch_pol``, follows Pratten et al.
(arXiv:2004.06503, Sec. V C): the match is maximised over time and phase of
coalescence; the template polarization angle is maximised analytically
(Harry et al., PRD 94, 024012); and the template reference phase and a rigid
rotation of the in-plane spins at f_ref are optimised numerically with SciPy
dual annealing, both bounded to [0, 2 pi).  Aligned-spin quadrupole models
have neither freedom and are evaluated once; higher-mode aligned models
optimise the reference phase only.  ``--no-optimize`` skips all of this.

Output columns
--------------
  injection parameters (masses, spin vectors in the source frame, chi_eff,
  tidal Lambdas, iota, distance, f_ref, band); the plain t/phi-maximised
  mismatches (h+, hx, complex "opt" combination) at the nominal orientation
  (phi_ref = 0, no spin rotation) for ripple and, unless --no-lal, LALSuite;
  amplitude / phase residual summaries (mean, min, max over the band);
  mismatch_pol_nominal / mismatch_pol / phi_ref_opt / spin_rot_opt /
  n_opt_evals (the procedure above; LAL is evaluated at the ripple optimum
  as mismatch_lal_pol).

  ripple_lal_selfcheck_opt / ripple_lal_flag: ripple vs LAL compared
  DIRECTLY (not vs NR) for the same parameters. ripple and LAL are two
  implementations of the same approximant, so this should be tiny; a row
  with ripple_lal_flag == "FLAGGED" (mismatch above --selfcheck-threshold)
  means mismatch_lal_* for that row is unreliable -- a generation/comparison
  bug, not a real model deficiency.

Usage
-----
  python nr_catalog_comparison.py --total-mass 60
  python nr_catalog_comparison.py --random-inclination --seed 0
  python nr_catalog_comparison.py --bns --f-low 30 --f-high 2048
  python nr_catalog_comparison.py --sample 50 --seed 0 --dry-run

Runs are resumable: IDs already present in the results CSV are skipped unless
--overwrite is given.

Compilation is shared
---------------------
Compiling the higher-mode / precessing ripple models takes minutes (about
half tracing, half XLA).  The programs are therefore compiled once and shared
by every simulation, worker process and later run: f_ref is a traced input,
the frequency grid is padded to a bucket size, and the compiled / traced
programs live in a cache directory (default ~/.cache/ripple_nr_jax, override
with the RIPPLE_NR_JAX_CACHE environment variable).  Sharing the *traced*
programs (not just the XLA-compiled ones) needs the ``flatbuffers`` package;
without it every process traces once per (model, bucket).  Run
``--precompile MAX_BINS`` once before a --n-cores sweep to fill the cache.
"""

import argparse
import contextlib
import copy
import csv
import json
import math
import multiprocessing
import random
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import ripple_nr_comparison as rnc  # noqa: E402  (heavy import; sets up jax x64)
import sxs  # noqa: E402

_CORE_INDEX_URL = (
    "https://core-gitlfs.tpi.uni-jena.de/core_database/core_database_index"
    "/-/raw/master/json/DB_NR.json"
)

# ---------------------------------------------------------------------------
# Throttled NR data loading
#
# SXS (and CoRe) data is fetched over the network -- SXS in particular
# resolves release assets through the GitHub API, which is aggressively
# rate-limited. Spinning up --n-cores worker processes that each start by
# downloading their first simulation means dozens of requests land on GitHub
# within the same second, which reliably trips its rate limiter (a 403 "rate
# limit exceeded" on essentially the first batch). _DOWNLOAD_SEM caps how
# many workers may be inside the load call at once, independent of
# --n-cores, and _load_nr_simulation_throttled retries with backoff if a
# request is rate-limited anyway rather than failing the simulation.
# ---------------------------------------------------------------------------

_DOWNLOAD_SEM = None  # set in each worker process by _init_worker


def _init_worker(download_sem) -> None:
    global _DOWNLOAD_SEM
    _DOWNLOAD_SEM = download_sem


def _looks_like_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("rate limit" in msg
            or "429" in msg
            or ("403" in msg and "client error" in msg))


def _load_nr_simulation_throttled(nr_id: str, sub: argparse.Namespace,
                                   max_retries: int = 8) -> dict:
    """rnc.load_nr_simulation, serialized against other workers via
    _DOWNLOAD_SEM and retried with backoff on a rate-limited request."""
    guard = _DOWNLOAD_SEM if _DOWNLOAD_SEM is not None else contextlib.nullcontext()
    delay = 15.0
    for attempt in range(max_retries + 1):
        try:
            with guard:
                return rnc.load_nr_simulation(nr_id, sub)
        except Exception as exc:  # noqa: BLE001
            if attempt >= max_retries or not _looks_like_rate_limit(exc):
                raise
            sleep_for = delay * (1.0 + random.random())
            print(f"    {nr_id}: rate-limited loading NR data "
                  f"(attempt {attempt + 1}/{max_retries + 1}); "
                  f"retrying in {sleep_for:.0f}s")
            time.sleep(sleep_for)
            delay = min(delay * 2.0, 300.0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--bns", action="store_true",
                   help="Run the CoRe BNS catalogue instead of SXS BBH")
    p.add_argument("--bhns", action="store_true",
                   help="Run the SXS BHNS catalogue against IMRPhenomNSBH instead "
                        "of SXS BBH. Masses are the physical ones from the "
                        "metadata (--total-mass is ignored) and Lambda_2 comes "
                        "from bhns_lambda.json (see bhns_lambda.py)")

    # ---- catalogue filters -----------------------------------------------
    p.add_argument("--q-min", type=float, default=None,
                   help="Minimum mass ratio m1/m2 (>=1)")
    p.add_argument("--q-max", type=float, default=None,
                   help="Maximum mass ratio m1/m2")
    p.add_argument("--chi-max", type=float, default=None,
                   help="Keep only systems with both |chi| <= this value")
    p.add_argument("--aligned-only", action="store_true",
                   help="Keep only (nearly) aligned-spin systems")
    p.add_argument("--precessing-only", action="store_true",
                   help="Keep only precessing systems")
    p.add_argument("--eos", type=str, default=None,
                   help="BNS only: keep only this equation of state (e.g. SLy)")
    p.add_argument("--ids", nargs="+", metavar="ID", default=None,
                   help="Explicit list of NR IDs (bypasses catalogue enumeration)")
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most this many simulations")
    p.add_argument("--start-index", type=int, default=0,
                   help="Skip the first N simulations of the (filtered) list")
    p.add_argument("--sample", type=int, default=None,
                   help="Randomly sample this many simulations from the filtered list")
    p.add_argument("--seed", type=int, default=0,
                   help="RNG seed for --sample and --random-inclination (default 0)")

    # ---- model selection -----------------------------------------------
    p.add_argument("--waveform", type=str, default=None,
                   choices=rnc.SUPPORTED_WAVEFORMS,
                   help="Force this single waveform for every simulation "
                        "(default: every registered ripple model matching "
                        "the simulation's tidal-ness AND precession-ness; "
                        "see --precession-pair)")
    p.add_argument("--precession-pair", action="store_true",
                   help="Restore the old behaviour: compare against just the "
                        "curated aligned-or-precessing model pair instead of "
                        "every registered ripple model matching the "
                        "simulation's category")

    # ---- physical / band setup ---------------------------------------
    p.add_argument("--total-mass", type=float, default=60.0,
                   help="BBH total mass in solar masses (ignored for BNS; default 60)")
    p.add_argument("--distance", type=float, default=500.0,
                   help="Luminosity distance in Mpc (default 500; irrelevant to mismatch)")
    p.add_argument("--inclination", type=float, default=None,
                   help="Fixed inclination in degrees (default 60)")
    p.add_argument("--random-inclination", action="store_true",
                   help="Draw inclination per simulation from an isotropic "
                        "distribution (uniform in cos iota); overrides --inclination")
    p.add_argument("--f-low", type=float, default=None,
                   help="Low-frequency cutoff in Hz (default: 20 BBH, 30 BNS)")
    p.add_argument("--f-high", type=float, default=None,
                   help="High-frequency cutoff in Hz (default: 1024 BBH, 2048 BNS)")
    p.add_argument("--f-ref", type=float, default=None,
                   help="Reference frequency in Hz at which the template's spins "
                        "and phase are defined (default: the frequency the SXS "
                        "spins / source frame are defined at, i.e. the NR "
                        "reference GW frequency; the effective f-low for CoRe)")
    p.add_argument("--precompile", type=int, default=None, metavar="MAX_BINS",
                   help="Compile the selected models (--waveform, else every "
                        "registered model of the catalogue's kind) for every "
                        "frequency-grid bucket up to MAX_BINS bins, storing the "
                        "programs in the shared cache, then exit. Run once "
                        "before a multi-process sweep so the workers load the "
                        "programs instead of all compiling them at once "
                        "(BBH grids are ~1e3-1.5e4 bins; BNS ~2.6e5)")
    p.add_argument("--no-optimize", action="store_true",
                   help="Skip the polarization-maximised match and its numerical "
                        "orientation optimisation (only the plain mismatches "
                        "at phi_ref = 0 are computed)")
    p.add_argument("--anneal-maxiter", type=int, default=100,
                   help="Iterations of the dual-annealing optimisation over "
                        "reference phase and in-plane spin rotation (default: "
                        "100; seeded with --seed)")
    p.add_argument("--pad", type=float, default=rnc.DEFAULT_PAD_M,
                   help="Pad the preprocessed NR strain by this many M on each "
                        f"side before the FFT (default: {rnc.DEFAULT_PAD_M:g}, "
                        "the value in the sxs preprocessing tutorial; 0 = none)")
    p.add_argument("--no-flow-autobump", action="store_true",
                   help="The lower cutoff is min(f-low, NR (2,2) start frequency). "
                        "If the NR starts above f-low the cutoff is by default "
                        "raised to just above the NR start so the band contains "
                        "signal; with this flag it stays at f-low")
    p.add_argument("--selfcheck-threshold", type=float, default=1e-3,
                   help="Flag rows where ripple and LAL disagree with EACH "
                        "OTHER (not vs NR) by more than this in mismatch_opt "
                        "terms. ripple and LAL are two implementations of the "
                        "same approximant, so for identical parameters they "
                        "should agree to near machine precision for aligned "
                        "models (~1e-14) or ~1e-6 for precessing (MSA) ones; "
                        "anything above this threshold indicates a "
                        "generation/comparison bug, not a real model "
                        "deficiency (default: 1e-3)")

    # ---- CoRe download cache ----------------------------------------
    p.add_argument("--core-run", type=str, default=None,
                   help="CoRe run label (e.g. R01); default: first available")
    p.add_argument("--core-cache", type=str,
                   default=str(Path.home() / ".cache" / "core_db"),
                   help="CoRe download cache dir (default ~/.cache/core_db)")

    # ---- outputs --------------------------------------------------------
    p.add_argument("--results", type=str, default=None,
                   help="Results CSV path (default: nr_catalog_comparison_{bbh,bns}.csv)")
    p.add_argument("--no-lal", action="store_true",
                   help="Skip the LALSuite cross-check (ripple only)")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute simulations already present in the results CSV")
    p.add_argument("--dry-run", action="store_true",
                   help="List the simulations and chosen models, then exit")
    p.add_argument("--n-cores", type=int, default=1,
                   help="Number of simulations to run concurrently, each in "
                        "its own worker process (default: 1, sequential). "
                        "Workers are spawned fresh (not forked) so each "
                        "re-imports jax/ripple/lal cleanly")
    p.add_argument("--max-concurrent-downloads", type=int, default=4,
                   help="Max NR data loads (SXS/CoRe, fetched via the "
                        "GitHub API) allowed in flight at once across all "
                        "--n-cores worker processes (default: 4). Kept well "
                        "below --n-cores so a big worker pool doesn't burst "
                        "every process's first download at once and trip "
                        "GitHub's rate limiter; loads that do get "
                        "rate-limited are retried with backoff rather than "
                        "failing the simulation")

    args = p.parse_args()
    if args.bns and args.bhns:
        p.error("--bns and --bhns are mutually exclusive")

    # BHNS: total masses of 3-10 M_sun put the merger at 1.5-4 kHz, so the band
    # runs to 4096 Hz (ripple's own default NSBH grid), not the BNS 2048 Hz.
    if args.f_low is None:
        args.f_low = 30.0 if args.bns else 20.0
    if args.f_high is None:
        args.f_high = 4096.0 if args.bhns else (2048.0 if args.bns else 1024.0)
    if args.results is None:
        kind = "bns" if args.bns else "bhns" if args.bhns else "bbh"
        args.results = f"nr_catalog_comparison_{kind}.csv"
    return args


# ---------------------------------------------------------------------------
# Catalogue enumeration
# ---------------------------------------------------------------------------

class SimEntry:
    """One catalogue row: an NR id plus the numbers needed for model choice.

    ``precessing`` is decided by the catalogue: for SXS it is membership in
    the ``SimulationsDataFrame.precessing`` subset (the sum of the in-plane
    spin magnitudes at the reference time is at least 1e-3); for CoRe the same
    criterion is applied to the index's spin vectors (see ``enumerate_core``).
    """

    __slots__ = ("nr_id", "q", "chi1", "chi2", "precessing", "is_tidal", "eos")

    def __init__(self, nr_id, q, chi1, chi2, is_tidal=False, eos=None, precessing=False):
        self.nr_id = nr_id
        self.q = q
        self.chi1 = np.asarray(chi1, dtype=float)
        self.chi2 = np.asarray(chi2, dtype=float)
        self.precessing = bool(precessing)
        self.is_tidal = is_tidal
        self.eos = eos


def enumerate_sxs(args) -> list[SimEntry]:
    print("Loading SXS catalogue (first run downloads the metadata) ...")
    simulations = sxs.load("simulations", tag="v3.0.0")
    df = simulations.dataframe.undeprecated.BBH.noneccentric
    # Must come before the filters below: a boolean mask returns a plain
    # DataFrame, which no longer has the .precessing property.
    precessing_ids = set(df.precessing.index)

    if args.q_min is not None:
        df = df[df["reference_mass_ratio"] >= args.q_min]
    if args.q_max is not None:
        df = df[df["reference_mass_ratio"] <= args.q_max]

    entries: list[SimEntry] = []
    for nr_id, row in df.iterrows():
        chi1 = [row["reference_dimensionless_spin1_x"],
                row["reference_dimensionless_spin1_y"],
                row["reference_dimensionless_spin1_z"]]
        chi2 = [row["reference_dimensionless_spin2_x"],
                row["reference_dimensionless_spin2_y"],
                row["reference_dimensionless_spin2_z"]]
        q = float(row["reference_mass_ratio"])
        if not np.isfinite(q):
            continue
        entries.append(SimEntry(nr_id, q, chi1, chi2,
                                precessing=nr_id in precessing_ids))
    return entries


def enumerate_bhns(args) -> list[SimEntry]:
    """Every undeprecated SXS BHNS simulation, with the EOS from the catalogue."""
    print("Loading SXS catalogue (first run downloads the metadata) ...")
    df = sxs.load("simulations", tag="v3.0.0").dataframe
    entries: list[SimEntry] = []
    for nr_id, row in df.iterrows():
        if not nr_id.startswith("SXS:BHNS:") or row["deprecated"]:
            continue
        q = float(row["reference_mass_ratio"])
        if args.q_min is not None and q < args.q_min:
            continue
        if args.q_max is not None and q > args.q_max:
            continue
        chi1 = [row["reference_dimensionless_spin1_x"],
                row["reference_dimensionless_spin1_y"],
                row["reference_dimensionless_spin1_z"]]
        # same criterion as sxs's .precessing (in-plane spins summing to >= 1e-3); the NS
        # spin is not in the reference columns for most runs and is aligned where it is set
        perp = math.hypot(float(chi1[0]), float(chi1[1]))
        entries.append(SimEntry(nr_id, q, chi1, [0.0, 0.0, 0.0], is_tidal=True,
                                eos=str(row["EOS"]), precessing=perp >= 1e-3))
    return entries


def _core_index(cache_dir: Path) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "DB_NR.json"
    if not dest.exists():
        print(f"  Downloading CoRe index {_CORE_INDEX_URL} ...")
        with urllib.request.urlopen(_CORE_INDEX_URL, timeout=600) as resp:
            dest.write_bytes(resp.read())
    return json.loads(dest.read_text())["data"]


def enumerate_core(args) -> list[SimEntry]:
    rows = _core_index(Path(args.core_cache).expanduser())
    entries: list[SimEntry] = []
    for r in rows:
        if r.get("binary_type") != "BNS":
            continue
        key = r["database_key"]
        if key.split(":")[0].upper() not in ("BAM", "THC", "HYB"):
            continue
        mA, mB = float(r["id_mass_starA"]), float(r["id_mass_starB"])
        q = max(mA, mB) / min(mA, mB)
        chiA = rnc._parse_vector(r.get("id_spin_starA", "0, 0, 0"))
        chiB = rnc._parse_vector(r.get("id_spin_starB", "0, 0, 0"))
        chi1, chi2 = (chiA, chiB) if mA >= mB else (chiB, chiA)
        if args.q_min is not None and q < args.q_min:
            continue
        if args.q_max is not None and q > args.q_max:
            continue
        if args.eos is not None and r.get("id_eos", "").lower() != args.eos.lower():
            continue
        # CoRe has no dataframe; apply the criterion sxs uses in
        # SimulationsDataFrame.precessing (sum of the in-plane spin
        # magnitudes at least 1e-3) to the index's spin vectors.
        precessing = math.hypot(*chi1[:2]) + math.hypot(*chi2[:2]) >= 1e-3
        entries.append(SimEntry(key, q, chi1, chi2, is_tidal=True,
                                eos=r.get("id_eos"), precessing=precessing))
    return entries


def filter_and_slice(entries: list[SimEntry], args) -> list[SimEntry]:
    out = []
    for e in entries:
        if args.aligned_only and e.precessing:
            continue
        if args.precessing_only and not e.precessing:
            continue
        if args.chi_max is not None and (
            np.linalg.norm(e.chi1) > args.chi_max
            or np.linalg.norm(e.chi2) > args.chi_max
        ):
            continue
        out.append(e)

    out.sort(key=lambda e: e.nr_id)
    if args.sample is not None:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(out), size=min(args.sample, len(out)), replace=False)
        out = [out[i] for i in sorted(idx)]
    out = out[args.start_index:]
    if args.limit is not None:
        out = out[: args.limit]
    return out


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def select_models(entry: SimEntry, args) -> list[str]:
    """Ripple approximants to compare against this simulation.

    Default: every registered ripple FD CBC waveform whose tidal-ness AND
    precession-ness both match the simulation (BBH -> non-tidal models, BNS
    -> tidal models; precessing models only for a precessing system,
    aligned-spin models only for an aligned one), so a new model added to
    ripple's registry is picked up here automatically with no edit needed.
    Scoping by precession-ness (rather than running every model against
    every simulation) matters for cost, not just physical relevance: the
    precessing models (IMRPhenomXP, IMRPhenomXPHM, IMRPhenomPv2) are the
    most expensive ones to generate, and running them against systems whose
    spins are already (nearly) aligned would multiply runtime for a
    comparison that isn't meaningful anyway.

    Pass --waveform to force a single model, or --precession-pair to
    restore the old curated aligned-or-precessing pair.
    """
    if args.waveform is not None:
        return [args.waveform]
    if args.bhns:
        return ["IMRPhenomNSBH"]
    precessing = entry.precessing
    if args.precession_pair:
        if entry.is_tidal:
            return ["IMRPhenomXP_NRTidalv3"] if precessing else ["IMRPhenomXAS_NRTidalv3"]
        if precessing:
            return ["IMRPhenomXP", "IMRPhenomXPHM"]
        return ["IMRPhenomXAS", "IMRPhenomXHM"]
    return rnc.all_cbc_waveforms(entry.is_tidal, is_precessing=precessing)


def default_inclination_deg(args) -> float:
    return 60.0 if args.inclination is None else args.inclination


# ---------------------------------------------------------------------------
# Per-simulation NR start frequency
# ---------------------------------------------------------------------------

def nr_f22_start_hz(params: dict) -> float:
    """Instantaneous (2,2) GW frequency just after the relaxation time [Hz]."""
    h = params["h"]
    h = h[h.index_closest_to(params["relax_t"]):]
    if h.n_times < 10:
        return 0.0
    phase = h[:, h.index(2, 2)].arg_unwrapped
    f_M = np.abs(np.asarray(phase.derivative())) / (2.0 * np.pi)   # per unit M
    f = f_M / (params["M_tot"] * sxs.m_sun_in_seconds)
    return float(np.median(f[: max(5, len(f) // 50)]))


# ---------------------------------------------------------------------------
# Residual summary
# ---------------------------------------------------------------------------

def residual_summary(h_nr: np.ndarray, h_mod: np.ndarray, freqs: np.ndarray) -> dict:
    """Amplitude and (detrended) phase residuals over the significant band.

    Amplitude residual: |h_NR| vs |h_model|, relative -> alignment-invariant.
    Phase residual: arg(h_NR) - arg(h_model) with the best-fit line removed
    (that line absorbs the residual time and phase offset the mismatch
    maximises over), reported in radians.
    """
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
    # injection parameters
    "q", "eta", "Mc", "M_tot",
    "s1x", "s1y", "s1z", "s2x", "s2y", "s2z",
    "chi1_perp", "chi2_perp", "chi_eff",
    "lambda1", "lambda2", "eos",
    "inclination", "distance", "phase_c", "f_ref",
    "f_low", "f_low_eff", "f_high", "n_bins",
    # BHNS: NR time after the (2,2) peak, in units of M.  Below ~200 M the run was
    # stopped before the ringdown decayed and the NR end is tapered early.
    "post_peak_M",
    # ripple vs NR at the nominal orientation (phi_ref = 0, no spin rotation)
    "mismatch_hp", "mismatch_hc", "mismatch_opt",
    "res_mean", "res_min", "res_max",
    "dphi_mean", "dphi_min", "dphi_max",
    # ripple vs NR h+, template polarization maximised analytically; _nominal
    # at phi_ref = 0 / no spin rotation, mismatch_pol after the numerical
    # optimisation over reference phase and in-plane spin rotation
    "mismatch_pol_nominal", "mismatch_pol",
    "phi_ref_opt", "spin_rot_opt", "n_opt_evals",
    # LAL vs NR
    "mismatch_lal_hp", "mismatch_lal_hc", "mismatch_lal_opt",
    "lal_res_mean", "lal_res_min", "lal_res_max",
    "mismatch_lal_pol",   # LAL at the ripple-optimal phi_ref / spin rotation
    # ripple vs LAL directly (NOT vs NR) -- a self-consistency check.
    # mismatch_lal_* above is only meaningful when this
    # is small; a large value here means the row's LAL comparison is broken,
    # not that the model fits NR poorly.
    "ripple_lal_selfcheck_opt", "ripple_lal_flag",
    "error",
]


def _sub_args(args, waveform, inclination, f_low, all_modes) -> argparse.Namespace:
    """The argparse.Namespace that ripple_nr_comparison's helpers expect.

    ``f_ref`` stays None unless the user gave one; ``rnc.resolve_f_ref`` then
    picks the NR reference frequency (SXS) or ``f_low`` (CoRe).
    """
    return argparse.Namespace(
        waveform=waveform,
        total_mass=args.total_mass,
        distance=args.distance,
        inclination=inclination,
        f_low=f_low,
        f_high=args.f_high,
        f_ref=args.f_ref,
        all_modes=all_modes,
        pad=args.pad,
        core_run=args.core_run,
        core_cache=args.core_cache,
        output=False,
    )


def run_sim(entry: SimEntry, inclination: float, args) -> list[dict]:
    """Return one results row per (model, NR mode content) for this simulation."""
    models = select_models(entry, args)
    catalog = "bns" if args.bns else "bhns" if args.bhns else "bbh"
    # a compile-time constant of the NSBH program, and workers are fresh processes
    rnc.set_nsbh_fmax(args.f_high if args.bhns else None)

    def _blank(model="", nr_modes="") -> dict:
        rec = {k: "" for k in _FIELDS}
        rec.update(nr_id=entry.nr_id, catalog=catalog, model=model,
                   nr_modes=nr_modes, status="error",
                   inclination=round(inclination, 3), distance=args.distance,
                   phase_c=0.0, f_ref=args.f_ref, f_low=args.f_low,
                   f_high=args.f_high, eos=entry.eos or "")
        return rec

    sub = _sub_args(args, models[0], inclination, args.f_low, False)
    try:
        params = _load_nr_simulation_throttled(entry.nr_id, sub)
    except Exception as exc:  # noqa: BLE001
        r = _blank(models[0])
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
        chi1_perp=round(float(math.hypot(chi1[0], chi1[1])), 5),
        chi2_perp=round(float(math.hypot(chi2[0], chi2[1])), 5),
        chi_eff=round(chi_eff, 5),
        lambda1=round(params.get("lambda1", 0.0), 3),
        lambda2=round(params.get("lambda2", 0.0), 3),
    )

    # Lower cutoff of the match integral, following Pratten et al.
    # (arXiv:2004.06503, Sec. V C 1): the minimum of f_low and the starting
    # GW frequency of the NR waveform.  If the NR starts *above* f_low the
    # minimum would put the band where the NR has no signal, so the cutoff is
    # raised just above the NR start instead (--no-flow-autobump keeps the
    # literal minimum).
    f_low_eff = args.f_low
    try:
        f_start = nr_f22_start_hz(params)
    except Exception:  # noqa: BLE001
        f_start = 0.0
    if f_start > 0:
        if f_start <= args.f_low:
            f_low_eff = f_start
        elif not args.no_flow_autobump:
            f_low_eff = float(math.ceil(1.08 * f_start))

    # The actually-used f_ref, resolved once and handed to every generation
    # call below so ripple and LAL always agree.  An explicit --f-ref is
    # bumped to f_low_eff; by default SXS uses the NR reference frequency
    # (where the spins and source frame are defined, possibly below f_low)
    # and CoRe uses f_low_eff.  Record *this* in the output.
    f_ref = (max(args.f_ref, f_low_eff) if args.f_ref is not None
             else rnc.resolve_f_ref(args, params, f_low_eff))
    common["f_ref"] = round(f_ref, 4)
    if args.bhns:
        h_nr = params["h"]
        common["post_peak_M"] = round(float(h_nr.t[-1] - h_nr.max_norm_time()), 1)

    if f_low_eff >= 0.9 * args.f_high:
        rows = []
        for model in models:
            r = _blank(model)
            r.update(common, f_low_eff=f_low_eff,
                     error=f"NR starts too high (f_low_eff={f_low_eff:.0f} Hz)")
            rows.append(r)
        return rows

    # NR strain in the frequency domain: the (2,2)-only target (always,
    # shared by every model), plus -- for each distinct higher-mode content
    # among the selected models -- a target built from exactly the (l, m)
    # multipoles that model family synthesizes (see rnc.model_lm_content),
    # not every SXS-available l = 2, 3, 4 mode.
    try:
        sub_nr = _sub_args(args, models[0], inclination, f_low_eff, False)
        freqs, hp22, hc22 = rnc.nr_to_frequency_domain(params, sub_nr)
        hm_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        for model in models:
            lm = rnc.model_lm_content(model)
            if lm is not None and lm not in hm_cache:
                _, hp_hm, hc_hm = rnc.nr_to_frequency_domain(
                    params, sub_nr, lm_content=lm)
                hm_cache[lm] = (hp_hm, hc_hm)
    except Exception as exc:  # noqa: BLE001
        rows = []
        for model in models:
            r = _blank(model)
            r.update(common, f_low_eff=f_low_eff, error=f"nr_fd: {exc}")
            rows.append(r)
        return rows

    if len(freqs) < 16:
        rows = []
        for model in models:
            r = _blank(model)
            r.update(common, f_low_eff=f_low_eff, n_bins=len(freqs),
                     error=f"NR grid unusable ({len(freqs)} bins)")
            rows.append(r)
        return rows

    psd = rnc.load_etd_psd(freqs)

    rows: list[dict] = []
    for model in models:
        lm = rnc.model_lm_content(model)
        nr_targets = {"22": (hp22, hc22)}
        if lm is not None:
            nr_targets["hm"] = hm_cache[lm]

        # The model waveform is generated once; only the NR target (22 vs
        # model-matched hm modes) changes below, so all_modes on sub_m is
        # unused here.
        sub_m = _sub_args(args, model, inclination, f_low_eff, False)
        sub_m.f_ref = f_ref          # identical for ripple and LAL
        iota_rad = math.radians(inclination)

        try:
            # jit-compiled once; reused by the orientation optimisation below
            template = rnc.RippleTemplate(model, f_ref, freqs, params, args.distance)
            hp_rip, hc_rip = template(params["chi1"], params["chi2"], iota_rad)
        except Exception as exc:  # noqa: BLE001
            for nm in nr_targets:
                r = _blank(model, nm)
                r.update(common, f_low_eff=f_low_eff, n_bins=len(freqs),
                         error=f"ripple: {exc}")
                rows.append(r)
            continue

        lal_hp = lal_hc = None
        if not args.no_lal:
            lal_res = rnc.generate_lal_waveform(sub_m, params, freqs)
            if lal_res is not None:
                lal_hp, lal_hc = lal_res

        # Self-consistency check: ripple vs LAL DIRECTLY, not vs NR. ripple
        # and LAL are two independent implementations of the *same*
        # approximant, so for identical parameters they should agree to
        # near machine precision (aligned models) or ~1e-6 (precessing,
        # MSA). A large value here means this row's
        # mismatch_lal_* is unreliable (a grid/generation bug), not that the
        # model genuinely fits NR worse under LAL than under ripple.
        selfcheck_opt = ""
        selfcheck_flag = ""
        if lal_hp is not None:
            try:
                mm_self = rnc.compute_mismatches(hp_rip, hc_rip, lal_hp, lal_hc, psd, freqs)
                selfcheck_opt = f"{mm_self['opt']:.6e}"
                if mm_self["opt"] > args.selfcheck_threshold:
                    selfcheck_flag = "FLAGGED"
                    print(f"    WARNING: {model} ripple/LAL self-mismatch "
                          f"{mm_self['opt']:.3e} > {args.selfcheck_threshold:.1e} "
                          f"-- mismatch_lal_* for this row is unreliable")
            except Exception as exc:  # noqa: BLE001
                selfcheck_flag = f"error: {exc}"

        for nm, (hp_nr, hc_nr) in nr_targets.items():
            r = _blank(model, nm)
            r.update(common, f_low_eff=f_low_eff, n_bins=len(freqs),
                     ripple_lal_selfcheck_opt=selfcheck_opt,
                     ripple_lal_flag=selfcheck_flag)
            try:
                mm = rnc.compute_mismatches(hp_nr, hc_nr, hp_rip, hc_rip, psd, freqs)
                rs = residual_summary(hp_nr + 1j * hc_nr,
                                      hp_rip + 1j * hc_rip, freqs)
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
                    mml = rnc.compute_mismatches(hp_nr, hc_nr, lal_hp, lal_hc, psd, freqs)
                    rsl = residual_summary(hp_nr + 1j * hc_nr,
                                           lal_hp + 1j * lal_hc, freqs)
                    r.update(
                        mismatch_lal_hp=f"{mml['hp']:.6e}",
                        mismatch_lal_hc=f"{mml['hc']:.6e}",
                        mismatch_lal_opt=f"{mml['opt']:.6e}",
                        lal_res_mean=f"{rsl['res_mean']:.6e}",
                        lal_res_min=f"{rsl['res_min']:.6e}",
                        lal_res_max=f"{rsl['res_max']:.6e}",
                    )
                if not args.no_optimize:
                    r.update(_polarization_match_columns(
                        hp_nr, template, sub_m, params, iota_rad, psd, freqs, args,
                        precessing=rnc.check_is_precessing(model),
                        multimodal=lm is not None,
                        hp_rip=hp_rip, hc_rip=hc_rip, run_lal=not args.no_lal))
            except Exception as exc:  # noqa: BLE001
                r["error"] = f"compare: {exc}"
            rows.append(r)

    return rows


def _polarization_match_columns(
    signal, template, sub_m, params, iota, psd, freqs, args, *,
    precessing, multimodal, hp_rip, hc_rip, run_lal,
) -> dict:
    """Polarization-maximised mismatch with numerical orientation optimisation.

    Procedure of Pratten et al. (arXiv:2004.06503, Sec. V C).  ``signal`` is
    the NR plus polarization (a detector with F+ = 1, Fx = 0).  The template
    polarization is maximised analytically, and its reference phase and a
    rigid rotation of the in-plane spins at f_ref numerically.  LAL is
    evaluated once at the optimum found for ripple (the two implement the
    same approximant), not optimised separately.
    """
    chi1, chi2 = params["chi1"], params["chi2"]
    cols = {"mismatch_pol_nominal": f"{1.0 - rnc.polmax_match(signal, hp_rip, hc_rip, psd, freqs):.6e}"}
    opt = rnc.optimise_template_orientation(
        signal, template, chi1, chi2, iota, psd, freqs,
        precessing=precessing, multimodal=multimodal,
        seed=args.seed, maxiter=args.anneal_maxiter)
    cols.update(mismatch_pol=f"{opt['mismatch']:.6e}",
                phi_ref_opt=f"{opt['phi_ref']:.5f}",
                spin_rot_opt=f"{opt['spin_rot']:.5f}",
                n_opt_evals=opt["n_evals"])
    if run_lal:
        lal_args = copy.copy(sub_m)
        lal_args.phase_c = opt["phi_ref"]
        lal_params = dict(params,
                          chi1=rnc.rotate_inplane_spin(chi1, opt["spin_rot"]),
                          chi2=rnc.rotate_inplane_spin(chi2, opt["spin_rot"]))
        lal_res = rnc.generate_lal_waveform(lal_args, lal_params, freqs)
        if lal_res is not None:
            cols["mismatch_lal_pol"] = (
                f"{1.0 - rnc.polmax_match(signal, lal_res[0], lal_res[1], psd, freqs):.6e}")
    return cols


# ---------------------------------------------------------------------------
# Results IO
# ---------------------------------------------------------------------------

def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {row["nr_id"] for row in csv.DictReader(f) if row.get("nr_id")}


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
    flagged = [r for r in rows if r.get("ripple_lal_flag") == "FLAGGED"]
    print(f"\n{'=' * 68}\n  Summary: {path}")
    print(f"  {len(rows)} rows, {len(ok)} scored, {n_fail} failed")
    if flagged:
        flagged_ids = sorted({r["nr_id"] for r in flagged})
        print(f"  ⚠ {len(flagged)} row(s) FLAGGED: ripple and LAL disagree "
              f"with EACH OTHER beyond --selfcheck-threshold, so their "
              f"mismatch_lal_* is unreliable. "
              f"Affected nr_id: {', '.join(flagged_ids[:10])}"
              f"{', ...' if len(flagged_ids) > 10 else ''}")
    if not ok:
        return

    groups: dict[tuple[str, str], list[float]] = {}
    for r in ok:
        groups.setdefault((r["model"], r["nr_modes"]), []).append(
            float(r["mismatch_opt"]))
    print(f"  {'model':<24s} {'NR':<6s} {'N':>5s}  {'median':>10s} "
          f"{'90th pct':>10s} {'max':>10s}")
    for (model, nm), vals in sorted(groups.items()):
        v = np.array(vals)
        print(f"  {model:<24s} {nm:<6s} {len(v):5d}  {np.median(v):10.3e} "
              f"{np.percentile(v, 90):10.3e} {v.max():10.3e}")

    pol = [r for r in ok if r.get("mismatch_pol")]
    if pol:
        groups = {}
        for r in pol:
            groups.setdefault((r["model"], r["nr_modes"]), []).append(
                float(r["mismatch_pol"]))
        print("\n  Polarization-maximised, orientation-optimised (mismatch_pol):")
        print(f"  {'model':<24s} {'NR':<6s} {'N':>5s}  {'median':>10s} "
              f"{'90th pct':>10s} {'max':>10s}")
        for (model, nm), vals in sorted(groups.items()):
            v = np.array(vals)
            print(f"  {model:<24s} {nm:<6s} {len(v):5d}  {np.median(v):10.3e} "
                  f"{np.percentile(v, 90):10.3e} {v.max():10.3e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.precompile is not None:
        rnc.set_nsbh_fmax(args.f_high if args.bhns else None)
        models = ([args.waveform] if args.waveform
                  else ["IMRPhenomNSBH"] if args.bhns else rnc.all_cbc_waveforms(args.bns))
        print(f"Precompiling {len(models)} model(s) up to {args.precompile} bins "
              f"into {rnc._JAX_CACHE_DIR}")
        rnc.precompile_ripple(models, args.precompile)
        return

    if args.ids:
        entries = [SimEntry(i, np.nan, [0, 0, 0], [0, 0, 0], is_tidal=args.bns or args.bhns)
                   for i in args.ids]
        if not args.bns:
            try:
                cat = {e.nr_id: e for e in (enumerate_bhns(args) if args.bhns
                                            else enumerate_sxs(args))}
                entries = [cat.get(e.nr_id, e) for e in entries]
            except Exception:  # noqa: BLE001
                pass
    else:
        entries = (enumerate_core(args) if args.bns
                   else enumerate_bhns(args) if args.bhns else enumerate_sxs(args))

    entries = filter_and_slice(entries, args)
    print(f"{len(entries)} simulations selected "
          f"({'CoRe BNS' if args.bns else 'SXS BHNS' if args.bhns else 'SXS BBH'} catalogue)")

    if args.dry_run:
        for e in entries:
            print(f"  {e.nr_id:<16s} q={e.q:6.3f}  precessing={e.precessing!s:<5}"
                  f"  ->  {', '.join(select_models(e, args))}")
        return

    results_path = Path(args.results).resolve()
    if args.overwrite and results_path.exists():
        results_path.unlink()
    if results_path.exists():
        with results_path.open() as f:
            header = next(csv.reader(f), [])
        if header != _FIELDS:
            sys.exit(f"{results_path.name} was written with a different column "
                     f"layout (an older version of this script); appending would "
                     f"misalign the columns. Use --overwrite or another --results.")
    done = load_done(results_path)
    if done:
        print(f"  {len(done)} already in {results_path.name}; skipping "
              f"(use --overwrite to redo)")

    # (entry, inclination) pairs, computed up front in catalogue order so
    # --seed reproducibility (and the --random-inclination draws) doesn't
    # depend on how many workers run them or in what order they finish.
    incl_rng = np.random.default_rng(args.seed + 1)
    pending = []
    for e in entries:
        if e.nr_id in done:
            continue
        if args.random_inclination:
            inclination = float(np.degrees(np.arccos(incl_rng.uniform(-1.0, 1.0))))
        else:
            inclination = default_inclination_deg(args)
        pending.append((e, inclination))

    t0 = time.time()

    def _report(i: int, total: int, nr_id: str, inclination: float,
                recs: list[dict]) -> None:
        dt = time.time() - t0
        print(f"\n[{i}/{total}  {dt / 60:.1f} min]  {nr_id}  "
              f"(iota = {inclination:.1f} deg)")
        for r in recs:
            if r["status"] == "ok":
                flag_tag = "  [FLAGGED: ripple/LAL disagree]" \
                    if r.get("ripple_lal_flag") == "FLAGGED" else ""
                print(f"    {r['model']:<22s} NR={r['nr_modes']:<4s} "
                      f"mm_opt={r['mismatch_opt']}  "
                      f"lal={r['mismatch_lal_opt'] or 'n/a'}{flag_tag}")
            else:
                print(f"    {r['model'] or '?':<22s} {r['status']}: {r['error']}")

    if args.n_cores > 1 and pending:
        print(f"  Running {len(pending)} simulations across "
              f"{args.n_cores} worker processes "
              f"(<= {args.max_concurrent_downloads} concurrent NR downloads)")
        # Workers are spawned (not forked): rnc's module-level jax import
        # happens before this point, and forking an already-multithreaded
        # jax/XLA process is unsafe (can deadlock in the child). spawn re-
        # imports everything fresh in each worker instead.
        ctx = multiprocessing.get_context("spawn")
        # Shared across all workers so a big --n-cores doesn't burst every
        # worker's first NR download at once and trip GitHub's rate limiter.
        download_sem = ctx.Semaphore(args.max_concurrent_downloads)
        with ProcessPoolExecutor(max_workers=args.n_cores, mp_context=ctx,
                                  initializer=_init_worker,
                                  initargs=(download_sem,)) as pool:
            futures = {
                pool.submit(run_sim, e, inclination, args): (e, inclination)
                for e, inclination in pending
            }
            for i, fut in enumerate(as_completed(futures), 1):
                e, inclination = futures[fut]
                recs = fut.result()
                append_rows(results_path, recs)
                _report(i, len(pending), e.nr_id, inclination, recs)
    else:
        for i, (e, inclination) in enumerate(pending, 1):
            recs = run_sim(e, inclination, args)
            append_rows(results_path, recs)
            _report(i, len(pending), e.nr_id, inclination, recs)

    summarize(results_path)


if __name__ == "__main__":
    main()
