"""GW170817 with jim, mirroring bilby_run_gw170817.py.

Same data, PSD, segment, band, priors and relative-binning (heterodyne) likelihood as the
bilby/dynesty run; see gw170817_common.py for the shared settings and
fetch_gw170817_data.py for the data.  There is no injection, so both
samplers analyse the same noise realisation.  Parameter names are jim's (see
gw170817_common.py for the mapping to bilby's).

--approximant selects IMRPhenomXAS_NRTidalv3 (default, aligned spins) or
IMRPhenomXP_NRTidalv3 (precessing: spin magnitudes, tilts and azimuthal angles are sampled in
place of the aligned spins, see gw170817_common.py).  Output files are labelled accordingly.
"""

import argparse
import time
from pathlib import Path

import corner
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jimgw.core.jim import Jim
from jimgw.core.prior import (
    CombinePrior,
    UniformPrior,
    CosinePrior,
    SinePrior,
)
from jimgw.core.single_event.data import Data, PowerSpectrum
from jimgw.core.single_event.detector import get_H1, get_L1, get_V1
from jimgw.core.single_event.likelihood import (
    HeterodynedTransientLikelihoodFD,
    TransientLikelihoodFD,
)
from jimgw.core.single_event.waveform import (
    RippleIMRPhenomXAS_NRTidalv3,
    RippleIMRPhenomXP_NRTidalv3,
)
from jimgw.core.single_event.transforms import (
    MassRatioToSymmetricMassRatioTransform,
    SpinAnglesToCartesianSpinTransform,
    SkyFrameToDetectorFrameSkyPositionTransform,
)
from jimgw.core.transforms import BoundToBound, CosineTransform
from jimgw.samplers.config import BlackJAXNSAWConfig

import gw170817_common as cfg

seed = 123
parser = argparse.ArgumentParser()
parser.add_argument("--outdir", default="GW170817_jim_run", help="output directory")
parser.add_argument("--data", default=cfg.DEFAULT_DATA, help="file from fetch_gw170817_data.py")
parser.add_argument(
    "--approximant",
    default=cfg.DEFAULT_APPROXIMANT,
    choices=cfg.APPROXIMANTS,
    help="waveform model; IMRPhenomXP_NRTidalv3 is precessing and swaps the aligned-spin priors "
    "for spin magnitudes, tilts and azimuthal angles",
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="build the likelihood, print ln L at the fiducial point and exit",
)
args = parser.parse_args()

outdir = Path(args.outdir)
precessing = cfg.is_precessing(args.approximant)
label = cfg.run_label(args.approximant)
trigger_time = cfg.TRIGGER_TIME

# --- Data and PSD (read from the file bilby_run_gw170817.py also reads) ---

data = cfg.load_data(args.data)
ifos = [get_H1(), get_L1(), get_V1()]
for ifo in ifos:
    strain = Data.from_td(
        jnp.asarray(data[ifo.name]["strain"]),
        1.0 / cfg.SAMPLING_FREQUENCY,
        start_time=cfg.SEGMENT_START,
        trigger_time=trigger_time,  # the reference time of t_c
        name=ifo.name,
    )
    # jim's default is already 0.4 s; bilby's is 0.2 s, so both scripts set it explicitly.
    strain.set_tukey_window(roll_off=cfg.ROLL_OFF)
    ifo.set_data(strain)
    ifo.set_psd(
        PowerSpectrum(
            jnp.asarray(data[ifo.name]["psd"]),
            jnp.asarray(data[ifo.name]["psd_frequencies"]),
            ifo.name,
        )
    )

waveform = (RippleIMRPhenomXP_NRTidalv3 if precessing else RippleIMRPhenomXAS_NRTidalv3)(
    f_ref=cfg.F_REF
)

# --- Prior ---
#
# Identical to the one in bilby_run_gw170817.py: flat in everything except the isotropic
# angles (iota, dec).  bilby's mass_1 / mass_2 constraints are not reproduced; with the
# narrow chirp-mass range they cut nothing.  For the precessing model the aligned spins
# s{1,2}_z and iota are replaced by spin magnitudes and angles (a_i flat, tilt_i and theta_jn
# isotropic, phi_12 and phi_jl flat), exactly as in bilby's precessing BNS prior.

if precessing:
    spin_priors = [
        UniformPrior(0.0, cfg.A_MAX, parameter_names=["a_1"]),
        UniformPrior(0.0, cfg.A_MAX, parameter_names=["a_2"]),
        SinePrior(parameter_names=["tilt_1"]),
        SinePrior(parameter_names=["tilt_2"]),
        UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phi_12"]),
        UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phi_jl"]),
        SinePrior(parameter_names=["theta_jn"]),
    ]
else:
    spin_priors = [
        UniformPrior(-cfg.CHI_MAX, cfg.CHI_MAX, parameter_names=["s1_z"]),
        UniformPrior(-cfg.CHI_MAX, cfg.CHI_MAX, parameter_names=["s2_z"]),
        SinePrior(parameter_names=["iota"]),
    ]

prior = CombinePrior(
    [
        UniformPrior(*cfg.MC_RANGE, parameter_names=["M_c"]),
        UniformPrior(*cfg.Q_RANGE, parameter_names=["q"]),
        *spin_priors,
        UniformPrior(*cfg.LAMBDA_RANGE, parameter_names=["lambda_1"]),
        UniformPrior(*cfg.LAMBDA_RANGE, parameter_names=["lambda_2"]),
        UniformPrior(*cfg.DL_RANGE, parameter_names=["d_L"]),
        UniformPrior(*cfg.T_C_RANGE, parameter_names=["t_c"]),
        UniformPrior(0.0, 2 * jnp.pi, parameter_names=["phase_c"]),
        UniformPrior(0.0, jnp.pi, parameter_names=["psi"]),
        UniformPrior(0.0, 2 * jnp.pi, parameter_names=["ra"]),
        CosinePrior(parameter_names=["dec"]),
    ]
)

# --- Transforms ---
#
# The NS AW sampler needs every sampled parameter in [0, 1].


def uniform_to_unit(name, lo, hi):
    return BoundToBound(
        name_mapping=([name], [f"{name}_unit"]),
        original_lower_bound=lo,
        original_upper_bound=hi,
        target_lower_bound=0.0,
        target_upper_bound=1.0,
    )


def sine_to_unit(name):
    return [
        CosineTransform(name_mapping=([name], [f"cos_{name}"])),
        uniform_to_unit(f"cos_{name}", -1.0, 1.0),
    ]


if precessing:
    spin_transforms = [
        uniform_to_unit("a_1", 0.0, cfg.A_MAX),
        uniform_to_unit("a_2", 0.0, cfg.A_MAX),
        *sine_to_unit("tilt_1"),
        *sine_to_unit("tilt_2"),
        uniform_to_unit("phi_12", 0.0, 2 * jnp.pi),
        uniform_to_unit("phi_jl", 0.0, 2 * jnp.pi),
    ]
    inclination_transforms = sine_to_unit("theta_jn")
else:
    spin_transforms = [
        uniform_to_unit("s1_z", -cfg.CHI_MAX, cfg.CHI_MAX),
        uniform_to_unit("s2_z", -cfg.CHI_MAX, cfg.CHI_MAX),
    ]
    inclination_transforms = sine_to_unit("iota")

sample_transforms = [
    SkyFrameToDetectorFrameSkyPositionTransform(ifos=ifos),
    uniform_to_unit("M_c", *cfg.MC_RANGE),
    uniform_to_unit("q", *cfg.Q_RANGE),
    *spin_transforms,
    uniform_to_unit("lambda_1", *cfg.LAMBDA_RANGE),
    uniform_to_unit("lambda_2", *cfg.LAMBDA_RANGE),
    *inclination_transforms,
    uniform_to_unit("d_L", *cfg.DL_RANGE),
    uniform_to_unit("t_c", *cfg.T_C_RANGE),
    uniform_to_unit("phase_c", 0.0, 2 * jnp.pi),
    uniform_to_unit("psi", 0.0, jnp.pi),
    uniform_to_unit("azimuth", 0.0, 2 * jnp.pi),
    *sine_to_unit("zenith"),
]

# The spin-angle conversion is conditioned on (M_c, q, phase_c), so it must run before q is
# replaced by eta.
likelihood_transforms = [MassRatioToSymmetricMassRatioTransform]
if precessing:
    likelihood_transforms.insert(0, SpinAnglesToCartesianSpinTransform(freq_ref=cfg.F_REF))

# --- Likelihood ---
#
# The waveform takes likelihood-space parameters, i.e. eta instead of q and, for the
# precessing model, Cartesian spins and iota instead of the spin angles and theta_jn.
_p = {k: jnp.float64(v) for k, v in cfg.get_fiducial(args.approximant).items()}
for transform in likelihood_transforms:
    _p = dict(transform.forward(_p))
fiducial_likelihood_parameters = {k: float(v) for k, v in _p.items()}

if args.dry_run:
    # The exact likelihood, not the heterodyned one: at the fiducial point they are equal by
    # construction, and this is the quicker of the two to build.
    exact = TransientLikelihoodFD(ifos, waveform=waveform, f_min=cfg.FMIN, f_max=cfg.FMAX)
    for ifo in ifos:
        print(f"{ifo.name}: tukey roll_off = {cfg.ROLL_OFF}, n_freq = {len(ifo.data.frequencies)}")
    print(f"ln L ratio at fiducial point = {float(exact.evaluate(fiducial_likelihood_parameters)):.3f}")
    raise SystemExit

likelihood = HeterodynedTransientLikelihoodFD(
    ifos,
    waveform=waveform,
    f_min=cfg.FMIN,
    f_max=cfg.FMAX,
    epsilon=cfg.EPSILON,
    reference_parameters=fiducial_likelihood_parameters,
)

# --- Sample ---
#
# n_live matches bilby's nlive; n_target is jim's default and dynesty's nact has no direct
# equivalent.

N_LIVE = 3500
N_DELETE_FRAC = 0.5

jim = Jim(
    likelihood,
    prior,
    sample_transforms=sample_transforms,
    likelihood_transforms=likelihood_transforms,
    periodic=[
        *(["phi_12_unit", "phi_jl_unit"] if precessing else []),
        "phase_c_unit",
        "psi_unit",
        "azimuth_unit",
    ],
    sampler_config=BlackJAXNSAWConfig(
        n_live=N_LIVE,
        n_delete_frac=N_DELETE_FRAC,
        n_target=60,
    ),
    seed=seed,
)

outdir.mkdir(parents=True, exist_ok=True)
start_time = time.time()
jim.sample()
end_time = time.time()
print(f"Sampling took {(end_time - start_time) / 60:.2f} mins")

# --- Results ---

diagnostics = jim.get_diagnostics()
print(f"log Z = {diagnostics['log_Z']:.2f} ± {diagnostics['log_Z_error']:.2f}")
print(f"Likelihood evaluations: {diagnostics['n_likelihood_evaluations']:,}")

chains = jim.get_samples()
names = list(jim.prior.parameter_names)
samples = np.stack([chains[key] for key in names]).T
np.savez(outdir / f"{label}_samples.npz", **chains)

# get_samples() keeps only the equal-weight points (anesthetic posterior_points, i.e. about
# sum(w)/max(w) of them) and drops the weights.  Keep the dead points and their weights too,
# so the effective sample size can be computed under any definition after the run.
nested = jim.sampler._nested_samples
weights = np.asarray(nested.get_weights(), dtype=float)
np.savez(
    outdir / f"{label}_nested.npz",
    weights=weights,
    log_likelihood=np.asarray(nested["logL"]),
    log_likelihood_birth=np.asarray(nested["logL_birth"]),
    n_live=N_LIVE,
    n_delete_frac=N_DELETE_FRAC,
    **{k: v for k, v in diagnostics.items() if np.ndim(v) == 0},
)
print(f"Dead points: {len(weights):,}")
print(f"Equal-weight samples (posterior_points): {len(chains['log_likelihood']):,}")
print(f"Effective samples, sum(w)/max(w): {weights.sum() / weights.max():,.0f}")
print(f"Effective samples, Kish: {weights.sum() ** 2 / np.sum(weights ** 2):,.0f}")
print(f"Largest single weight fraction: {weights.max() / weights.sum():.2e}")

parameter_labels = {
    "M_c": r"$\mathcal{M}_c\,[M_\odot]$",
    "q": r"$q$",
    "s1_z": r"$\chi_1$",
    "s2_z": r"$\chi_2$",
    "lambda_1": r"$\Lambda_1$",
    "lambda_2": r"$\Lambda_2$",
    "iota": r"$\iota$",
    "a_1": r"$a_1$",
    "a_2": r"$a_2$",
    "tilt_1": r"$\theta_1$",
    "tilt_2": r"$\theta_2$",
    "phi_12": r"$\phi_{12}$",
    "phi_jl": r"$\phi_{JL}$",
    "theta_jn": r"$\theta_{JN}$",
    "d_L": r"$d_L\,[\mathrm{Mpc}]$",
    "t_c": r"$t_c\,[\mathrm{s}]$",
    "phase_c": r"$\phi$",
    "psi": r"$\psi$",
    "ra": r"$\alpha$",
    "dec": r"$\delta$",
}

fig = corner.corner(samples, labels=[parameter_labels.get(k, k) for k in names])
fig.savefig(outdir / f"{label}_corner.png")
