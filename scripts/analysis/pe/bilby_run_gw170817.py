"""GW170817 with bilby, mirroring jim_run_gw170817.py.

Same data, PSD, segment, band, priors and relative-binning likelihood as the jim run; see
gw170817_common.py for the shared settings and fetch_gw170817_data.py for the data.  There is
no injection: both samplers analyse the same noise realisation.

--approximant selects IMRPhenomXAS_NRTidalv3 (default, aligned spins) or
IMRPhenomXP_NRTidalv3 (precessing: spin magnitudes, tilts and azimuthal angles are sampled in
place of the aligned spins, see gw170817_common.py).  Output files are labelled accordingly.
"""

import argparse

import numpy as np

import bilby
from bilby.gw.source import lal_binary_neutron_star_relative_binning
from bilby.gw.likelihood.relative import RelativeBinningGravitationalWaveTransient

import gw170817_common as cfg

parser = argparse.ArgumentParser()
parser.add_argument("--outdir", default="GW170817_bilby_run", help="output directory")
parser.add_argument("--data", default=cfg.DEFAULT_DATA, help="file from fetch_gw170817_data.py")
parser.add_argument(
    "--approximant",
    default=cfg.DEFAULT_APPROXIMANT,
    choices=cfg.APPROXIMANTS,
    help="waveform model; IMRPhenomXP_NRTidalv3 is precessing and swaps the aligned-spin priors "
    "for spin magnitudes, tilts and azimuthal angles",
)
parser.add_argument("--npool", type=int, default=32, help="dynesty processes")
parser.add_argument(
    "--find-fiducial",
    action="store_true",
    help="refine the fiducial point with bilby's optimiser, print it for gw170817_common.py and exit",
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="build the likelihood, print ln L at the fiducial point and exit",
)
args = parser.parse_args()

outdir = args.outdir
precessing = cfg.is_precessing(args.approximant)
label = cfg.run_label(args.approximant)
bilby.core.utils.setup_logger(outdir=outdir, label=label)

# ── Data ───────────────────────────────────────────────────────────────────────
data = cfg.load_data(args.data)

ifo_list = bilby.gw.detector.InterferometerList([])
for name in cfg.DETECTORS:
    ifo = bilby.gw.detector.get_empty_interferometer(name)
    # bilby's default roll-off is 0.2 s; jim's is 0.4 s.  Set it before the first FFT.
    ifo.strain_data.roll_off = cfg.ROLL_OFF
    ifo.strain_data.set_from_time_domain_strain(
        data[name]["strain"],
        sampling_frequency=cfg.SAMPLING_FREQUENCY,
        duration=cfg.DURATION,
        start_time=cfg.SEGMENT_START,
    )
    ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
        frequency_array=data[name]["psd_frequencies"], psd_array=data[name]["psd"]
    )
    ifo.minimum_frequency = cfg.FMIN
    ifo.maximum_frequency = cfg.FMAX
    ifo_list.append(ifo)

# ── Waveform generator ─────────────────────────────────────────────────────────
# The relative-binning likelihood asks the source model for the waveform at its own bin
# edges, which only the *_relative_binning model supports.
waveform_generator = bilby.gw.waveform_generator.WaveformGenerator(
    duration=cfg.DURATION,
    sampling_frequency=cfg.SAMPLING_FREQUENCY,
    frequency_domain_source_model=lal_binary_neutron_star_relative_binning,
    parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_neutron_star_parameters,
    waveform_arguments=dict(
        minimum_frequency=cfg.FMIN,
        maximum_frequency=cfg.FMAX,
        reference_frequency=cfg.F_REF,
        waveform_approximant=args.approximant,
    ),
)

# ── Priors ─────────────────────────────────────────────────────────────────────
# Start from the BNS defaults (they carry the mass_1 / mass_2 constraints), then replace
# every sampled entry so the prior is exactly what jim_run_gw170817.py uses.
fid = cfg.get_fiducial(args.approximant)
priors = bilby.gw.prior.BNSPriorDict(aligned_spin=not precessing)
priors["chirp_mass"] = bilby.core.prior.Uniform(
    *cfg.MC_RANGE, name="chirp_mass", latex_label="$\\mathcal{M}$", unit="$M_\\odot$"
)
priors["mass_ratio"] = bilby.core.prior.Uniform(*cfg.Q_RANGE, name="mass_ratio", latex_label="$q$")
if precessing:
    # Spin magnitudes flat, orientations isotropic; theta_jn (Sine) comes from the defaults.
    for i in (1, 2):
        priors[f"a_{i}"] = bilby.core.prior.Uniform(0.0, cfg.A_MAX, name=f"a_{i}", latex_label=f"$a_{i}$")
        priors[f"tilt_{i}"] = bilby.core.prior.Sine(name=f"tilt_{i}", latex_label=f"$\\theta_{i}$")
    priors["phi_12"] = bilby.core.prior.Uniform(
        0.0, 2 * np.pi, name="phi_12", latex_label="$\\phi_{12}$", boundary="periodic"
    )
    priors["phi_jl"] = bilby.core.prior.Uniform(
        0.0, 2 * np.pi, name="phi_jl", latex_label="$\\phi_{JL}$", boundary="periodic"
    )
else:
    priors["chi_1"] = bilby.core.prior.Uniform(-cfg.CHI_MAX, cfg.CHI_MAX, name="chi_1", latex_label="$\\chi_1$")
    priors["chi_2"] = bilby.core.prior.Uniform(-cfg.CHI_MAX, cfg.CHI_MAX, name="chi_2", latex_label="$\\chi_2$")
priors["lambda_1"] = bilby.core.prior.Uniform(*cfg.LAMBDA_RANGE, name="lambda_1", latex_label="$\\Lambda_1$")
priors["lambda_2"] = bilby.core.prior.Uniform(*cfg.LAMBDA_RANGE, name="lambda_2", latex_label="$\\Lambda_2$")
priors["luminosity_distance"] = bilby.core.prior.Uniform(
    *cfg.DL_RANGE, name="luminosity_distance", latex_label="$d_L$", unit="Mpc"
)
priors["geocent_time"] = bilby.core.prior.Uniform(
    cfg.TRIGGER_TIME + cfg.T_C_RANGE[0],
    cfg.TRIGGER_TIME + cfg.T_C_RANGE[1],
    name="geocent_time",
    latex_label="$t_c$",
    unit="$s$",
)

# ── Likelihood ─────────────────────────────────────────────────────────────────
# Fiducial parameters must be in the sampling basis (chirp_mass / mass_ratio / chi_i, or the
# spin magnitudes and angles for the precessing model).  jim name -> bilby name; everything
# not listed is spelled the same in both.
JIM_TO_BILBY = dict(
    M_c="chirp_mass", q="mass_ratio", s1_z="chi_1", s2_z="chi_2", d_L="luminosity_distance",
    iota="theta_jn", phase_c="phase",
)
fiducial_parameters = {JIM_TO_BILBY.get(k, k): v for k, v in fid.items() if k != "t_c"}
fiducial_parameters["geocent_time"] = cfg.TRIGGER_TIME + fid["t_c"]

if args.find_fiducial:
    # Maximise the (relative-binning) likelihood, re-binning around the best point up to 5
    # times.  The sky position is confined to the EM counterpart's, which is known
    # independently of the GW data.
    if precessing:
        spin_bounds = dict(
            a_1=(0.0, cfg.A_MAX),
            a_2=(0.0, cfg.A_MAX),
            tilt_1=(0.0, np.pi),
            tilt_2=(0.0, np.pi),
            phi_12=(0.0, 2 * np.pi),
            phi_jl=(0.0, 2 * np.pi),
        )
    else:
        spin_bounds = dict(chi_1=(-cfg.CHI_MAX, cfg.CHI_MAX), chi_2=(-cfg.CHI_MAX, cfg.CHI_MAX))
    bounds = dict(
        chirp_mass=(1.1970, 1.1985),
        mass_ratio=(0.4, 1.0),
        **spin_bounds,
        lambda_1=(0.0, 2000.0),
        lambda_2=(0.0, 2000.0),
        luminosity_distance=(20.0, 60.0),
        theta_jn=(0.0, np.pi),
        phase=(0.0, 2 * np.pi),
        psi=(0.0, np.pi),
        ra=(3.40, 3.49),
        dec=(-0.45, -0.37),
        geocent_time=(cfg.TRIGGER_TIME - 0.03, cfg.TRIGGER_TIME + 0.05),
    )
    likelihood = RelativeBinningGravitationalWaveTransient(
        interferometers=ifo_list,
        waveform_generator=waveform_generator,
        fiducial_parameters=fiducial_parameters,
        epsilon=cfg.EPSILON,
    )
    # bilby's own update_fiducial_parameters=True loop returns whatever its last iteration
    # found, even when that is far worse than the one before (here: ln L -5870 after an
    # iteration that had reached +600), so drive one iteration at a time and keep the best.
    # Re-binned at a point the relative-binning ln L is exact there, so the comparison is fair.
    likelihood.parameters_to_be_updated = list(bounds)
    bounds_list = [bounds[key] for key in likelihood.parameters_to_be_updated]
    best = dict(fiducial_parameters)
    best_lnl = likelihood.log_likelihood_ratio(best)
    print(f"start: ln L = {best_lnl:.2f}")
    for iteration in range(5):
        candidate = likelihood.find_maximum_likelihood_parameters(
            bounds_list, iterations=1, maximization_kwargs=dict(seed=iteration, polish=False)
        )
        lnl = likelihood.log_likelihood_ratio(candidate)
        print(f"iteration {iteration + 1}: ln L = {lnl:.2f}")
        if lnl <= best_lnl + 0.1:
            break
        best, best_lnl = dict(candidate), lnl
        # the optimiser starts from, and fills in unsampled keys from, this attribute
        likelihood.fiducial_parameters = dict(best)
    likelihood.fiducial_parameters = dict(best)
    likelihood.set_fiducial_waveforms(best)
    likelihood.setup_bins()
    likelihood.compute_summary_data()
    print(f"ln L ratio at optimised fiducial = {likelihood.log_likelihood_ratio(best):.3f}")
    print("FIDUCIAL_PRECESSING = dict(" if precessing else "FIDUCIAL = dict(")
    # print in jim's names, in the same order as the fiducial dict it will replace
    for jim_key in (k for k in fid if k != "t_c"):
        print(f"    {jim_key}={float(best[JIM_TO_BILBY.get(jim_key, jim_key)]):.6g},")
    print(f"    t_c={float(best['geocent_time']) - cfg.TRIGGER_TIME:.6g},")
    print(")")
    raise SystemExit

print("Setting up likelihood...")
likelihood = RelativeBinningGravitationalWaveTransient(
    interferometers=ifo_list,
    waveform_generator=waveform_generator,
    fiducial_parameters=fiducial_parameters,
    epsilon=cfg.EPSILON,
)

if args.dry_run:
    for ifo in ifo_list:
        print(f"{ifo.name}: tukey alpha = {ifo.strain_data.alpha:.6f}, roll_off = {ifo.strain_data.roll_off}")
    print("priors:")
    for key, prior in priors.items():
        print(f"  {key}: {prior}")
    print(f"ln L ratio at fiducial point = {likelihood.log_likelihood_ratio(fiducial_parameters):.3f}")
    raise SystemExit

# ── Sampling ───────────────────────────────────────────────────────────────────
print("Sampling...")
result = bilby.core.sampler.run_sampler(
    likelihood,
    priors,
    sampler="dynesty",
    sample="acceptance-walk",
    nlive=2500,
    naccept=60,
    outdir=outdir,
    label=label,
    resume=False,
    npool=args.npool,
)
