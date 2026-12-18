# Figure and table data for the ripple paper

The saved results behind the figures and tables that compare [ripple](https://github.com/GW-JAX-Team/ripple)
with LALSuite and with numerical relativity (NR), and that time the two codes.

## Use

Extract the archive in the root of the analysis code, which creates `outdir/`, then run:

```bash
python -m scripts.reproduce_paper
```

`outdir/SHA256SUMS` checks the files: run `sha256sum -c SHA256SUMS` inside `outdir/`.

## ripple against LALSuite, per waveform: `waveforms/`

One CSV per model, one row per random draw (10,000 draws, seed 42, ET-D noise curve). Only rows
with `status` equal to `ok` are plotted. Names with `_no32` have the (3,2) mode removed from both
codes. The mismatch columns are `1 - overlap`, given for h+ (`_p`) and hx (`_c`):

| Column | Meaning |
| --- | --- |
| `ol_*` | not maximised over time or phase |
| `ol_dist_*` | the same quantity computed as a distance, without the floor near 1e-16 |
| `mm_*` | maximised over time and phase with `pycbc.filter.match` |
| `mmol_*` | the `ol` definition, at the best time and phase |

All runs use lalsuite 7.26.16 and ripple commit `e2a0b08`. The directories differ in the LALSuite
settings of the reference:

| Directory | LALSuite reference |
| --- | --- |
| `pycbc/`, `olmax/` | as ripple's tests set it up; `olmax/` holds copies of files in `pycbc/` |
| `pycbc_mboff/` | multibanding off |
| `pycbc_mboff_xasnrt/` | multibanding off, also for IMRPhenomXAS_NRTidalv3 |

## ripple against LALSuite, per mode: `modes/`

One JSON per model and mode, with `overlap_loss_p` and `overlap_loss_c` for 2,000 draws. Same
LALSuite settings as `pycbc_mboff/`.

## Models against NR: `nr/`

One row per simulation (`nr_id`), model and NR mode content (`nr_modes`: `22` for the (2,2) mode
alone, `hm` for the modes the model contains). The figures plot `mismatch_opt`, the ripple
mismatch with NR maximised over time and phase. `mismatch_lal_*` is the same for LALSuite. Rows
without a value failed to load or generate.

* `*_bbhAS_*` and `*_bbhP_*`: aligned-spin and precessing SXS simulations (catalogue v3.0.0) at
  60 solar masses, 20 to 1024 Hz, inclination 0 or 60 deg (in the file name). ripple commit
  `e2a0b08`. IMRPhenomHM here does not include any change to its phase.
* `*_bhns`: the 9 SXS NSBH simulations with aligned spins (`SXS:BHNS:0001` to `0009`) against
  IMRPhenomNSBH, at their own masses, from 8% above the NR starting frequency to 4096 Hz at an
  inclination of 60 deg. ripple commit `e2a0b08`.
* `*_bns_hybrids_*`: the 18 TEOBResumS-NR hybrids of the CoRe database (`Hyb:0001` to
  `Hyb:0018`), from 32 to 4096 Hz at an inclination of 60 deg. All four models use ripple commit
  `e2a0b08`.

Please cite the SXS and CoRe catalogues and TEOBResumS when using these files.

## Runtimes: `speed/`

One JSON per model for the time to generate 10^6 waveforms (seed 42, float64, 5 to 2048 Hz), on
4 s segments for BBH and 128 s for BNS and NSBH.

| Directory | Content |
| --- | --- |
| `speed/gpu/` | ripple on one NVIDIA A100. `mean_execution_time_s` is the runtime, without compilation (`compile_time_s`). ripplegw `0.5.0.dev3` (BBH) and `0.6.0.dev4` (BNS, NSBH), not `e2a0b08` |
| `speed/lal/` | LALSuite 8.0.0 in 32 processes on an AMD EPYC 7643. `total_wall_time_s` is the elapsed time, `aggregate_cpu_time_s` the time summed over the processes |

The same seed gives slightly different parameter arrays on a GPU and on a CPU, so the
`params_fingerprint` values of the two sides differ: they time draws from the same distribution,
not identical waveforms.

## Numerical instability in LAL's precession angles: `msa/`

All use IMRPhenomXP_NRTidalv3, on the source parameters in `accuracy_draws.csv`. The `mm_*` columns here, unlike those in `waveforms/`, are not
maximised over time or phase: each is `1 - overlap`, the larger of h+ and hx, from 5 to 4096 Hz on
128 s.

| File | Content |
| --- | --- |
| `root_gap_probe.csv` | float64 error of the gap between the two close roots, and of Omega_z,0, against 100-digit values, for LAL's formula (transcribed in Python) and ripple's; `rho` is the m of arXiv:1703.03967 Eq. 25 |
| `lal_roots_propagated.csv` | ripple with LAL's spin-cubic roots used wherever ripple uses roots. `mm_std`: ripple as shipped against LAL; `mm_roots`: ripple with LAL's roots against ripple as shipped; `mm_resid`: ripple with LAL's roots against LAL; `Om0_ripple`, `Om0_lalroots`: Omega_z,0 without and with them; `overlap_loss`: ripple against LAL in the accuracy run. ripple commit `e2a0b08`, lalsuite 7.26.16 |
| `lal_roots_rounding.csv` | for the draws with a mismatch above 1e-6: `mm_resid` again, and with B, C or D of the cubic moved by one unit in the last place (`mm_resid_B_up`, ...) or with glibc's `acos` and `cos` along the frequencies (`mm_resid_glibc`) |
| `accuracy_draws.csv` | the source parameters these files were computed from (input, not plotted) |
| `ET_D_psd.txt` | the ET-D noise curve used (input, not plotted) |

The analysis code tracks the same two inputs in `inputs/`, which is where its scripts read them.

## GW170817 posteriors: `ripple-v2-pe-posteriors.zip`

A second archive with the two posteriors of GW170817 with IMRPhenomXP_NRTidalv3, both on the
glitch-subtracted L1 strain (DCC P1700349). Extract it in the root of the analysis code too.

| File | Content |
| --- | --- |
| `pe/bilby/GW170817_XP_NRTidalv3_result.json` | bilby 2.8.2 with dynesty (acceptance-walk, 2500 live points) and LALSuite; 15,875 posterior samples |
| `pe/jim/GW170817_XP_NRTidalv3_samples.npz` | jim 0.6.1 with BlackJAX NS-AW (3500 live points) and ripple commit `2c8d63b`; 2,287 equal-weight samples |
| `pe/jim/GW170817_XP_NRTidalv3_nested.npz` | the jim run's nested-sampling weights, log-likelihoods, evidence and number of likelihood evaluations |

Sampling times in seconds, without the set-up before sampling:

| Run | Hardware | Time | Stored as |
| --- | --- | --- | --- |
| bilby | 32 cores of an AMD EPYC 7643 | 27,677 (7 h 41 min) | `sampling_time` in the result JSON |
| jim | one NVIDIA A100 40 GB | 5,959 (99 min) | `sampling_time` in the nested `.npz` |

The two runs use different numbers of live points

`python -m scripts.figures.plot_gw170817` makes the corner plot from them.

## Reproducibility

Values near machine precision depend on the CPU, so a rerun does not reproduce them digit for
digit.
