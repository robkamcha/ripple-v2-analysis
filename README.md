# ripple-v2-analysis

Analysis code for the paper *"New hardware-accelerated and accurate waveform approximants for fast gravitational wave parameter estimation"* [[2612.26995](https://arxiv.org/abs/2612.26995)]. It compares [ripple](https://github.com/GW-JAX-Team/ripple)
waveforms with LALSuite and numerical relativity, studies where the two codes differ, and
benchmarks their speed.

## Make the paper figures and tables

The figures and tables are made from saved results in `outdir/`, which is not tracked. Download
`ripple-v2-figure-data.zip` from the
[`data-v1` release](https://github.com/robkamcha/ripple-v2-analysis/releases/tag/data-v1) of this
repository (the data will move to Zenodo), and extract it in the repository root, or regenerate
the results with the studies below. Then:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r environments/figures.txt
.venv/bin/python -m scripts.reproduce_paper
```

The figures and tables are written to `plots/`. `configs/paper.json` lists the result files each one uses.

| Figure | Script in `scripts/figures/` | Data from study |
| --- | --- | --- |
| `mismatch_by_waveform`, `mismatch_by_mode` | `plot_waveform_consistency` | 1 |
| `ad_fd_mismatch_cdf_vertical` | `plot_autodiff` | 1, 5 |
| `nr_catalog_comparison_iota0_iota60` | `plot_nr_inclination` | 2, `sxs-bbh` |
| `TEOBResumS-NR_hybrids_ripple_vs_LAL_mismatch_stacked` | `plot_nr_hybrids` | 2, `hybrids` |
| `msa_root_gap`, `msa_ripple_ripple_lal_roots_vs_lal` | `plot_msa` | 6 |
| Table of NSBH mismatches (`table_nsbh_nr.csv`) | `make_tables` | 2, `sxs-nsbh` |
| Table of runtimes and speedup (`table_speedup.csv`) | `make_tables` | 3 |
| GW170817 corner plot (needs the posteriors, see study 4) | `plot_gw170817` | 4 |

## ripple version

All studies use ripple commit `e2a0b08` (branch `ripple-dev`), pinned in `environments/` and the
run scripts. This ensures that the results of this study remain reproducible as ripple continues its development. Two saved results in
the data release are older: the GW170817 posteriors were made with `2c8d63b`, and the GPU timings
with ripplegw `0.5.0.dev3` (BBH) and `0.6.0.dev4` (BNS, NSBH).

## Studies

| | Study | Code |
| --- | --- | --- |
| 1 | ripple against LAL, per waveform model and per higher mode | `scripts/analysis/waveforms/` |
| 2 | ripple and LAL against NR: SXS (BBH, BHNS) and the 18 CoRe NR hybrids (BNS) | `scripts/analysis/nr/` |
| 3 | Speedup of ripple on a GPU over LAL on CPU, 10^6 waveforms | `scripts/benchmarks/timing_comparison/` |
| 4 | GW170817: bilby (LAL) against jim (ripple) | `scripts/analysis/pe/` |
| 5 | Pv2 and Pv2_NRTidalv2: maximised match against LAL | `scripts/analysis/waveforms/` |
| 6 | Accuracy of the MSA root R_m against mpmath, and its effect on the waveform | `scripts/analysis/msa/` |

`scripts.reproduce_paper` leaves out only the corner plot of study 4, whose posteriors are a
separate archive.

Each study has its own package list in `environments/`, because they need different versions of
ripple and LALSuite. Run all commands from the repository root.

## Regenerating the results

Each study writes to `outdir/`, where the figure scripts read. The waveform and NR scripts skip
result files and rows that are already there, so start without the data release for the sets you
want to recompute.

### 1 and 5: ripple against LAL

```bash
bash scripts/analysis/waveforms/run_waveforms.sh          # main mboff xasnrt modes
```

CPU only; needs `uv` and git. Frequencies run from 5 Hz to 2048 Hz on 32 s segments for BBH, and
to 4096 Hz on 128 s for BNS and NSBH. The script clones ripple at a fixed commit into
`outdir/ripple_trees/`, applies the patches in `scripts/analysis/waveforms/patches/`, runs `maximised_mismatch.py`
(10,000 draws per model, every frequency-domain model LAL has) and ripple's per-mode test
(2,000 draws per mode of HM, XHM and XPHM). The maximised match of Pv2 and Pv2_NRTidalv2 is part
of the `main` step and is copied to `outdir/waveforms/olmax/`.

The two patches change only ripple's tests, not the waveforms: they add the per-mode test and
switch LAL's multibanding off in the LAL reference. `WORKERS` sets the number of processes. `N_SAMPLES` and
`N_MODE_SAMPLES` are for quick tests: the figures look for the default sizes, which are in the
file names.

### 2: NR

```bash
uv venv --python 3.12 .venv-nr
uv pip install --python .venv-nr/bin/python -r environments/nr.txt
bash scripts/analysis/nr/run_nr.sh                        # hybrids sxs-nsbh sxs-bbh
```

All three use the same ripple commit, which the script clones. The
catalogues are downloaded on first use (the SXS cache is about 14 GB). The sweeps run on CPU,
and `sxs-bbh` takes a few hours on 32 cores. See `scripts/analysis/nr/BHNS.md` for the black hole-neutron
star choices.

### 3: Speedup

See `scripts/benchmarks/timing_comparison/README.md`. It needs a GPU for ripple.

### 4: GW170817

```bash
uv venv --python 3.12 .venv-pe-bilby
uv pip install --python .venv-pe-bilby/bin/python -r environments/pe_bilby.txt
uv venv --python 3.12 .venv-pe-jim
uv pip install --python .venv-pe-jim/bin/python -r environments/pe_jim.txt
bash scripts/analysis/pe/run_gw170817.sh fetch bilby jim compare
```

`fetch` downloads the strain from GWOSC, with the glitch-subtracted L1 file for the analysis
segment (DCC P1700349), and estimates the PSDs once for both samplers. `bilby` takes hours on 32
cores and `jim` needs a GPU. `compare` prints the Jensen-Shannon divergence between the two
posteriors for each parameter. `APPROXIMANT` selects `IMRPhenomXP_NRTidalv3` (default) or
`IMRPhenomXAS_NRTidalv3`.

The sampler outputs are `outdir/pe/bilby/<label>_result.json` and
`outdir/pe/jim/<label>_samples.npz`, with `<label>` such as `GW170817_XP_NRTidalv3`. The data
release has the `IMRPhenomXP_NRTidalv3` pair in a second archive,
`ripple-v2-pe-posteriors.zip`: extract it in the repository root instead of running the
samplers.

With both outputs in place, this makes the paper's GW170817 corner plot,
`GW170817_BNS_prec_comp_corner_smooth_interesting_posteriorV2`, in the environment of the figure
scripts:

```bash
.venv/bin/python -m scripts.figures.plot_gw170817
```

### 6: MSA roots

```bash
uv venv --python 3.12 .venv-msa
uv pip install --python .venv-msa/bin/python -r environments/msa.txt
.venv-msa/bin/python -m scripts.analysis.msa.root_gap --workers 32
.venv-msa/bin/python -m scripts.analysis.msa.root_substitution --workers 32        # a few minutes
.venv-msa/bin/python -m scripts.analysis.msa.root_rounding --workers 8             # after it
```

`root_gap` solves the MSA spin cubic of each draw with LAL's float64 trigonometric formula and
with ripple's deflated cubic, and compares the gap between the two close roots, and
`Omega_z,0`, with 100-digit mpmath values. It uses a Python transcription of LAL's formulas and
calls neither code.

`root_substitution` replaces ripple's root solver with LAL's trigonometric formula, both at
initialisation and along the frequencies, so everything ripple derives from the roots comes from
the unstable ones. The formula runs outside XLA, and the initialisation roots are computed with
ripple run op by op, because the last bits of the inputs change the result. For each draw,
`lal_roots_propagated.csv` holds the overlap loss of ripple with LAL's roots against ripple as
shipped (`mm_roots`), of ripple as shipped against LAL (`mm_std`), and of ripple with LAL's roots
against LAL (`mm_resid`). The loss is not maximised over time or phase; it is the larger of the
two polarisations, from 5 to 4096 Hz on 128 s.

The figure `msa_ripple_ripple_lal_roots_vs_lal` plots `mm_roots` against `mm_std`. A draw
on the diagonal is one where LAL's roots change ripple by as much as ripple differs from LAL.
Exact zeros are drawn at the smallest nonzero value of the axis.

`root_rounding` repeats the substitution on the draws with a mismatch above 1e-6, with one of the
cubic's coefficients moved by one unit in the last place, to show how much of what is left is
rounding. `make_tables` prints the resulting counts.

All three scripts use the source parameters of the paper's BNS accuracy run for IMRPhenomXP_NRTidalv3,
`inputs/accuracy_draws.csv`, and the ET-D noise curve in `inputs/`. They write
`root_gap_probe.csv`, `lal_roots_propagated.csv` and `lal_roots_rounding.csv` to `outdir/msa/`.

## Limitations

- Values near machine precision depend on the CPU, so a rerun does not reproduce them digit for digit. This is especially apparent in MSA roots tests:
-- `root_substitution` does not reproduce LAL on every ill-conditioned draw: ripple's inputs to the
  cubic can differ from LAL's in the last bits. LAL's own result on such draws also depends on
  the build and CPU, so `mm_std` need not equal the accuracy run's `overlap_loss`.
-- Likewise, `root_gap` evaluates a Python transcription of LAL's formula, so single points need
  not be what the compiled LAL computes.


## For the authors

The data release is built from the results in `outdir/`:

```bash
.venv/bin/python -m scripts.data.make_release    # writes data/, the files to upload to Zenodo
```

`make_release` also writes `ripple-v2-pe-posteriors.zip` from every bilby result under `outdir/pe/`
that has matching jim samples, with the names the samplers write (see study 4).
