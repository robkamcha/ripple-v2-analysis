# ripple (GPU) vs LAL (CPU) waveform timing

How long does it take to evaluate a waveform approximant **N = 10⁶ times**, in ripple
on a GPU versus in LALSuite on CPU?

Both backends draw their parameters from the same seeded generator
([params.py](params.py)) and record a fingerprint of the resulting arrays, so the
merge step can verify the two jobs really evaluated identical inputs rather than two
independent random draws.

The speedup study uses N = 10⁶ draws per model (seed 42, float64) from 5 to 2048 Hz, on a 4 s
segment for the BBH models and a 128 s segment for the BNS and NSBH models: ripple on one NVIDIA
A100 against LALSuite on 32 cores of an AMD EPYC 7643. The saved timings, in the data release
under `outdir/speed/`, were made with LALSuite 8.0.0 and ripplegw `0.5.0.dev3` (BBH) and
`0.6.0.dev4` (BNS, NSBH). The scripts install ripple commit `e2a0b08`.

## Files

| File | Role |
|---|---|
| [params.py](params.py) | Seeded parameter + frequency-grid construction, shared by both backends |
| [bench_utils.py](bench_utils.py) | Parameter draws and run information, copied from ripple's benchmarks |
| [lal_backend.py](lal_backend.py) | LAL call wrapper, vendored from ripple-dev's `tests/cross_validation/reference/lal.py` |
| [ripple_timing.py](ripple_timing.py) | GPU timing: chunked `jax.vmap`, compiled once |
| [lal_timing.py](lal_timing.py) | CPU timing: a process pool across the job's cores |
| [run_lal_workstation.sh](run_lal_workstation.sh) | The LAL side on a workstation, without a scheduler |
| [merge_results.py](merge_results.py) | Pairs the two, writes `comparison.json` and the figure |
| [submit_gpu_slurm.sh](submit_gpu_slurm.sh) | Skeleton Slurm job for the GPU side, to adapt to your cluster |

## Running the study

Run these from this directory.

```bash
# GPU: ripple, on any machine with a GPU, one model at a time (writes results/<device>/):
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python -r ../../../environments/benchmarks_gpu.txt
.venv-gpu/bin/python ripple_timing.py IMRPhenomD --duration 4
# or all models on a Slurm cluster, with that environment, after editing the #SBATCH lines:
sbatch submit_gpu_slurm.sh

# CPU: LAL, pinned to 32 physical cores (writes results_workstation/cpu/)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r ../../../environments/benchmarks_cpu.txt
bash run_lal_workstation.sh 0-31 IMRPhenomD IMRPhenomXPHM ...   # any list of models

# Merge: put the GPU results in results/ first
.venv/bin/python merge_results.py --results-dir results --lal-dir results_workstation \
    --lal-pattern '*_lal_workstation.json'
```

The last step writes `results/comparison.json` and a figure in `../figures/`. The speedup is
`speedup_vs_lal_wall` (one GPU against 32 cores) or `speedup_vs_lal_single_core`.

For the BNS and NSBH models use a 128 s segment, in other directories, because `merge_results.py`
keys the results by model only:

```bash
.venv-gpu/bin/python ripple_timing.py TaylorF2 --duration 128 --outdir results_T128
DURATION=128 OUTDIR=results_workstation_T128 bash run_lal_workstation.sh 0-31 TaylorF2 ...
```

## The paper's table

`python -m scripts.figures.make_tables` (from the repository root) writes `plots/table_speedup.csv`
from the JSONs in `outdir/speed/gpu/` and `outdir/speed/lal/`. The data release fills these
directories. After your own runs, copy the `*_ripple.json` and `*_lal*.json` files there, one of
each per model.

## Running locally

Small N, on CPU, no cluster, to check that the scripts run:

```bash
uv run --no-project --python 3.12 --with-requirements ../../../environments/benchmarks_cpu.txt \
    python ripple_timing.py IMRPhenomD --n-waveforms 1000 --n-runs 2 --device cpu \
    --duration 4 --outdir /tmp/rt
uv run --no-project --python 3.12 --with-requirements ../../../environments/benchmarks_cpu.txt \
    python lal_timing.py IMRPhenomD --n-waveforms 1000 --n-threads 4 --duration 4 --outdir /tmp/rt
uv run --no-project --python 3.12 --with-requirements ../../../environments/benchmarks_cpu.txt \
    python merge_results.py --results-dir /tmp/rt --figures-dir /tmp/rt/figures
```

The two backends print a fingerprint of their parameter draws. The same seed gives different
draws on GPU and CPU, so a GPU-against-CPU merge warns and records `params_match: false`: the two
sides time draws from the same distribution, not identical waveforms.

Use Python 3.12: lalsuite publishes no 3.13 wheels.

## Reading the results

`comparison.json` reports two speedups per waveform, and they answer different
questions:

- `speedup_vs_lal_single_core` — one GPU against one CPU core. The
  implementation-level comparison.
- `speedup_vs_lal_wall` — one GPU against the whole 32-core node LAL actually ran
  on. The practical one; smaller by roughly the thread count.

The single-core figure is **measured**, not derived as `wall × n_threads`: each
worker times its own block, and `aggregate_cpu_time_s` is the sum of those
durations. The product would fold scheduler overhead and memory-bandwidth
contention into what looks like waveform cost. `parallel_efficiency`
(`aggregate_cpu_time_s / (total_wall_time_s × n_threads)`) is how busy the workers
were.

### Caveats

- **Compilation is excluded** from ripple's reported time and recorded separately as
  `compile_time_s`. It is not negligible — IMRPhenomXPHM takes minutes — but it is
  paid once per program, not once per waveform, which is the regime an N = 10⁶
  benchmark is about.
- **ripple's numbers are batched**, LAL's are per-call. That is the actual
  difference between the two libraries, not an artefact, but it does mean the
  comparison is "throughput at scale", not "latency of one waveform".
- **`n_padded`** counts the extra evaluations spent padding the final chunk to a
  uniform shape. It is small relative to N but the reported per-waveform time is
  divided by the real N, not by N + n_padded.

## Grid

`--duration` sets the segment length on both scripts; the study uses 4 s for BBH (about 8,200 frequency
bins) and 128 s for BNS and NSBH. Without it, `params.default_duration` picks 32 s for BBH and 128 s for tidal models, as
the mismatch comparisons do. The duration is part of every output file name (`T4`):

```
results/<device>/IMRPhenomD_T4_ripple.json
results/cpu/IMRPhenomD_T4_lal.json
```

Both backends must be on the same grid for the ratio to mean anything. The parameter fingerprint
cannot catch a duration mismatch, so `merge_results.py` checks duration and frequency band
separately and records the outcome as `grid_match`.

Other settings: `f_min = 5 Hz`, `f_max = 2048 Hz`, `f_ref = 50 Hz`, `seed = 42`,
`precision = float64`.
