#!/bin/bash
# Skeleton of a Slurm job for the GPU (ripple) half of the speedup study: a job array with one
# model per task. Adapt the #SBATCH lines and the site setup below to your cluster.
#
# Build the environment once, from this directory, on a machine like the GPU nodes:
#   uv venv --python 3.12 .venv-gpu
#   uv pip install --python .venv-gpu/bin/python -r ../../../environments/benchmarks_gpu.txt
# Then submit, also from this directory:
#   sbatch submit_gpu_slurm.sh                  # all 13 models
#   sbatch --array=0,4 submit_gpu_slurm.sh      # some of them, by their index in MODELS below
#
# BBH models are timed on a 4 s segment and write to results/<device>/; BNS and NSBH models on
# 128 s, to results_T128/<device>/.
#
#SBATCH --job-name=ripple-timing
#SBATCH --array=0-12
#SBATCH --gres=gpu:1              # the paper used one NVIDIA A100 per model
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00           # per task; the slowest model took about 45 minutes on an A100
#SBATCH --output=%x-%A_%a.out
##SBATCH --partition=CHANGEME     # remove one '#' and name your GPU partition
##SBATCH --account=CHANGEME

set -euo pipefail

MODELS=(
    IMRPhenomD IMRPhenomHM IMRPhenomPv2 IMRPhenomXAS IMRPhenomXHM IMRPhenomXP IMRPhenomXPHM
    TaylorF2 IMRPhenomNSBH IMRPhenomD_NRTidalv2 IMRPhenomPv2_NRTidalv2
    IMRPhenomXAS_NRTidalv3 IMRPhenomXP_NRTidalv3
)
N_BBH=7    # the first seven are the BBH models

N_WAVEFORMS="${N_WAVEFORMS:-1000000}"
N_RUNS="${N_RUNS:-5}"
DEVICE="${DEVICE:-gpu}"           # cpu, with a small N_WAVEFORMS, to try the script out

# Slurm runs a copy of this script, so take the sources from the directory it was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"

# ---- site setup: load what your cluster needs before Python runs, for example
# module load Python/3.12
# The jax[cuda12] wheels bring their own CUDA libraries and need only the driver.

PY="${PY:-.venv-gpu/bin/python}"
# Let XLA grow its allocation, so that the chunk size is planned from the memory that is free.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

TASK="${SLURM_ARRAY_TASK_ID:?submit with sbatch, or set SLURM_ARRAY_TASK_ID}"
MODEL="${MODELS[$TASK]}"
if (( TASK < N_BBH )); then
    DURATION=4
    OUTDIR="${OUTDIR:-results}"
else
    DURATION=128
    OUTDIR="${OUTDIR:-results_T128}"
fi

echo "$(date -Is) ${MODEL}: ${N_WAVEFORMS} waveforms of ${DURATION} s on $(hostname)"
"$PY" ripple_timing.py "$MODEL" --device "$DEVICE" --duration "$DURATION" \
    --n-waveforms "$N_WAVEFORMS" --n-runs "$N_RUNS" --precision float64 --outdir "$OUTDIR"
