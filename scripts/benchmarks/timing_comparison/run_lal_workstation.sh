#!/bin/bash
# The LAL (CPU) half of the speedup study on a workstation without a scheduler.
#
# N = 1e6 per model, seed 42, 4 s segment, 32 worker processes, float64 parameter draw. LAL holds
# the GIL for part of each call, so it has to be a process pool: a thread pool overstates the
# time per core. Everything written here carries an `_$SUFFIX` suffix and lives in its own
# directory, apart from the results of the GPU jobs.
#
# Usage, from this directory:
#   setsid nohup bash run_lal_workstation.sh 0-31 IMRPhenomNSBH IMRPhenomD ... \
#       > /dev/null 2>&1 < /dev/null &
#
# CPUSET pins the whole run to cores (taskset); give physical cores of one socket, not their SMT
# siblings. Models run one after another so they cannot perturb each other's timings.
# Already-finished models are skipped, so the script can be re-run after an interruption.
#
# No --max-seconds: there is no walltime, and a truncated run would be an extrapolation instead
# of a measurement.

set -uo pipefail

CPUSET="${1:?usage: $0 <CPUSET, e.g. 0-31> <MODEL>...}"
shift
(( $# )) || { echo "usage: $0 <CPUSET> <MODEL>..." >&2; exit 1; }

N_WAVEFORMS="${N_WAVEFORMS:-1000000}"
N_WORKERS="${N_WORKERS:-32}"
DURATION="${DURATION:-4}"
EXECUTOR="${EXECUTOR:-process}"
SUFFIX="${SUFFIX:-workstation}"

cd "$(dirname "${BASH_SOURCE[0]}")"
# Set OUTDIR for another segment length: merge_results.py keys results by waveform
# only, so T4 and T128 files must not share a directory.
OUTDIR="${OUTDIR:-results_${SUFFIX}}"
mkdir -p logs "$OUTDIR/cpu"
PROGRESS="logs/progress_${SUFFIX}.txt"

# Parameters are drawn with JAX: CPU only, float64 (matches the ripple job's draw).
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
# LAL is single-threaded; the parallelism is our worker pool.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for MODEL in "$@"; do
    src="${OUTDIR}/cpu/${MODEL}_T${DURATION}_lal.json"
    dst="${OUTDIR}/cpu/${MODEL}_T${DURATION}_lal_${SUFFIX}.json"
    if [[ -f "$dst" ]]; then
        echo "$(date -Is) skip   ${MODEL} (already done)" >> "$PROGRESS"
        continue
    fi
    echo "$(date -Is) start  ${MODEL}  cpuset ${CPUSET}  ${EXECUTOR} x${N_WORKERS}" >> "$PROGRESS"
    SECONDS=0
    taskset -c "$CPUSET" "${PY:-.venv/bin/python}" lal_timing.py "$MODEL" \
        --n-waveforms "$N_WAVEFORMS" --n-threads "$N_WORKERS" --executor "$EXECUTOR" \
        --duration "$DURATION" --outdir "$OUTDIR" \
        > "logs/lal_${MODEL}_T${DURATION}_${SUFFIX}.log" 2>&1
    status=$?
    # lal_timing writes <MODEL>_T<d>_lal.json; add the suffix.
    if (( status == 0 )) && [[ -f "$src" ]]; then
        mv "$src" "$dst"
        echo "$(date -Is) done   ${MODEL}  ${SECONDS} s" >> "$PROGRESS"
    else
        echo "$(date -Is) FAILED ${MODEL}  exit ${status} after ${SECONDS} s" >> "$PROGRESS"
    fi
done
echo "$(date -Is) all finished" >> "$PROGRESS"
