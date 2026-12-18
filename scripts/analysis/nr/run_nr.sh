#!/bin/bash
# The three NR comparisons, all with the same ripple commit. Results go to
# outdir/nr/. Needs .venv-nr (environments/nr.txt), git and network access to SXS and CoRe.
#
#   bash scripts/analysis/nr/run_nr.sh              # all three
#   bash scripts/analysis/nr/run_nr.sh hybrids      # one: sxs-bbh, sxs-nsbh, hybrids
#
# WORKERS=32     processes for the SXS sweeps
# LIMIT=N        only the first N simulations of each SXS set, to test
# Rows already in a results file are skipped, so do not extract the data release first to recompute.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ROOT=$PWD
NR=$ROOT/scripts/analysis/nr
OUT=$ROOT/outdir/nr
export PY="${PY:-$ROOT/.venv-nr/bin/python}"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
RIPPLE_COMMIT=e2a0b081ff918243a29d7744c26477a138bacdd8

# ripple_at COMMIT: a checkout of that commit, and point the drivers at it.
ripple_at() {
    local dir="$ROOT/outdir/ripple_trees/nr_$1"
    if [[ ! -d "$dir" ]]; then
        git clone -q https://github.com/GW-JAX-Team/ripple.git "$dir"
        git -C "$dir" checkout -q --detach "$1"
    fi
    export RIPPLE_SRC="$dir" RIPPLE_NR_JAX_CACHE="$ROOT/outdir/jax_cache_nr/$1"
}

step_sxs_bbh() {
    ripple_at "$RIPPLE_COMMIT"
    bash "$NR/run_iota_rerun.sh"
}

step_sxs_nsbh() {
    ripple_at "$RIPPLE_COMMIT"
    (cd "$NR" &&
        "$PY" bhns_lambda.py &&
        "$PY" nr_catalog_comparison.py --bhns --aligned-only --n-cores 3 \
            ${LIMIT:+--limit $LIMIT} --results "$OUT/nr_catalog_comparison_bhns.csv")
}

step_hybrids() {
    ripple_at "$RIPPLE_COMMIT"
    local stem="$OUT/nr_catalog_comparison_bns_hybrids"
    "$PY" "$NR/bns_hybrid_nr_comparison.py" \
        --waveform IMRPhenomD_NRTidalv2 IMRPhenomXAS_NRTidalv3 \
        --results "${stem}_combined_f4096.csv"
    "$PY" "$NR/bns_hybrid_nr_comparison.py" \
        --waveform TaylorF2 IMRPhenomPv2_NRTidalv2 \
        --results "${stem}_TF2_Pv2NRT_f4096.csv"
}

steps=("$@")
[[ $# -gt 0 ]] || steps=(hybrids sxs-nsbh sxs-bbh)
mkdir -p "$OUT" "$ROOT/outdir/ripple_trees"
for step in "${steps[@]}"; do
    echo "=== $(date -Is) $step"
    "step_${step//-/_}"
done
