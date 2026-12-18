#!/bin/bash
# Make the saved results behind plot_waveform_consistency and plot_autodiff: ripple against LAL
# per waveform model (maximised_mismatch.py) and per mode (ripple's own per-mode test).
#
#   bash scripts/analysis/waveforms/run_waveforms.sh            # everything
#   bash scripts/analysis/waveforms/run_waveforms.sh modes      # one step, see below
#
# Steps: main mboff xasnrt modes. Needs uv and git; CPU only. Finished result files under
# outdir/ are skipped, so delete them (or do not extract the data release first) to recompute.
#
# WORKERS=32     worker processes, one core each
# N_SAMPLES=10000, N_MODE_SAMPLES=2000

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

HERE="$PWD/scripts/analysis/waveforms"
OUT="$PWD/outdir"
TREES="$OUT/ripple_trees"
WORKERS="${WORKERS:-32}"
N_SAMPLES="${N_SAMPLES:-10000}"
N_MODE_SAMPLES="${N_MODE_SAMPLES:-2000}"
BASE=e2a0b081ff918243a29d7744c26477a138bacdd8
LALSUITE=7.26.16
PYCBC=2.11.0

export JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

# tree NAME [PATCH...]: ripple at BASE plus the patches, committed, in $TREES/NAME.
tree() {
    local dir="$TREES/$1" patch
    shift
    [[ -d "$dir" ]] && return
    git clone -q https://github.com/GW-JAX-Team/ripple.git "$dir"
    git -C "$dir" checkout -q --detach "$BASE"
    for patch in "$@"; do
        git -C "$dir" apply "$HERE/patches/$patch"
    done
    git -C "$dir" add -A
    git -C "$dir" diff --cached --quiet ||
        git -C "$dir" -c user.name=local -c user.email=local@localhost commit -q -m "patched"
}

# compare NAME OUTDIR [ARGS...]: maximised_mismatch.py with the ripple tree NAME.
compare() {
    local dir="$TREES/$1" out="$OUT/waveforms/$2"
    shift 2
    RIPPLE_COMMIT=$(git -C "$dir" rev-parse HEAD) \
        uv run -q --no-project --python 3.12 --with "$dir" \
        --with "lalsuite==$LALSUITE" --with "pycbc==$PYCBC" --with numpy -- \
        python "$HERE/maximised_mismatch.py" "$@" \
        --n-samples "$N_SAMPLES" --workers "$WORKERS" --ripple-src "$dir" --outdir "$out"
}

HOM=hom_tests.patch              # per-mode test; LAL's XHM multibanding off
XASNRT=xas_nrtv3_mband_off.patch # LAL's multibanding off for XAS_NRTidalv3, on top of HOM

step_main() {
    tree main
    compare main pycbc all
    # The autodiff figure reads these from their own directories.
    local name dir
    for name in IMRPhenomPv2 IMRPhenomPv2_NRTidalv2; do
        dir="$OUT/waveforms/olmax"
        mkdir -p "$dir"
        cp -n "$OUT/waveforms/pycbc/$name"_n*_maxmatch.{csv,json} "$dir/"
    done
}

step_mboff() {
    tree mboff "$HOM"
    compare mboff pycbc_mboff IMRPhenomXHM IMRPhenomXPHM
    compare mboff pycbc_mboff IMRPhenomXHM IMRPhenomXPHM --drop-modes 32
}

step_xasnrt() {
    tree xasnrt "$HOM" "$XASNRT"
    compare xasnrt pycbc_mboff_xasnrt IMRPhenomXAS_NRTidalv3
}

step_modes() {
    tree mboff "$HOM"
    local raw="$OUT/modes/raw"
    # Modes over their thresholds fail the test; those are results, so carry on.
    (cd "$TREES/mboff" &&
        uv run -q --no-project --python 3.12 --with . --with "lalsuite==$LALSUITE" \
            --with pytest --with pytest-xdist --with numpy -- \
            python -m pytest tests/cross_validation/fd/test_hom_mismatches.py \
            --n-samples "$N_MODE_SAMPLES" --reference lal --outdir "$raw" \
            -n "$((WORKERS / 2 > 0 ? WORKERS / 2 : 1))" -rs -p no:cacheprovider) ||
        echo "pytest exit status $?"
    mkdir -p "$OUT/modes/per_mode"
    cp "$raw"/n"${N_MODE_SAMPLES}"_T32/*.json "$OUT/modes/per_mode/"
}

steps=("$@")
[[ $# -gt 0 ]] || steps=(main mboff xasnrt modes)
mkdir -p "$TREES"
for step in "${steps[@]}"; do
    echo "=== $(date -Is) $step"
    "step_$step"
done
