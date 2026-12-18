#!/bin/bash
# SXS BBH comparison, all registered models, at fixed inclination 0 and 60 deg. Writes the four
# files plot_nr_inclination reads, to outdir/nr/. Rows already there are skipped. Use run_nr.sh,
# which sets up ripple; to confine the run to 32 cores:  taskset -c 128-159 bash run_nr.sh sxs-bbh
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$(cd ../../.. && pwd)/outdir/nr"
mkdir -p "$OUT/logs"

# sxs.load asks api.github.com for the latest catalogue release once per process even when
# everything is cached (60 unauthenticated calls/h per IP; 32 workers per sweep exhaust it).
# Pin the cached tag (v3.0.0, the one the earlier runs used) so no worker makes the call.
# The pin only works once the tag is cached, so a first run asks GitHub for the latest release.
if [[ -f "${SXS_CACHE_DIR:-$HOME/.cache/sxs}/simulations_v3.0.0.bz2" ]]; then
    export SXS_PIN_TAG=v3.0.0
    export PYTHONPATH=$PWD/pin_sxs_tag${PYTHONPATH:+:$PYTHONPATH}
else
    echo "warning: SXS catalogue v3.0.0 (the saved results) is not cached; using the latest" >&2
fi

date; echo "ripple: $(git -C "${RIPPLE_SRC:-../../../ripple}" log --oneline -1)"
${PY:-python} nr_catalog_comparison.py --precompile 16384 > "$OUT/logs/precompile.log" 2>&1
date
for kind in aligned-only precessing-only; do
  tag=$([ $kind = aligned-only ] && echo bbhAS || echo bbhP)
  for iota in 0 60; do
    echo "=== $tag iota=$iota start $(date)"
    ${PY:-python} nr_catalog_comparison.py --inclination $iota --n-cores "${WORKERS:-32}" \
        ${LIMIT:+--limit $LIMIT} \
        --results "$OUT/nr_catalog_comparison_${tag}_iota${iota}_rerun.csv" --$kind \
        > "$OUT/logs/sxs_${tag}_iota${iota}.log" 2>&1
    rc=$?
    echo "=== $tag iota=$iota done  $(date) exit=$rc"
  done
done
