#!/bin/bash
# GW170817 with bilby (LAL, CPU) and jim (ripple, GPU): data, both samplers, comparison.
#
#   bash scripts/analysis/pe/run_gw170817.sh fetch      # strain and PSDs from GWOSC
#   bash scripts/analysis/pe/run_gw170817.sh bilby      # CPU, hours on NPOOL cores
#   bash scripts/analysis/pe/run_gw170817.sh jim        # needs a GPU
#   bash scripts/analysis/pe/run_gw170817.sh compare
#
# Needs .venv-pe-bilby (environments/pe_bilby.txt) for fetch, bilby and compare, and
# .venv-pe-jim (environments/pe_jim.txt) for jim. The two samplers can run on different
# machines: copy outdir/pe/data/ so that both read the same file.
#
# APPROXIMANT=IMRPhenomXP_NRTidalv3   or IMRPhenomXAS_NRTidalv3
# NPOOL=32                            bilby processes
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ROOT=$PWD
PE=$ROOT/scripts/analysis/pe
OUT=$ROOT/outdir/pe
DATA=$OUT/data/GW170817.npz
APPROXIMANT="${APPROXIMANT:-IMRPhenomXP_NRTidalv3}"
NPOOL="${NPOOL:-32}"
LABEL="GW170817_${APPROXIMANT#IMRPhenom}"
BILBY_PY="${BILBY_PY:-$ROOT/.venv-pe-bilby/bin/python}"
JIM_PY="${JIM_PY:-$ROOT/.venv-pe-jim/bin/python}"

[[ $# -gt 0 ]] || { sed -n '2,15p' "$0"; exit 1; }
for step in "$@"; do
    case "$step" in
    fetch)
        "$BILBY_PY" "$PE/fetch_gw170817_data.py" --out "$DATA" --if-missing ;;
    bilby)
        mkdir -p "$OUT/bilby"
        "$BILBY_PY" "$PE/env_versions.py" > "$OUT/bilby/environment.txt"
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            "$BILBY_PY" "$PE/bilby_run_gw170817.py" --approximant "$APPROXIMANT" \
            --data "$DATA" --outdir "$OUT/bilby" --npool "$NPOOL" ;;
    jim)
        mkdir -p "$OUT/jim"
        "$JIM_PY" "$PE/env_versions.py" > "$OUT/jim/environment.txt"
        JAX_ENABLE_X64=true "$JIM_PY" "$PE/jim_run_gw170817.py" --approximant "$APPROXIMANT" \
            --data "$DATA" --outdir "$OUT/jim" ;;
    compare)
        "$BILBY_PY" "$PE/compare_samplers.py" --bilby "$OUT/bilby/${LABEL}_result.json" \
            --jim "$OUT/jim/${LABEL}_samples.npz" ;;
    *) echo "unknown step: $step" >&2; exit 1 ;;
    esac
done
