#!/bin/bash
# Campaign (not in the paper): 2 processes x 100 draws over n in {500, 1000, 2000, 5000, 10000},
# one thread each, then the merged statistics and the figure.
# Usage: bash run_campaign.sh OUTDIR   (run from this folder; PY defaults to python)
set -e
cd "$(dirname "$0")"
OUT=${1:?outdir}; TAG=campaign_inside; PY=${PY:-python}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for i in 0 1; do
    START=$((i * 100))
    $PY run_rff_sweep.py --n_grid 500 1000 2000 5000 10000 --rep_start $START --n_reps 100 --T 20000 --check_every 1000 \
        --kappa_psi 0.010 --amp_scale 0.20 --eta 0.0167 --threads 1 --tag "${TAG}_part$i" --out "$OUT" > "$OUT/${TAG}_part$i.log" 2>&1 &
done
wait
$PY make_fig_rff.py --detail "$OUT"/${TAG}_part*_runs_detail.json --params "$OUT/${TAG}_part0_params.json" \
    --fig "$OUT/fig_logistic_spectral_rate_ci.pdf" --summary "$OUT/${TAG}_merged_summary.json"
