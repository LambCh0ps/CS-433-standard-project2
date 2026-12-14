#!/bin/bash
# =============================================================================
# Copies the results of our runs (git-ignored on the cluster) into artifacts/, which is tracked.
# Run on Kuma from the repository root, after the jobs in runs/ have finished.
#
#   bash runs/collect_artifacts.sh
# =============================================================================
set -e
OUT=artifacts
mkdir -p $OUT

# iso-FLOP sweep: one json per point, summary.csv, the fit and its plot
mkdir -p $OUT/isoflop_v1
cp sweeps/isoflop_v1/*.json sweeps/isoflop_v1/summary.csv sweeps/isoflop_v1/scaling_fit.png $OUT/isoflop_v1/

# evaluations of the full-budget runs
for d in rl_scaling d14_code noe_rl full_runs; do
    mkdir -p $OUT/$d
    cp sweeps/$d/*.json $OUT/$d/
done

# final run: evaluations, packaged data card and manifests, log
mkdir -p $OUT/final
cp results/d14_final_*.json $OUT/final/
cp submission/data_card.json submission/data_manifest.json submission/submission.json $OUT/final/
cp sweeps/slurm/experiment_*.out $OUT/final/
[ -f results/final_code_outputs.jsonl ] && cp results/final_code_outputs.jsonl $OUT/final/

du -sh $OUT
