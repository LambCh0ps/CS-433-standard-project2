#!/bin/bash
# =============================================================================
# Iso-FLOP sweep, one point per array task (see scripts/sweep_isoflop.py --dry-run).
#
#   sbatch runs/sweep_isoflop.sbatch
# =============================================================================
#SBATCH --job-name=isoflop
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=sweeps/slurm/%x_%A_%a.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
source .venv/bin/activate

python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --index "$SLURM_ARRAY_TASK_ID"
