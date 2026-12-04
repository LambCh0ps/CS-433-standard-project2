#!/bin/bash
# =============================================================================
# Iso-FLOP sweep on SCITAS (SLURM job array): one sweep point per array task, 1 GPU each.
#
# Once, before the sweep (CPU work, can run on a login/CPU node):
#   export NANOCHAT_BASE_DIR=/work/cs-433/$USER/nanochat
#   python -m scripts.prepare_data --config configs/data/example_math_code.json
#   python -m scripts.tok_train
#   python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --dry-run   # check the plan and indices
#
# Then (from the repository root; SLURM needs the log directory to exist before the job starts):
#   mkdir -p sweeps/slurm
#   sbatch runs/sweep_isoflop.sbatch                      # every point (array 0-11)
#   sbatch --array=0-7 runs/sweep_isoflop.sbatch           # only the 1e17 and 3e17 budgets (cheapest first)
#   python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --collect   # afterwards: summary.csv
#
# A task that hits the time limit can simply be resubmitted with the same index: finished stages are skipped.
# Pretraining itself restarts from step 0 if it was interrupted (use --save-every in base_train to change that).
#
# Cluster: Kuma (ssh <gaspar>@kuma.hpc.epfl.ch, from the EPFL network or VPN).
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
# Same account/partition/qos as the team's working jobs (course account cs-433, L40S 48GB GPUs).
# 12 h is what a full 3e18 d14 pretraining fit in on l40s; the sweep points (<=1e18) need much less.
# RAM comes with the cores (8 cores = ~46 GB), so no --mem is needed.

set -e
CONFIG="${CONFIG:-configs/sweeps/isoflop_v1.json}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/work/cs-433/$USER/nanochat}"
mkdir -p sweeps/slurm
source .venv/bin/activate

nvidia-smi --query-gpu=name,memory.total --format=csv
python -m scripts.sweep_isoflop --config "$CONFIG" --index "$SLURM_ARRAY_TASK_ID"
