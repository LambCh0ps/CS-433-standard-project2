#!/bin/bash
# =============================================================================
# RL budgets from Felix's SFT model d14_math, one per array task.
# First copy it: cp /work/cs-433/faconsta/nanochat/chatsft_checkpoints/d14_math/*_000040.* \
#                   $NANOCHAT_BASE_DIR/chatsft_checkpoints/d14_math/
#
#   sbatch runs/rl_scaling.sbatch
# =============================================================================
#SBATCH --job-name=rl_scaling
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=sweeps/slurm/%x_%A_%a.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
source .venv/bin/activate

MATH=(1e7 4e7 8e7 2e7 3e7 6e7)
CODE=(0   0   0   2e7 0   0)
M=${MATH[$SLURM_ARRAY_TASK_ID]}
C=${CODE[$SLURM_ARRAY_TASK_ID]}
TAG=d14_math_rl_m${M}_c${C}
mkdir -p sweeps/rl_scaling

python -m scripts.chat_rl --model-tag=d14_math --model-step=40 --output-tag=$TAG --math-tokens=$M --code-tokens=$C
python -m scripts.evaluate --model=rl:$TAG --output=sweeps/rl_scaling/$TAG.json
