#!/bin/bash
# =============================================================================
# Math RL on Noé's SFT model (92.25% of B), one RL budget per array task.
# First copy it: cp /scratch/nstaehel/share/chatsft_checkpoints/d14_code/*_000150.* \
#                   $NANOCHAT_BASE_DIR/chatsft_checkpoints/noe_sft/
#
#   sbatch runs/noe_rl.sbatch
# =============================================================================
#SBATCH --job-name=noe_rl
#SBATCH --array=0-3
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

MATH=(4e7 4e7 4e7 6e7)
CODE=(0   1e7 2e7 0)
M=${MATH[$SLURM_ARRAY_TASK_ID]}
C=${CODE[$SLURM_ARRAY_TASK_ID]}
TAG=noe_rl_m${M}_c${C}
mkdir -p sweeps/noe_rl

python -m scripts.chat_rl --model-tag=noe_sft --model-step=150 --output-tag=$TAG --math-tokens=$M --code-tokens=$C
python -m scripts.evaluate --model=rl:$TAG --output=sweeps/noe_rl/$TAG.json
