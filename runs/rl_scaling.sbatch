#!/bin/bash
# =============================================================================
# How much RL is worth its compute? Several RL budgets from the same SFT checkpoint (d14_math), 1 GPU per point.
# First: sbatch runs/rl_scaling_setup.sbatch   (wait for "SETUP OK")
# Then:  sbatch runs/rl_scaling.sbatch               (every point)
#        sbatch --array=4-5 runs/rl_scaling.sbatch   (only some of them)
#
#   index  math tokens  code tokens   C_RL (about, % of B)
#     0       1e7           0            0.5
#     1       4e7           0            2.1
#     2       8e7           0            4.2
#     3       2e7          2e7           2.1
#     4       3e7           0            1.6
#     5       6e7           0            3.2
# The points at 0 (SFT only) and 2e7 math tokens already exist: results/axe1_math_*.json on the branch felix.
#
# The parent already used 98.8% of B, so some points end above B (index 2: ~103%). They measure the gain of RL only:
# a final run has to pay for its RL with fewer pretraining steps.
# Results: sweeps/rl_scaling/<tag>.json (scores + ledger). Resubmitting an index skips the stages that are done.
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

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
PARENT=d14_math
MATH=(1e7 4e7 8e7 2e7 3e7 6e7)
CODE=(0 0 0 2e7 0 0)
M=${MATH[$SLURM_ARRAY_TASK_ID]}
C=${CODE[$SLURM_ARRAY_TASK_ID]}
TAG="${PARENT}_rl_m${M}_c${C}"
OUT=sweeps/rl_scaling
source .venv/bin/activate
mkdir -p "$OUT"

if [ ! -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$PARENT/meta_000040.json" ]; then
    echo "ERROR: no SFT checkpoint $PARENT in $NANOCHAT_BASE_DIR: run runs/rl_scaling_setup.sbatch first"
    exit 1
fi
echo "=== $TAG: $M math + $C code RL tokens"
nvidia-smi --query-gpu=name,memory.total --format=csv

# chat_rl cannot resume, so only the final checkpoint is saved (its presence means that RL is finished)
if compgen -G "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$TAG/meta_*.json" > /dev/null; then
    echo "RL already done, skipping"
else
    python -u -m scripts.chat_rl --source=sft --model-tag="$PARENT" --model-step=40 --output-tag="$TAG" \
        --math-tokens="$M" --code-tokens="$C" --save-every=1000000
fi
python -u -m scripts.evaluate --model="rl:$TAG" --output="$OUT/$TAG.json" --save-outputs="$OUT/${TAG}_outputs.jsonl"
echo "DONE: $OUT/$TAG.json"
