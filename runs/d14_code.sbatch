#!/bin/bash
# =============================================================================
# Code data: d14 pretrained with 20% codeparrot (index 0) vs Felix's d14_math (index 1), same SFT + MBPP and RL.
# First copy his base model: cp /work/cs-433/faconsta/nanochat/base_checkpoints/d14_math/*_004923* \
#                               $NANOCHAT_BASE_DIR/base_checkpoints/d14_mbpp/
#
#   sbatch runs/d14_code.sbatch
# =============================================================================
#SBATCH --job-name=d14_code
#SBATCH --array=0-1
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
TAGS=(d14_code d14_mbpp)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
OUT=sweeps/d14_code
mkdir -p $OUT

# 4813 steps: 99.9% of B with 6e7 RL tokens (scripts/allocate_budget.py)
if [ "$TAG" = d14_code ]; then
python -m scripts.base_train --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture="fineweb:0.5,finemath:0.3,codeparrot:0.2" --num-iterations=4813 --batch-size=512 --device-batch-size=32 \
    --sample-every=-1 --model-tag=$TAG
fi

python -m scripts.chat_sft --model-tag=$TAG --num-iterations=40 --mixture="gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:1" --val-every=-1
python -m scripts.evaluate --model=sft:$TAG --output=$OUT/${TAG}_sft.json

for CODE in 0 2e7; do
    python -m scripts.chat_rl --model-tag=$TAG --model-step=40 --output-tag=${TAG}_rl_m4e7_c$CODE --math-tokens=4e7 --code-tokens=$CODE
    python -m scripts.evaluate --model=rl:${TAG}_rl_m4e7_c$CODE --output=$OUT/${TAG}_rl_m4e7_c$CODE.json
done
