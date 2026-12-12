#!/bin/bash
# =============================================================================
# d16 with the recipe of d14_math, at the same total compute (~99.9% of B).
#
#   sbatch runs/d16_full.sbatch
# =============================================================================
#SBATCH --job-name=d16_full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=sweeps/slurm/%x_%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
source .venv/bin/activate
TAG=d16_math
mkdir -p sweeps/full_runs

python -m scripts.base_train --depth=16 --max-seq-len=1024 --window-pattern=L \
    --mixture="fineweb:0.65,finemath:0.35" --num-iterations=3455 --batch-size=512 --device-batch-size=32 \
    --sample-every=-1 --model-tag=$TAG

# tinygsm:0.5 of 200K documents = the 100K of d14_math
python -m scripts.chat_sft --model-tag=$TAG --num-iterations=40 --mixture="gsm8k:4,tinygsm:0.5,smoltalk:1" --val-every=-1
python -m scripts.evaluate --model=sft:$TAG --output=sweeps/full_runs/${TAG}_sft.json

python -m scripts.chat_rl --model-tag=$TAG --model-step=40 --math-tokens=2e7
python -m scripts.evaluate --model=rl:$TAG --output=sweeps/full_runs/${TAG}_rl.json
