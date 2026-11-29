#!/bin/bash
#SBATCH --job-name=math_d14_pretrain
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=/work/cs-433/$USER/nanochat

cd /work/cs-433/$USER/CS-433-standard-project2
mkdir -p logs "$NANOCHAT_BASE_DIR"
source .venv/bin/activate

python -u -m scripts.base_train \
    --depth=14 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture=configs/mixtures/math_pretrain.json \
    --num-iterations=4923 \
    --batch-size=512 \
    --device-batch-size=32 \
    --save-every=1000 \
    --model-tag=d14_math \
    --run=dummy
