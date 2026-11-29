#!/bin/bash
#SBATCH --job-name=math_d14_eval_sft
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=/work/cs-433/$USER/nanochat

cd /work/cs-433/$USER/CS-433-standard-project2
mkdir -p logs results
source .venv/bin/activate

python -u -m scripts.evaluate \
    --model=sft:d14_math \
    --output=results/axe1_math_sft_eval.json \
    --save-outputs=results/axe1_math_sft_outputs.jsonl
