#!/bin/bash
#SBATCH --job-name=math_d14_posttrain
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=/work/cs-433/$USER/nanochat

cd /work/cs-433/$USER/CS-433-standard-project2
mkdir -p logs results
source .venv/bin/activate

echo "=== 1. SFT MATHS ==="
python -u -m scripts.chat_sft \
    --source=base \
    --model-tag=d14_math \
    --model-step=4923 \
    --output-tag=d14_math \
    --num-iterations=40 \
    --mixture="gsm8k:4,tinygsm:1,smoltalk:1" \
    --val-every=0 \
    --run=dummy

echo "=== 2. RL MATHS ==="
python -u -m scripts.chat_rl \
    --source=sft \
    --model-tag=d14_math \
    --model-step=40 \
    --output-tag=d14_math \
    --math-tokens=20000000 \
    --code-tokens=0 \
    --save-every=100 \
    --run=dummy

echo "=== 3. EVALUATION OFFICIELLE ==="
python -u -m scripts.evaluate \
    --model=rl:d14_math \
    --output=results/axe1_math_eval.json \
    --save-outputs=results/axe1_math_outputs.jsonl
