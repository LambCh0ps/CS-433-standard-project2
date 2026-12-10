#!/bin/bash
#SBATCH --job-name=nanochat_eval_baseline
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
cd /home/nstaehel/CS-433-standard-project2/
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p results

# 1) Every saved SFT checkpoint (checkpoint selection, error analysis)
for step in 25 50 75 84; do
    python -m scripts.evaluate --model sft:d12_baseline:$step \
        --output results/d12_baseline_s$step.json \
        --save-outputs results/d12_baseline_s${step}_outputs.jsonl
done

# 2) Exactly what the graders run, on the packaged submission
python -m scripts.evaluate --submission submission_baseline/
