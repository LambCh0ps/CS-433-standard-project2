#!/bin/bash
# Data build only (download + filter + dedup + decontamination: CPU work). The cluster has no CPU partition,
# so we take 1 GPU and many CPUs instead of wasting 4 GPUs on it.
#SBATCH --job-name=nanochat_prep_code
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
cd /home/nstaehel/CS-433-standard-project2/
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
# export HF_TOKEN=...   # optional: higher Hugging Face rate limits

python -m scripts.prepare_data --config configs/data/code_focus.json --num-workers 16
python -m scripts.prepare_data --rl
python -m scripts.prepare_data --list
