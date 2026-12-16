#!/bin/bash
#SBATCH --job-name=nanochat_eval_sft_steps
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

# SFT-length ablation for free: evaluate every saved SFT checkpoint of d14_code on the full validation suite.
# Step 150 is evaluated again here (to results/sft_d14_code_s150.json) so that all steps share the same settings
# (1 GPU, default batch size): results/sft_d14_code.json was made with 4 GPUs, and scores move a little with that.
set -e
cd /home/nstaehel/CS-433-standard-project2/
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p results logs

for step in 25 50 75 100 125 150; do
    out=results/sft_d14_code_s$step.json
    [ -f "$out" ] && continue
    python -m scripts.evaluate --model sft:d14_code:$step \
        --output $out --save-outputs results/sft_d14_code_s${step}_outputs.jsonl
done
