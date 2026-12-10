#!/bin/bash
#SBATCH --job-name=nanochat_code_focus
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# d14 recipe. Expected on 4x L40S: pretraining ~2-2.5 h (baseline: 1.0e18 FLOPs in ~45 min), SFT ~5 min, RL ~1-1.5 h, eval ~1 min.
cd /home/nstaehel/CS-433-standard-project2/
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
SKIP_PRETRAIN=1 NPROC=4 bash runs/code_focus.sh
