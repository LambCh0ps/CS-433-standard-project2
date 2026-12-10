#!/bin/bash
#SBATCH --job-name=nanochat_baseline
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4          # Key: request 1 GPU (or gpu:4, etc.)
#SBATCH --time=05:00:00
#SBATCH --job-name=nanochat_baseline
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Load necessary modules (depending on cluster configuration, usually CUDA)
# module load cuda

# Switch to your project directory
cd /home/nstaehel/CS-433-standard-project2/

# Run your script, note NPROC should match the number of GPUs requested
NPROC=4 bash runs/baseline.sh

