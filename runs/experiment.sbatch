#!/bin/bash
# =============================================================================
# runs/experiment.sh on 4 GPUs, in a fresh base directory.
#
#   sbatch runs/experiment.sbatch
# =============================================================================
#SBATCH --job-name=experiment
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=sweeps/slurm/%x_%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_final
NPROC=4 bash runs/experiment.sh
