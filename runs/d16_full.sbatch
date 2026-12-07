#!/bin/bash
# =============================================================================
# A full-budget d16 with the recipe of the d14_math lineage (branch felix), to compare the two sizes at equal compute.
#   sbatch runs/d16_full.sbatch
#
# Same as d14_math: 65% fineweb + 35% finemath, 40 SFT steps, 2e7 math RL tokens. Only the size changes, and the
# number of pretraining steps so that the total stays at ~99.9% of B, as for the d14:
#   pretraining 3455 x 512 x 1024 tokens  97.25%
#   SFT           40 x 512 x 1024 tokens   1.13%
#   RL           2e7 math tokens          ~1.52%  (measured on the d14, scaled by the FLOPs per token)
# SFT data: the d14 used tinygsm:1 of a 100K-document source. The sweep's data (configs/data/example_math_code.json)
# has 200K documents, so tinygsm:0.5 gives the same 100K conversations.
#
# Needs the sweep's data and tokenizer. Resubmitting continues: finished stages are skipped, and pretraining
# resumes from its last checkpoint. Results: sweeps/full_runs/d16_math_{sft,rl}.json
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

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
TAG=d16_math
STEPS=3455
OUT=sweeps/full_runs
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
RL="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$TAG"
source .venv/bin/activate
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 1. Pretraining"
if [ -f "$BASE/optim_$(printf %06d $STEPS)_rank0.pt" ]; then
    echo "already done, skipping"
else
    RESUME=()
    # the optimizer state is the last file of a checkpoint to be written
    LAST=$(ls "$BASE" 2>/dev/null | sed -n 's/^optim_\([0-9]*\)_rank0\.pt$/\1/p' | sort | tail -n 1 || true)
    if [ -n "$LAST" ]; then
        RESUME=(--resume-from-step=$((10#$LAST)))
        echo "resuming from step $LAST"
    fi
    python -u -m scripts.base_train --depth=16 --max-seq-len=1024 --window-pattern=L \
        --mixture="fineweb:0.65,finemath:0.35" --num-iterations=$STEPS --batch-size=512 --device-batch-size=32 \
        --save-every=1000 --sample-every=-1 --model-tag="$TAG" ${RESUME[@]+"${RESUME[@]}"}
fi

echo "=== 2. SFT"
if compgen -G "$SFT/meta_*.json" > /dev/null; then
    echo "already done, skipping"
else
    python -u -m scripts.chat_sft --source=base --model-tag="$TAG" --model-step=$STEPS --output-tag="$TAG" \
        --num-iterations=40 --mixture="gsm8k:4,tinygsm:0.5,smoltalk:1" --val-every=-1
fi
python -u -m scripts.evaluate --model="sft:$TAG" --output="$OUT/${TAG}_sft.json"

echo "=== 3. RL"
if compgen -G "$RL/meta_*.json" > /dev/null; then
    echo "already done, skipping"
else
    python -m scripts.prepare_data --rl --num-workers 8 # does nothing if the problems are already built
    python -u -m scripts.chat_rl --source=sft --model-tag="$TAG" --model-step=40 --output-tag="$TAG" \
        --math-tokens=2e7 --code-tokens=0 --save-every=1000000
fi
python -u -m scripts.evaluate --model="rl:$TAG" --output="$OUT/${TAG}_rl.json" --save-outputs="$OUT/${TAG}_rl_outputs.jsonl"
echo "DONE: $OUT/${TAG}_rl.json"
