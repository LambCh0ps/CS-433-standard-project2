#!/bin/bash
# =============================================================================
# Does code data help? Two d14 models with the same SFT (now with MBPP) and the same RL, 1 GPU each.
#   sbatch runs/d14_code.sbatch              (both)
#   sbatch --array=0 runs/d14_code.sbatch    (only one of them)
#
#   index  tag        pretraining
#     0    d14_code   from scratch on the sweep's mixture: 50% fineweb, 30% finemath, 20% codeparrot
#     1    d14_mbpp   none: the finished d14_math of the branch felix (65% fineweb, 35% finemath), copied
#   1 against d14_math: the effect of MBPP in SFT.   0 against 1: the effect of code in pretraining.
#
# Each model is evaluated after SFT, and after two RL runs that both start from that SFT model:
#   rl_m4e7_c0     4e7 math tokens
#   rl_m4e7_c2e7   4e7 math + 2e7 code tokens
#
# Budget of index 0: 4813 pretraining steps, the result of scripts/allocate_budget.py for 40 SFT steps and 6e7 RL
# tokens (99.9% of B with the code RL, ~98.8% without). Index 1 starts from a model that was pretrained for longer and
# ends above B (101-102%): it is a comparison, not a candidate for the submission.
# SFT data: tinygsm:0.5 of the sweep's 200K documents = the 100K conversations of d14_math.
#
# Needs the data, tokenizer and RL problems of the earlier jobs (sweep and rl_scaling_setup). Resubmitting continues:
# finished stages are skipped, and pretraining resumes from its last checkpoint.
# Results: sweeps/d14_code/<tag>_{sft,rl_m4e7_c0,rl_m4e7_c2e7}.json
# =============================================================================
#SBATCH --job-name=d14_code
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=sweeps/slurm/%x_%A_%a.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
SOURCE_BASE_DIR="${SOURCE_BASE_DIR:-/work/cs-433/faconsta/nanochat}" # the teammate's, only read (index 1)
TAGS=(d14_code d14_mbpp)
PRETRAIN_STEPS=(4813 4923)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
STEPS=${PRETRAIN_STEPS[$SLURM_ARRAY_TASK_ID]}
STEP6=$(printf %06d "$STEPS")
SFT_MIXTURE="gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:1"
OUT=sweeps/d14_code
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
source .venv/bin/activate
mkdir -p "$OUT"
echo "=== $TAG"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 1. Pretraining"
if [ "$TAG" = d14_code ]; then
    # the optimizer state is the last file of a checkpoint to be written
    if [ -f "$BASE/optim_${STEP6}_rank0.pt" ]; then
        echo "already done, skipping"
    else
        RESUME=()
        LAST=$(ls "$BASE" 2>/dev/null | sed -n 's/^optim_\([0-9]*\)_rank0\.pt$/\1/p' | sort | tail -n 1 || true)
        if [ -n "$LAST" ]; then
            RESUME=(--resume-from-step=$((10#$LAST)))
            echo "resuming from step $LAST"
        fi
        python -u -m scripts.base_train --depth=14 --max-seq-len=1024 --window-pattern=L \
            --mixture="fineweb:0.5,finemath:0.3,codeparrot:0.2" --num-iterations="$STEPS" --batch-size=512 \
            --device-batch-size=32 --save-every=1000 --sample-every=-1 --model-tag="$TAG" ${RESUME[@]+"${RESUME[@]}"}
    fi
elif [ -f "$BASE/meta_$STEP6.json" ]; then
    echo "already copied, skipping"
else
    # rl_scaling_setup.sbatch already checked that both base directories have the same tokenizer
    SRC="$SOURCE_BASE_DIR/base_checkpoints/d14_math"
    FILES=("model_$STEP6.pt" "optim_${STEP6}_rank0.pt" "meta_$STEP6.json") # SFT starts from the optimizer state too
    for f in "${FILES[@]}"; do
        if [ ! -r "$SRC/$f" ]; then
            echo "ERROR: cannot read $SRC/$f (missing, or its owner has to give read access)"
            exit 1
        fi
    done
    mkdir -p "$BASE"
    for f in "${FILES[@]}"; do cp "$SRC/$f" "$BASE/$f"; done # the meta file last: it marks a complete copy
    echo "copied from $SRC"
fi

echo "=== 2. SFT"
if compgen -G "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG/meta_*.json" > /dev/null; then
    echo "already done, skipping"
else
    python -u -m scripts.chat_sft --source=base --model-tag="$TAG" --model-step="$STEPS" --output-tag="$TAG" \
        --num-iterations=40 --batch-size=512 --device-batch-size=32 --mixture="$SFT_MIXTURE" --val-every=-1
fi
echo "=== RESULT ${TAG}_sft"
python -u -m scripts.evaluate --model="sft:$TAG" --output="$OUT/${TAG}_sft.json" --save-outputs="$OUT/${TAG}_sft_outputs.jsonl"

echo "=== 3. RL"
for CODE in 0 2e7; do
    RL_TAG="${TAG}_rl_m4e7_c$CODE"
    # chat_rl cannot resume, so only the final checkpoint is saved (its presence means that RL is finished)
    if compgen -G "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG/meta_*.json" > /dev/null; then
        echo "$RL_TAG already done, skipping"
    else
        python -u -m scripts.chat_rl --source=sft --model-tag="$TAG" --model-step=40 --output-tag="$RL_TAG" \
            --math-tokens=4e7 --code-tokens="$CODE" --save-every=1000000
    fi
    echo "=== RESULT $RL_TAG"
    python -u -m scripts.evaluate --model="rl:$RL_TAG" --output="$OUT/$RL_TAG.json" --save-outputs="$OUT/${RL_TAG}_outputs.jsonl"
done
echo "ALL DONE: $TAG"
