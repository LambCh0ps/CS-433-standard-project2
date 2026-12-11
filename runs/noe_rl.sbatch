#!/bin/bash
# =============================================================================
# Math RL on Noé's SFT model (branch noe: code_focus pretraining + 150 SFT steps with Magicoder/TinyGSM/MBPP).
# His SFT does a lot for code (python_math 59%) but little for math (arithmetic 17%); 4e7 math RL took arithmetic from
# 9% to 62-77% on the d14_math models. Every point starts from the same SFT checkpoint, 1 GPU each:
#   sbatch runs/noe_rl.sbatch                (all points)
#   sbatch --array=0 runs/noe_rl.sbatch      (only some of them)
#
#   index  math tokens  code tokens   C_total (about, % of B; the SFT model is at 92.25%)
#     0       4e7           0            94.4
#     1       4e7          1e7           94.9
#     2       4e7          2e7           95.5
#     3       6e7           0            95.4
# All points stay under B, so each one is also a candidate for the submission as it is.
#
# Needs Noé's checkpoint and tokenizer in a folder we can read (SOURCE_BASE_DIR, same layout as a base directory),
# and the RL problems (built by runs/rl_scaling_setup.sbatch). His checkpoint is copied as the SFT tag noe_sft, so that
# it does not collide with our own d14_code. Resubmitting skips the RL runs that are done.
# Results: sweeps/noe_rl/<tag>.json (scores + ledger)
# =============================================================================
#SBATCH --job-name=noe_rl
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=sweeps/slurm/%x_%A_%a.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
SOURCE_BASE_DIR="${SOURCE_BASE_DIR:-/scratch/nstaehel/share}" # Noé's copy, only read
SOURCE_TAG=d14_code
STEP=150
PARENT=noe_sft
MATH=(4e7 4e7 4e7 6e7)
CODE=(0 1e7 2e7 0)
M=${MATH[$SLURM_ARRAY_TASK_ID]}
C=${CODE[$SLURM_ARRAY_TASK_ID]}
TAG="noe_rl_m${M}_c${C}"
OUT=sweeps/noe_rl
STEP6=$(printf %06d "$STEP")
SRC="$SOURCE_BASE_DIR/chatsft_checkpoints/$SOURCE_TAG"
DST="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$PARENT"
source .venv/bin/activate
mkdir -p "$OUT"
echo "=== $TAG: $M math + $C code RL tokens, from Noé's SFT model"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 1. Checkpoint"
if [ -f "$DST/meta_$STEP6.json" ]; then
    echo "already copied, skipping"
else
    for f in "$SRC/model_$STEP6.pt" "$SRC/meta_$STEP6.json" "$SOURCE_BASE_DIR/tokenizer/tokenizer.pkl"; do
        if [ ! -r "$f" ]; then
            echo "ERROR: cannot read $f (missing, or its owner has to give read access)"
            exit 1
        fi
    done
    # a model trained with another tokenizer would read garbage
    python - "$SOURCE_BASE_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" <<'PY'
import sys
from nanochat.tokenizer import RustBPETokenizer
a, b = (RustBPETokenizer.from_directory(d) for d in sys.argv[1:3])
def table(t):
    special = {t.encode_special(s): s for s in t.get_special_tokens()}
    return [special.get(i) or t.decode_single_token_bytes(i) for i in range(t.get_vocab_size())]
if table(a) != table(b):
    sys.exit("ERROR: the two tokenizers differ: this checkpoint cannot be used with this base directory")
print("same tokenizer")
PY
    # the array points start together: each copies under its own temporary name, then renames (atomic),
    # and the meta file comes last because its presence marks a complete copy
    mkdir -p "$DST"
    for f in "model_$STEP6.pt" "meta_$STEP6.json"; do
        cp "$SRC/$f" "$DST/$f.tmp.$SLURM_ARRAY_TASK_ID"
        mv -f "$DST/$f.tmp.$SLURM_ARRAY_TASK_ID" "$DST/$f"
    done
    echo "copied from $SRC"
fi

echo "=== 2. RL"
# chat_rl cannot resume, so only the final checkpoint is saved (its presence means that RL is finished)
if compgen -G "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$TAG/meta_*.json" > /dev/null; then
    echo "RL already done, skipping"
else
    python -u -m scripts.chat_rl --source=sft --model-tag="$PARENT" --model-step="$STEP" --output-tag="$TAG" \
        --math-tokens="$M" --code-tokens="$C" --save-every=1000000
fi
echo "=== RESULT $TAG"
python -u -m scripts.evaluate --model="rl:$TAG" --output="$OUT/$TAG.json" --save-outputs="$OUT/${TAG}_outputs.jsonl"
echo "DONE: $OUT/$TAG.json"
