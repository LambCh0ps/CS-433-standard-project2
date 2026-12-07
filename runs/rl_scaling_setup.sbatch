#!/bin/bash
# =============================================================================
# Run once before runs/rl_scaling.sbatch (from the repository root; needs the data and tokenizer of the sweep):
#   1. builds the fixed RL problems (also needed by runs/d16_full.sbatch, for its last stage);
#   2. copies the SFT checkpoint of the d14_math lineage from the teammate's base directory (read only there);
#   3. checks that both base directories have the same tokenizer (otherwise the model would read garbage).
#   sbatch runs/rl_scaling_setup.sbatch
# =============================================================================
#SBATCH --job-name=rl_setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=sweeps/slurm/%x_%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic

set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
SOURCE_BASE_DIR="${SOURCE_BASE_DIR:-/work/cs-433/faconsta/nanochat}"
TAG=d14_math
STEP=000040
source .venv/bin/activate

echo "=== 1. RL problems"
python -m scripts.prepare_data --rl --num-workers 8

echo "=== 2. SFT checkpoint $TAG"
SRC="$SOURCE_BASE_DIR/chatsft_checkpoints/$TAG"
DST="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
for f in "$SRC/model_$STEP.pt" "$SRC/meta_$STEP.json" "$SOURCE_BASE_DIR/tokenizer/tokenizer.pkl"; do
    if [ ! -r "$f" ]; then
        echo "ERROR: cannot read $f (missing, or its owner has to give read access)"
        exit 1
    fi
done

echo "=== 3. Tokenizers"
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

# the checkpoint is put in place only once complete: rl_scaling.sbatch looks for the meta file
mkdir -p "$DST"
cp "$SRC/model_$STEP.pt" "$DST/model_$STEP.pt"
cp "$SRC/meta_$STEP.json" "$DST/meta_$STEP.json"
echo "SETUP OK: $DST"
