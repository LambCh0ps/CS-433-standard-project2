#!/bin/bash
# =============================================================================
# Rebuilds our submitted model from scratch. The recipe is configs/recipes/final.json; the pretraining steps are
# what its SFT and RL leave of the budget (scripts/allocate_budget.py).
#
#   NPROC=4 bash runs/experiment.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
TAG="${TAG:-d14_final}"
mkdir -p "$NANOCHAT_BASE_DIR" results

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

ALLOC="$(python -m scripts.allocate_budget --config configs/recipes/final.json --shell)"
eval "$ALLOC"
python -m scripts.allocate_budget --config configs/recipes/final.json

# Step 1: data
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --rl
# Step 2: tokenizer (fixed)
python -m scripts.tok_train
# Step 3: pretraining
$LAUNCH scripts.base_train $SEP --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" --num-iterations=$PRETRAIN_STEPS --batch-size=$PRETRAIN_BATCH \
    --sample-every=-1 --model-tag=$TAG
# Step 4: SFT
$LAUNCH scripts.chat_sft $SEP --model-tag=$TAG --mixture="$SFT_MIXTURE" \
    --num-iterations=$SFT_STEPS --batch-size=$SFT_BATCH --val-every=-1
$LAUNCH scripts.evaluate $SEP --model=sft:$TAG --output=results/${TAG}_sft.json
# Step 5: RL
$LAUNCH scripts.chat_rl $SEP --model-tag=$TAG --math-tokens=$RL_MATH_TOKENS --code-tokens=$RL_CODE_TOKENS
# Step 6: evaluation on the validation suite
$LAUNCH scripts.evaluate $SEP --model=rl:$TAG --output=results/${TAG}_rl.json
# Step 7: packaging
python -m scripts.make_submission --model rl:$TAG --runner runs/experiment.sh --data-card configs/data_card.json --out submission/
