#!/bin/bash
# =============================================================================
# Code-focused recipe (experiment runner). Rebuilds the model from scratch, end to end.
#
#   data: FineWeb + FineMath + quality-filtered CodeParrot (pretrain); TinyGSM + Magicoder + MBPP + GSM8K (SFT)
#   d14, 2.35B pretraining tokens (~14 tokens/param)  ->  SFT 150 steps  ->  RL (1e7 math + 3e7 code tokens)
#   Planned: C_total = 2.83e18 = 94.3% of B (python -m scripts.plan_budget --depth 14 --pretrain-tokens 2.35e9
#            --sft-steps 150 --sft-batch-size 512 --rl-math-tokens 1e7 --rl-code-tokens 3e7)
#
#   NPROC=4 bash runs/code_focus.sh
#   SKIP_PRETRAIN=1 NPROC=4 bash runs/code_focus.sh     # reuse base:$TAG, redo SFT + RL + eval
#   SKIP_RL=1 ...                                       # stop after SFT
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d14_code}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
SKIP_RL="${SKIP_RL:-}"
mkdir -p "$NANOCHAT_BASE_DIR" results

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# Step 1: data (no-op for sources that are already built and unchanged)
python -m scripts.prepare_data --config configs/data/code_focus.json --num-workers 8
python -m scripts.prepare_data --rl
# Step 2: tokenizer (fixed)
python -m scripts.tok_train
# Step 3: pretraining, d14, 4482 x 512 x 1024 = 2.35e9 tokens
$LAUNCH scripts.base_train $SEP \
    --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/code_focus.json \
    --num-iterations=4482 --batch-size=512 \
    --device-batch-size=16 --save-every=500 \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# Step 4: SFT, capped at 150 steps (planned compute)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="tinygsm:1,magicoder:1,mbpp:10,gsm8k:2,smoltalk:1" \
    --num-iterations=150 --batch-size=512 \
    --device-batch-size=16 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/sft_${TAG}.json --save-outputs results/sft_${TAG}_outputs.jsonl

FINAL=sft:$TAG
if [ -z "$SKIP_RL" ]; then
# Step 5: RL, code-heavy (TinyGSM + MBPP rewards), starts from sft:$TAG
$LAUNCH scripts.chat_rl $SEP --model-tag=$TAG --math-tokens 1e7 --code-tokens 3e7
$LAUNCH scripts.evaluate $SEP --model rl:$TAG --output results/rl_${TAG}.json --save-outputs results/rl_${TAG}_outputs.jsonl
FINAL=rl:$TAG
fi

# Step 6: packaging (pick the best of sft/rl on validation; edit FINAL if needed)
python -m scripts.make_submission --model $FINAL --runner runs/code_focus.sh --out submission_code_focus
