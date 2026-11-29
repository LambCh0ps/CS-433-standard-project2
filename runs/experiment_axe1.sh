#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/work/cs-433/$USER/nanochat}"
NPROC="${NPROC:-1}"

cd /work/cs-433/$USER/CS-433-standard-project2
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"
    SEP="--"
else
    LAUNCH="python -m"
    SEP=""
fi

python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
python -m scripts.prepare_data --rl
python -m scripts.tok_train

$LAUNCH scripts.base_train $SEP \
    --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture="fineweb:0.65,finemath:0.35" \
    --num-iterations=4923 \
    --model-tag=d14_math --run=dummy

$LAUNCH scripts.chat_sft $SEP \
    --source=base --model-tag=d14_math --model-step=4923 --output-tag=d14_math \
    --num-iterations=40 --mixture="gsm8k:4,tinygsm:1,smoltalk:1" \
    --val-every=0 --run=dummy

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=d14_math --model-step=40 --output-tag=d14_math \
    --math-tokens=20000000 --code-tokens=0 --run=dummy

$LAUNCH scripts.evaluate $SEP \
    --model=rl:d14_math --output=results/axe1_math_eval.json --save-outputs=results/axe1_math_outputs.jsonl

python -m scripts.make_submission --model rl:d14_math --runner runs/experiment_axe1.sh --out submission_axe1/
