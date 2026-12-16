#!/bin/bash
#SBATCH --job-name=nanochat_rl_code_focus
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# RL-only job: reuses sft:d14_code (no pretraining, no SFT). RL itself is the fixed pipeline (scripts/chat_rl.py and
# nanochat/rl.py are NOT modified); we only use the allowed levers: math/code token budgets, and checkpoint selection.
#
#   Phase 1: evaluate the intermediate checkpoints of the previous RL run (rl:d14_code, 1e7 math + 3e7 code).
#   Phase 2: new RL variants, each under its own tag so rl:d14_code is not overwritten:
#     d14_code_m2c1: 2e7 math + 1e7 code  (math-heavy: math RL helped gsm8k, code RL hurt python_math)  ~55 min
#     d14_code_m1c1: 1e7 math + 1e7 code  (shorter run, less drift from SFT)                            ~35 min
#   Every saved step (every 100 + final) of each run is evaluated on the full validation suite (~30 s each).
#   Budget: SFT checkpoint is at 92.3% of B; 3e7 RL tokens ~ 5.3e16 FLOPs (+1.8%), well within B.
#
# Override with e.g.  VARIANTS="d14_code_m3c0:3e7:0" sbatch train_rl_code_focus.slurm   (tag:math:code, space-separated)
set -e
cd /home/nstaehel/CS-433-standard-project2/
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
SFT_TAG="${SFT_TAG:-d14_code}"
SFT_STEP="${SFT_STEP:-}"                       # empty = last SFT step (150)
VARIANTS="${VARIANTS:-d14_code_m2c1:2e7:1e7 d14_code_m1c1:1e7:1e7}"
OLD_RL_TAGS="${OLD_RL_TAGS:-d14_code}"         # previous RL runs whose intermediate checkpoints we (re)evaluate
mkdir -p results logs

source .venv/bin/activate
LAUNCH="torchrun --standalone --nproc_per_node=4 -m"

# evaluate every saved step of chatrl_checkpoints/<tag> (skips steps already evaluated)
eval_all_steps() {
    local tag=$1
    for meta in "$NANOCHAT_BASE_DIR"/chatrl_checkpoints/$tag/meta_*.json; do
        local step=$(basename "$meta" .json | sed 's/meta_0*//')
        local out=results/rl_${tag}_s${step}.json
        [ -f "$out" ] && continue
        $LAUNCH scripts.evaluate -- --model rl:$tag:$step --output $out --save-outputs results/rl_${tag}_s${step}_outputs.jsonl
    done
}

# Phase 1: checkpoint selection on the previous run
for tag in $OLD_RL_TAGS; do eval_all_steps $tag; done

# Phase 2: new RL variants from the SFT checkpoint
for v in $VARIANTS; do
    IFS=: read -r tag math code <<< "$v"
    $LAUNCH scripts.chat_rl -- --model-tag $SFT_TAG ${SFT_STEP:+--model-step $SFT_STEP} \
        --output-tag $tag --math-tokens $math --code-tokens $code --save-every 100
    eval_all_steps $tag
done

# Summary table of every RL checkpoint evaluated so far (plus the SFT reference)
python - <<'EOF'
import glob, json, re
rows = []
for f in ["results/sft_d14_code.json"] + glob.glob("results/rl_*_s*.json"):
    try: d = json.load(open(f))
    except Exception: continue
    s, sub = d["summary"], d["summary"]["subsets"]
    rows.append((d["model"], 100 * s["final_score"], *(100 * sub[k]["accuracy"] for k in
                 ["code/mbpp_easy", "code/python_math", "math/arithmetic", "math/gsm8k_easy"]),
                 100 * d["budget"]["fraction_of_budget"]))
key = lambda r: (r[0].rsplit(":", 1)[0], int(r[0].rsplit(":", 1)[1]) if r[0].count(":") > 1 else -1)
print(f"{'model':32s} {'FINAL':>6s} {'mbpp':>6s} {'pymath':>6s} {'arith':>6s} {'gsm8k':>6s} {'%B':>6s}")
for r in sorted(rows, key=key):
    print(f"{r[0]:32s} " + " ".join(f"{x:6.2f}" for x in r[1:]))
best = max(rows, key=lambda r: r[1])
print(f"\nBest on validation: {best[0]} ({best[1]:.2f}). Package it with:\n"
      f"  python -m scripts.make_submission --model {best[0]} --runner runs/code_focus.sh --out submission_code_focus")
EOF
