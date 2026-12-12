"""
Pretraining steps of a recipe: SFT and RL get what the recipe asks for, pretraining gets the rest of the budget.

python -m scripts.allocate_budget --config configs/recipes/final.json
python -m scripts.allocate_budget --config configs/recipes/final.json --shell    # variables for a runner
"""

import sys
import json
import shlex
import argparse

from nanochat.compute import TOTAL_BUDGET_FLOPS
from scripts.plan_budget import MODEL_DEFAULTS, build_model, describe

RL_COST_PER_TOKEN = 1.42 # C_RL / (RL tokens x estimate_flops()), highest measured on our d14 runs
TARGET = 0.999 # fraction of B


def allocate(recipe):
    spec = {**MODEL_DEFAULTS, **recipe["model"]}
    model = build_model(spec)
    seq_len, per_token = spec["max_seq_len"], model.estimate_flops()
    pre, sft, rl = recipe["pretrain"], recipe["sft"], recipe["rl"]
    c_sft = per_token * sft["steps"] * sft["batch_size"] * seq_len
    c_rl = per_token * (rl["math_tokens"] + rl["code_tokens"]) * RL_COST_PER_TOKEN
    steps = int((TARGET * TOTAL_BUDGET_FLOPS - c_sft - c_rl) // (per_token * pre["batch_size"] * seq_len))
    assert steps > 0, "SFT and RL leave no budget for pretraining"
    c_pre = per_token * steps * pre["batch_size"] * seq_len
    return model, spec, steps, {"C_pretrain": c_pre, "C_SFT": c_sft, "C_RL": c_rl, "C_total": c_pre + c_sft + c_rl}


def main():
    parser = argparse.ArgumentParser(description="Give pretraining all the budget that the SFT and RL of a recipe leave")
    parser.add_argument("--config", required=True, help="the recipe (configs/recipes/*.json)")
    parser.add_argument("--shell", action="store_true", help="print only shell variables, for a runner")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        recipe = json.load(f)
    model, spec, steps, costs = allocate(recipe)

    if args.shell:
        pre, sft, rl = recipe["pretrain"], recipe["sft"], recipe["rl"]
        variables = {
            "DATA_CONFIG": recipe["data_config"], "DEPTH": spec["depth"],
            "PRETRAIN_MIXTURE": pre["mixture"], "PRETRAIN_STEPS": steps, "PRETRAIN_BATCH": pre["batch_size"],
            "SFT_MIXTURE": sft["mixture"], "SFT_STEPS": sft["steps"], "SFT_BATCH": sft["batch_size"],
            "RL_MATH_TOKENS": int(rl["math_tokens"]), "RL_CODE_TOKENS": int(rl["code_tokens"]),
        }
        sys.stdout.reconfigure(newline="\n")
        print("".join(f"{k}={shlex.quote(str(v))}\n" for k, v in variables.items()), end="")
        return
    print(describe(model))
    print(f"  pretraining steps: {steps}")
    for name, flops in costs.items():
        print(f"  {name:10s} {flops:10.3e} {100 * flops / TOTAL_BUDGET_FLOPS:7.2f}%")


if __name__ == "__main__":
    main()
