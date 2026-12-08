"""
Split the compute budget over the stages of a recipe: SFT and RL get what the recipe asks for, pretraining gets the rest.

The recipe (configs/recipes/*.json) holds the choices: model size, mixtures, SFT steps, RL tokens. The number of
pretraining steps is never written by hand: it is the largest one that keeps

    C_pretrain + C_SFT + C_RL  <=  target x B        (B = 3e18 FLOPs, target = 0.999 by default)

so changing the SFT or the RL of the recipe automatically changes the pretraining. Costs use the FLOP formulas of the
training scripts. Pretraining and SFT are exact. RL is an estimate, because its cost depends on the lengths of the
sampled answers: RL_COST_PER_TOKEN is the highest ratio measured on our d14 runs (1.38-1.42), slightly above the
1.35 of plan_budget, which would go over the target.

Usage:
  python -m scripts.allocate_budget --config configs/recipes/final.json
  python -m scripts.allocate_budget --config configs/recipes/final.json --math-tokens 6e7 --code-tokens 2e7   # what if?
  python -m scripts.allocate_budget --config configs/recipes/final.json --fit sweeps/isoflop_v1/scaling_fit.json
      # also compares model sizes: each depth with this SFT and RL, and its val_bpb predicted by scripts/fit_scaling.py

In an experiment runner (two lines, so that `set -e` stops the script if the allocation fails):
  ALLOC="$(python -m scripts.allocate_budget --config configs/recipes/final.json --shell)"
  eval "$ALLOC"     # DATA_CONFIG DEPTH PRETRAIN_MIXTURE PRETRAIN_STEPS PRETRAIN_BATCH SFT_MIXTURE SFT_STEPS ...
"""

import sys
import json
import shlex
import argparse

from nanochat.compute import TOTAL_BUDGET_FLOPS, train_flops
from scripts.plan_budget import MODEL_DEFAULTS, build_model, default_batch_size, describe, scaling_params

RL_COST_PER_TOKEN = 1.42 # C_RL / (RL tokens x estimate_flops())
TARGET = 0.999           # fraction of B to spend; the +5% tolerance of the rules is not used

RECIPE_KEYS = { # section -> allowed keys, so that a typo is an error and not a silently ignored choice
    "model": set(MODEL_DEFAULTS) - {"vocab_size"},
    "pretrain": {"mixture", "batch_size"},
    "sft": {"mixture", "steps", "batch_size"},
    "rl": {"math_tokens", "code_tokens"},
}


def load_recipe(path):
    with open(path, "r", encoding="utf-8") as f:
        recipe = json.load(f)
    unknown = set(recipe) - set(RECIPE_KEYS) - {"comment", "data_config"}
    for section, allowed in RECIPE_KEYS.items():
        unknown |= {f"{section}.{k}" for k in set(recipe.setdefault(section, {})) - allowed}
    if unknown:
        raise SystemExit(f"[allocate] unknown keys in {path}: {', '.join(sorted(unknown))}")
    return recipe


def allocate(recipe, target=TARGET, rl_cost=RL_COST_PER_TOKEN, budget=TOTAL_BUDGET_FLOPS):
    """The steps, tokens and FLOPs of every stage. Exits if SFT and RL leave nothing for pretraining."""
    spec = {**MODEL_DEFAULTS, **recipe["model"]}
    model = build_model(spec)
    seq_len = model.config.sequence_len
    batch = int(recipe["pretrain"].get("batch_size") or default_batch_size(model, spec))
    sft_steps = int(recipe["sft"].get("steps", 0))
    sft_batch = int(recipe["sft"].get("batch_size") or batch) # chat_sft inherits the pretraining batch
    math_tokens = int(float(recipe["rl"].get("math_tokens", 0)))
    code_tokens = int(float(recipe["rl"].get("code_tokens", 0)))
    if min(batch, sft_batch) <= 0 or min(sft_steps, math_tokens, code_tokens) < 0:
        raise SystemExit("[allocate] batch sizes must be positive, SFT steps and RL tokens cannot be negative")

    c_sft = train_flops(model, sft_steps * sft_batch * seq_len)
    c_rl = train_flops(model, (math_tokens + code_tokens) * rl_cost)
    step_flops = train_flops(model, batch * seq_len)
    steps = int((target * budget - c_sft - c_rl) // step_flops)
    if steps < 1:
        raise SystemExit(f"[allocate] SFT ({c_sft / budget:.1%}) and RL ({c_rl / budget:.1%}) leave no budget for pretraining")
    c_pretrain = steps * step_flops
    return {"spec": spec, "model": model, "seq_len": seq_len, "budget": budget,
            "steps": steps, "batch": batch, "sft_steps": sft_steps, "sft_batch": sft_batch,
            "math_tokens": math_tokens, "code_tokens": code_tokens,
            "c_pretrain": c_pretrain, "c_sft": c_sft, "c_rl": c_rl, "total": c_pretrain + c_sft + c_rl}


def print_allocation(a):
    tokens = a["steps"] * a["batch"] * a["seq_len"]
    rows = [("C_pretrain", a["c_pretrain"], f"{a['steps']} steps x {a['batch']} x {a['seq_len']} = {tokens:.3g} tokens "
                                            f"({tokens / scaling_params(a['model']):.1f} tokens/param)"),
            ("C_SFT", a["c_sft"], f"{a['sft_steps']} steps x {a['sft_batch']} x {a['seq_len']} (less if the mixture runs out)"),
            ("C_RL", a["c_rl"], f"{a['math_tokens']:.3g} math + {a['code_tokens']:.3g} code tokens (estimate)"),
            ("C_total", a["total"], f"of B = {a['budget']:.1e}")]
    print(describe(a["model"]))
    for name, flops, what in rows:
        print(f"  {name:10s} {flops:10.3e} {100 * flops / a['budget']:7.2f}%   {what}")


def print_depths(recipe, fit_path, depths, **kwargs):
    from scripts.fit_scaling import predict
    with open(fit_path, "r", encoding="utf-8") as f:
        fit = json.load(f)["parametric"]
    if not fit:
        raise SystemExit(f"[allocate] no parametric fit in {fit_path}")
    print(f"\nModel sizes with this SFT and RL (val_bpb predicted by {fit_path}, for the sweep's mixture):")
    print(f"  {'depth':>5} {'params':>8} {'steps':>6} {'tokens':>9} {'SFT+RL':>7} {'pred bpb':>9}")
    for depth in depths:
        # the pretraining batch is the recipe's for every depth
        a = allocate({**recipe, "model": {**recipe["model"], "depth": depth}}, **kwargs)
        n, d = scaling_params(a["model"]), a["steps"] * a["batch"] * a["seq_len"]
        mark = "  <- recipe" if depth == recipe["model"].get("depth", MODEL_DEFAULTS["depth"]) else ""
        print(f"  {depth:5d} {n / 1e6:7.1f}M {a['steps']:6d} {d:9.2e} {(a['c_sft'] + a['c_rl']) / a['budget']:7.2%} "
              f"{predict(fit, n, d):9.4f}{mark}")


def print_shell(recipe, a):
    for section in ("pretrain", "sft"):
        if not recipe[section].get("mixture") and (section == "pretrain" or a["sft_steps"] > 0):
            raise SystemExit(f"[allocate] --shell needs a mixture in the {section} section of the recipe")
    if not recipe.get("data_config"):
        raise SystemExit("[allocate] --shell needs the data_config of the recipe")
    spec = a["spec"]
    variables = {
        "DATA_CONFIG": recipe["data_config"],
        "DEPTH": spec["depth"], "ASPECT_RATIO": spec["aspect_ratio"], "HEAD_DIM": spec["head_dim"],
        "MAX_SEQ_LEN": spec["max_seq_len"], "WINDOW_PATTERN": spec["window_pattern"],
        "PRETRAIN_MIXTURE": recipe["pretrain"]["mixture"], "PRETRAIN_STEPS": a["steps"], "PRETRAIN_BATCH": a["batch"],
        "SFT_MIXTURE": recipe["sft"].get("mixture", ""), "SFT_STEPS": a["sft_steps"], "SFT_BATCH": a["sft_batch"],
        "RL_MATH_TOKENS": a["math_tokens"], "RL_CODE_TOKENS": a["code_tokens"],
    }
    sys.stdout.reconfigure(newline="\n") # no carriage returns in the variables on Windows
    sys.stdout.write("".join(f"{k}={shlex.quote(str(v))}\n" for k, v in variables.items()))


def main():
    parser = argparse.ArgumentParser(description="Give pretraining all the budget that the SFT and RL of a recipe leave")
    parser.add_argument("--config", required=True, help="the recipe (configs/recipes/*.json)")
    parser.add_argument("--target", type=float, default=TARGET, help="fraction of B to spend (at most 1)")
    parser.add_argument("--rl-cost", type=float, default=RL_COST_PER_TOKEN, help="C_RL per RL token, in training FLOPs per token")
    parser.add_argument("--shell", action="store_true", help="print only shell variables, for an experiment runner")
    parser.add_argument("--fit", default=None, help="a scaling_fit.json of scripts/fit_scaling.py: also compare model sizes")
    parser.add_argument("--depths", default="10,12,14,16,18", help="model sizes to compare with --fit")
    # what-if overrides of the recipe
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--sft-steps", type=int, default=None)
    parser.add_argument("--math-tokens", type=float, default=None)
    parser.add_argument("--code-tokens", type=float, default=None)
    args = parser.parse_args()
    if not 0 < args.target <= 1:
        parser.error("--target must be in (0, 1]")

    recipe = load_recipe(args.config)
    for section, key, value in (("model", "depth", args.depth), ("sft", "steps", args.sft_steps),
                                ("rl", "math_tokens", args.math_tokens), ("rl", "code_tokens", args.code_tokens)):
        if value is not None:
            recipe[section][key] = value
    kwargs = {"target": args.target, "rl_cost": args.rl_cost}
    a = allocate(recipe, **kwargs)
    if args.shell:
        print_shell(recipe, a)
        return
    print_allocation(a)
    if args.fit:
        print_depths(recipe, args.fit, [int(d) for d in args.depths.split(",")], **kwargs)


if __name__ == "__main__":
    main()
