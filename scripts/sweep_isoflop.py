"""
Iso-FLOP sweep: at each pretraining budget, several depths that spend exactly that budget, then SFT and evaluation.

python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --dry-run
python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --index 3
python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --collect
"""

import os
import sys
import csv
import json
import argparse
import subprocess

from scripts.plan_budget import build_model, scaling_params, default_batch_size, MODEL_DEFAULTS
from nanochat.compute import TOTAL_BUDGET_FLOPS
from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step


def budget_key(c):
    """1e17 -> '1e17' (for tags)."""
    mantissa, exponent = f"{float(c):e}".split("e")
    return f"{float(mantissa):g}".replace(".", "p") + f"e{int(exponent)}"


def plan_points(cfg):
    points = []
    for budget, depths in cfg["grid"].items():
        for depth in depths:
            spec = {**MODEL_DEFAULTS, **cfg.get("model", {}), "depth": depth}
            model = build_model(spec)
            batch = cfg.get("batch_size") or default_batch_size(model, spec)
            steps = max(1, round(float(budget) / (model.estimate_flops() * batch * spec["max_seq_len"])))
            tokens = steps * batch * spec["max_seq_len"]
            points.append({
                "tag": f"{cfg['name']}_{budget_key(budget)}_d{depth}", "budget": float(budget), "depth": depth,
                "width": model.config.n_embd, "scaling_params": scaling_params(model),
                "flops_per_token": model.estimate_flops(), "batch_size": batch, "steps": steps, "tokens": tokens,
                "tokens_per_param": tokens / scaling_params(model), "c_pretrain": model.estimate_flops() * tokens,
                "spec": spec,
            })
    return sorted(points, key=lambda p: (p["budget"], p["depth"]))


def run_point(cfg, p, out_dir):
    spec, tag = p["spec"], p["tag"]
    device_batch = min(cfg.get("device_batch_size", 32), p["batch_size"])
    eval_path = os.path.join(out_dir, "eval", f"{tag}.json")
    arch = [f"--{k.replace('_', '-')}={spec[k]}" for k in ("depth", "aspect_ratio", "head_dim", "max_seq_len", "window_pattern")]
    for cmd in (
        ["scripts.base_train", *arch, f"--mixture={cfg['pretrain_mixture']}", f"--num-iterations={p['steps']}",
         f"--batch-size={p['batch_size']}", f"--device-batch-size={device_batch}",
         f"--eval-every={max(50, p['steps'] // 4)}", "--sample-every=-1", f"--model-tag={tag}"],
        ["scripts.chat_sft", f"--model-tag={tag}", f"--mixture={cfg['sft']['mixture']}",
         f"--batch-size={cfg['sft']['batch_size']}", f"--device-batch-size={device_batch}", "--val-every=-1"],
        ["scripts.evaluate", f"--model=sft:{tag}", f"--output={eval_path}"],
    ):
        subprocess.run([sys.executable, "-m", *cmd], check=True)

    def meta(source):
        d = checkpoint_dir_of(source, tag)
        with open(os.path.join(d, f"meta_{find_last_step(d):06d}.json"), "r", encoding="utf-8") as f:
            return json.load(f)
    base, sft = meta("base"), meta("sft")
    with open(eval_path, "r", encoding="utf-8") as f:
        ev = json.load(f)
    result = {
        "plan": {k: v for k, v in p.items() if k != "spec"}, "model_spec": spec,
        "config": {k: cfg[k] for k in ("data_config", "pretrain_mixture", "sft")},
        "base": {"val_bpb": base["val_bpb"], "min_val_bpb": base["loop_state"]["min_val_bpb"], "mixture": base["mixture"]},
        "sft": {"steps": sft["step"]},
        "eval": ev["summary"], "budget_report": ev["budget"],
    }
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def collect(out_dir):
    rows = []
    for name in sorted(os.listdir(out_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(out_dir, name), "r", encoding="utf-8") as f:
            r = json.load(f)
        if "plan" not in r: # scaling_fit.json
            continue
        row = {k: r["plan"][k] for k in ("tag", "budget", "depth", "width", "scaling_params", "tokens",
                                         "tokens_per_param", "steps", "batch_size", "c_pretrain")}
        row.update(val_bpb=r["base"]["val_bpb"], min_val_bpb=r["base"]["min_val_bpb"], final_score=r["eval"]["final_score"])
        row.update({sub.replace("/", "_"): v["accuracy"] for sub, v in r["eval"]["subsets"].items()})
        row.update(c_sft=r["budget_report"]["sft_flops"], sft_steps=r["sft"]["steps"])
        rows.append(row)
    path = os.path.join(out_dir, "summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} finished points -> {path}")


def main():
    parser = argparse.ArgumentParser(description="Iso-FLOP sweep: model size vs. pretraining tokens at fixed budgets")
    parser.add_argument("--config", required=True, help="sweep config (configs/sweeps/*.json)")
    parser.add_argument("--dry-run", action="store_true", help="print the points, run nothing")
    parser.add_argument("--index", type=int, default=None, help="run only this point (e.g. $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--collect", action="store_true", help="only write summary.csv of the finished points")
    parser.add_argument("--out-dir", default=None, help="default: sweeps/<name>")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = args.out_dir or os.path.join("sweeps", cfg["name"])
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    if args.collect:
        return collect(out_dir)

    points = plan_points(cfg)
    print(f"{'#':>3} {'tag':28s} {'depth':>5} {'params':>8} {'batch':>5} {'steps':>6} {'tokens':>9} {'tok/param':>9} {'%B':>6} done")
    for i, p in enumerate(points):
        done = os.path.exists(os.path.join(out_dir, f"{p['tag']}.json"))
        print(f"{i:>3} {p['tag']:28s} {p['depth']:>5} {p['scaling_params'] / 1e6:>7.1f}M {p['batch_size']:>5} {p['steps']:>6} "
              f"{p['tokens']:>9.3g} {p['tokens_per_param']:>9.1f} {100 * p['c_pretrain'] / TOTAL_BUDGET_FLOPS:>5.1f}% {'yes' if done else ''}")
    if args.dry_run:
        return
    for p in points if args.index is None else [points[args.index]]:
        if not os.path.exists(os.path.join(out_dir, f"{p['tag']}.json")):
            run_point(cfg, p, out_dir)


if __name__ == "__main__":
    main()
