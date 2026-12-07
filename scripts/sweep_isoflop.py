"""
Iso-FLOP sweep: for each pretraining budget C, train several model depths so that every run spends exactly C FLOPs on
pretraining (smaller model -> more tokens), then run the same SFT recipe and the official evaluation on each one.

    python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --dry-run      # the plan, nothing runs
    python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json                # run every point (skips done ones)
    python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --index 3      # only run #3 (SLURM arrays)
    python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --budgets 1e17 --depths 8,10
    python -m scripts.sweep_isoflop --config configs/sweeps/isoflop_v1.json --collect      # only rebuild summary.csv
    NPROC=4 python -m scripts.sweep_isoflop --config ...                                   # each stage on 4 GPUs (torchrun)

Pipeline of one point (budget C, depth d), all with the repository's own scripts, nothing fixed is modified:
    base_train --depth d --num-iterations <steps so that C_pretrain = C> --batch-size <base_train's default for d>
    chat_sft   (the same mixture and batch size for every point, so SFT steps are identical)
    evaluate   --model sft:<tag> --output ...   (the official solver, the full validation suite)

The budget C of a point is its PRETRAINING compute (C_pretrain): that is what a scaling law is fitted on. The SFT
compute of every point is reported next to it (it is the same number of tokens for every depth).

Results: sweeps/<name>/<tag>.json per point (plan, val bpb of the base model, scores, compute ledger) and
sweeps/<name>/summary.csv, one row per finished point. Logs: sweeps/<name>/logs/<tag>.log. Every stage is skipped if
its output already exists, so the script can be re-run after a crash or a SLURM time limit.
"""

import os
import sys
import csv
import json
import time
import argparse
import subprocess

from scripts.plan_budget import build_model, scaling_params, default_batch_size, MODEL_DEFAULTS, SFT_BATCH_SIZE
from nanochat.compute import TOTAL_BUDGET_FLOPS
from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step

MIN_STEPS = 200 # below this the LR schedule (40 warmup steps, 65% warmdown) dominates: flagged in the plan


def budget_key(c):
    """1e17 -> '1e17', 3e17 -> '3e17' (used in tags and file names)."""
    mantissa, exponent = f"{float(c):e}".split("e")
    mantissa = f"{float(mantissa):g}".replace(".", "p")
    return f"{mantissa}e{int(exponent)}"


def plan_point(cfg, budget, depth, nproc):
    """Everything about one (budget, depth) point that can be computed before training: flags and exact FLOPs."""
    spec = {**MODEL_DEFAULTS, **cfg.get("model", {}), "depth": depth}
    model = build_model(spec)
    seq_len = spec["max_seq_len"]
    flops_per_token = model.estimate_flops()
    # base_train's own default for this depth, passed explicitly; a fixed "batch_size" in the config overrides it
    # (only meant for tiny smoke tests: the real sweep keeps the default rule of base_train)
    batch = cfg.get("batch_size") or default_batch_size(model, spec)
    steps = max(1, round(budget / (flops_per_token * batch * seq_len)))
    tokens = steps * batch * seq_len
    n = scaling_params(model)
    device_batch = min(cfg.get("device_batch_size", 32), max(1, batch // nproc))
    sft_batch = cfg.get("sft", {}).get("batch_size", SFT_BATCH_SIZE)
    tag = f"{cfg['name']}_{budget_key(budget)}_d{depth}"
    return {
        "tag": tag, "sweep": cfg["name"], "budget": float(budget), "depth": depth, "width": model.config.n_embd,
        "scaling_params": n, "flops_per_token": flops_per_token,
        "batch_size": batch, "device_batch_size": device_batch, "max_seq_len": seq_len, "steps": steps,
        "tokens": tokens, "tokens_per_param": tokens / n, "c_pretrain": flops_per_token * tokens,
        "sft_batch_size": sft_batch, "sft_device_batch_size": min(device_batch, max(1, sft_batch // nproc)),
        "spec": spec,
    }


def expand(cfg, nproc, budgets=None, depths=None):
    points = []
    for b, ds in cfg["grid"].items():
        if budgets and float(b) not in budgets:
            continue
        for d in ds:
            if depths and d not in depths:
                continue
            points.append(plan_point(cfg, float(b), int(d), nproc))
    points.sort(key=lambda p: (p["budget"], p["depth"])) # cheapest first
    return points


def commands(cfg, p, out_dir, nproc):
    if nproc > 1:
        launch = ["torchrun", "--standalone", f"--nproc_per_node={nproc}", "-m"]
        sep = ["--"]
    else:
        launch, sep = [sys.executable, "-m"], []
    spec = p["spec"]
    arch = [f"--depth={p['depth']}", f"--max-seq-len={spec['max_seq_len']}", f"--window-pattern={spec['window_pattern']}"]
    arch += [f"--{k.replace('_', '-')}={spec[k]}" for k in ("aspect_ratio", "head_dim") if spec[k] != MODEL_DEFAULTS[k]]
    base = launch + ["scripts.base_train"] + sep + arch + [
        f"--mixture={cfg['pretrain_mixture']}", f"--num-iterations={p['steps']}", f"--batch-size={p['batch_size']}",
        f"--device-batch-size={p['device_batch_size']}", f"--eval-every={max(50, p['steps'] // 4)}",
        "--sample-every=-1", f"--model-tag={p['tag']}"]
    sft = launch + ["scripts.chat_sft"] + sep + [
        f"--model-tag={p['tag']}", f"--mixture={cfg['sft']['mixture']}", f"--batch-size={p['sft_batch_size']}",
        f"--device-batch-size={p['sft_device_batch_size']}", "--val-every=-1"]
    ev = launch + ["scripts.evaluate"] + sep + [
        "--model", f"sft:{p['tag']}", "--output", os.path.join(out_dir, "eval", f"{p['tag']}.json")]
    return {"base_train": base, "chat_sft": sft, "evaluate": ev}


def run_logged(cmd, log_path):
    """Run a command, streaming its output to the terminal and to the log file."""
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}), see {log_path}: {' '.join(cmd)}")


def last_meta(source, tag):
    d = checkpoint_dir_of(source, tag)
    if not os.path.isdir(d):
        return None
    try:
        step = find_last_step(d)
    except FileNotFoundError:
        return None
    path = os.path.join(d, f"meta_{step:06d}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def run_point(cfg, p, out_dir, nproc):
    cmds = commands(cfg, p, out_dir, nproc)
    log_path = os.path.join(out_dir, "logs", f"{p['tag']}.log")
    eval_path = os.path.join(out_dir, "eval", f"{p['tag']}.json")
    times = {}

    base_meta = last_meta("base", p["tag"])
    if base_meta is None or base_meta.get("step") != p["steps"]:
        print(f"[sweep] {p['tag']}: pretraining ({p['steps']} steps, {p['c_pretrain']:.3e} FLOPs)", flush=True)
        t0 = time.time()
        run_logged(cmds["base_train"], log_path)
        times["base_train_s"] = time.time() - t0
        base_meta = last_meta("base", p["tag"])
    else:
        print(f"[sweep] {p['tag']}: pretraining already done, skipped", flush=True)

    sft_meta = last_meta("sft", p["tag"])
    if sft_meta is None:
        print(f"[sweep] {p['tag']}: SFT", flush=True)
        t0 = time.time()
        run_logged(cmds["chat_sft"], log_path)
        times["chat_sft_s"] = time.time() - t0
        sft_meta = last_meta("sft", p["tag"])
    else:
        print(f"[sweep] {p['tag']}: SFT already done, skipped", flush=True)

    if not os.path.exists(eval_path):
        print(f"[sweep] {p['tag']}: evaluation", flush=True)
        t0 = time.time()
        run_logged(cmds["evaluate"], log_path)
        times["evaluate_s"] = time.time() - t0
    else:
        print(f"[sweep] {p['tag']}: evaluation already done, skipped", flush=True)
    with open(eval_path, "r", encoding="utf-8") as f:
        ev = json.load(f)

    result_path = os.path.join(out_dir, f"{p['tag']}.json")
    old = {}
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            old = json.load(f)
    result = {
        "plan": {k: v for k, v in p.items() if k != "spec"},
        "model_spec": p["spec"],
        "config": {k: cfg[k] for k in ("data_config", "pretrain_mixture", "sft") if k in cfg},
        "base": {"val_bpb": base_meta.get("val_bpb"), "min_val_bpb": base_meta.get("loop_state", {}).get("min_val_bpb"),
                 "train_time_min": base_meta.get("loop_state", {}).get("total_training_time", 0) / 60,
                 "mixture": base_meta.get("mixture")},
        "sft": {"steps": sft_meta.get("step") if sft_meta else None},
        "eval": ev["summary"],
        "budget_report": ev["budget"],
        "wall_time_s": {**old.get("wall_time_s", {}), **times},
        "nproc": nproc,
        "git_commit": git_commit(),
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[sweep] {p['tag']}: wrote {result_path}", flush=True)


def find_number(d, *keys):
    """Walk nested dict keys, returning None when something is missing."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def collect(out_dir):
    rows = []
    for name in sorted(os.listdir(out_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(out_dir, name), "r", encoding="utf-8") as f:
            r = json.load(f)
        if "plan" not in r or "eval" not in r: # not a sweep point (scaling_fit.json of scripts/fit_scaling.py)
            continue
        p, ev = r["plan"], r["eval"]
        row = {k: p[k] for k in ("tag", "budget", "depth", "width", "scaling_params", "tokens", "tokens_per_param",
                                 "steps", "batch_size", "c_pretrain")}
        row["val_bpb"] = r["base"]["val_bpb"]
        row["min_val_bpb"] = r["base"]["min_val_bpb"]
        row["final_score"] = ev.get("final_score") # all accuracies in [0, 1], as in the evaluation json
        for fam in ("math", "code"):
            row[f"family_{fam}"] = find_number(ev, "families", fam)
        for sub, val in (ev.get("subsets") or {}).items():
            row[sub.replace("/", "_")] = val["accuracy"]
        row["c_pretrain_ledger"] = find_number(r, "budget_report", "pretrain_flops")
        row["c_sft"] = find_number(r, "budget_report", "sft_flops")
        row["c_total"] = find_number(r, "budget_report", "total_flops")
        row["sft_steps"] = r["sft"]["steps"]
        rows.append(row)
    if not rows:
        print(f"[sweep] no finished points in {out_dir} yet")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = os.path.join(out_dir, "summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[sweep] {len(rows)} finished points -> {path}")


def print_plan(points, cfg, out_dir, nproc):
    print(f"Sweep '{cfg['name']}': {len(points)} points, pretraining mixture {cfg['pretrain_mixture']}, "
          f"SFT '{cfg['sft']['mixture']}' (batch {cfg['sft'].get('batch_size', SFT_BATCH_SIZE)})")
    print(f"{'#':>3} {'tag':28s} {'depth':>5} {'width':>5} {'params':>8} {'batch':>5} {'steps':>6} {'tokens':>9} "
          f"{'tok/param':>9} {'C_pretrain':>10} {'%B':>6} {'A100 h':>6} {'done':>5}")
    total = 0.0
    for i, p in enumerate(points):
        done = os.path.exists(os.path.join(out_dir, f"{p['tag']}.json"))
        flag = "  <- few steps" if p["steps"] < MIN_STEPS else ""
        hours = p["c_pretrain"] / 1.72e14 / 3600 # baseline A100 throughput; small models run slower than this
        total += p["c_pretrain"]
        print(f"{i:>3} {p['tag']:28s} {p['depth']:>5} {p['width']:>5} {p['scaling_params'] / 1e6:>7.1f}M {p['batch_size']:>5} "
              f"{p['steps']:>6} {p['tokens']:>9.3g} {p['tokens_per_param']:>9.1f} {p['c_pretrain']:>10.3e} "
              f"{100 * p['c_pretrain'] / TOTAL_BUDGET_FLOPS:>5.1f}% {hours:>6.2f} {'yes' if done else '':>5}{flag}")
    print(f"Total pretraining compute: {total:.3e} FLOPs (~{total / 1.72e14 / 3600:.1f} A100-hours at the baseline's "
          f"throughput, more for small models; + SFT and evaluation per point)")
    if points:
        print("\nCommands of the first point:")
        for stage, cmd in commands(cfg, points[0], out_dir, nproc).items():
            print(f"  {stage:10s} {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser(description="Iso-FLOP sweep: model size vs. pretraining tokens at fixed budgets")
    parser.add_argument("--config", type=str, required=True, help="sweep config (json), see configs/sweeps/")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the commands, run nothing")
    parser.add_argument("--index", type=int, default=None, help="run only this point of the plan (e.g. $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--budgets", type=str, default=None, help="only these budgets, e.g. 1e17,3e17")
    parser.add_argument("--depths", type=str, default=None, help="only these depths, e.g. 8,10")
    parser.add_argument("--collect", action="store_true", help="only rebuild summary.csv from the finished points")
    parser.add_argument("--out-dir", type=str, default=None, help="where results go (default: sweeps/<name>)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    nproc = int(os.environ.get("NPROC", "1"))
    out_dir = args.out_dir or os.path.join("sweeps", cfg["name"])
    for sub in ("", "logs", "eval"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    if args.collect:
        collect(out_dir)
        return
    budgets = [float(b) for b in args.budgets.split(",")] if args.budgets else None
    depths = [int(d) for d in args.depths.split(",")] if args.depths else None
    points = expand(cfg, nproc, budgets, depths)
    if args.index is not None:
        if not 0 <= args.index < len(points):
            print(f"[sweep] index {args.index} out of range (0..{len(points) - 1}), nothing to do")
            return
        points = [points[args.index]]
    print_plan(points, cfg, out_dir, nproc)
    if args.dry_run:
        return

    failed = []
    for p in points:
        try:
            run_point(cfg, p, out_dir, nproc)
        except Exception as e: # keep going with the other points; the failed one is re-run next time
            print(f"[sweep] {p['tag']} FAILED: {e}", flush=True)
            failed.append(p["tag"])
    if args.index is None: # array tasks run in parallel: collect once afterwards with --collect
        collect(out_dir)
    if failed:
        print(f"[sweep] failed points: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
