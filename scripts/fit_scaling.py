"""
Scaling laws of an iso-FLOP sweep (Chinchilla approaches 2 and 3), extrapolated to our pretraining budget.

python -m scripts.fit_scaling --config configs/sweeps/isoflop_v1.json
"""

import os
import math
import json
import glob
import argparse

import numpy as np
import torch

from scripts.plan_budget import build_model, scaling_params, MODEL_DEFAULTS
from nanochat.compute import TOTAL_BUDGET_FLOPS


def load_points(out_dir):
    points = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        if "plan" not in r: # scaling_fit.json
            continue
        p = r["plan"]
        points.append({"tag": p["tag"], "budget": float(p["budget"]), "depth": int(p["depth"]), "N": float(p["scaling_params"]),
                       "D": float(p["tokens"]), "C": float(p["c_pretrain"]), "L": float(r["base"]["val_bpb"])})
    return points


def depth_table(spec, depths):
    table = {}
    for d in depths:
        model = build_model({**spec, "depth": d})
        table[d] = {"N": float(scaling_params(model)), "flops_per_token": float(model.estimate_flops()), "width": model.config.n_embd}
    return table


# 1. Iso-FLOP parabolas

def isoflop_minima(points):
    minima = []
    for budget in sorted({p["budget"] for p in points}):
        pts = [p for p in points if p["budget"] == budget]
        x = np.log([p["N"] for p in pts])
        a, b, c = np.polyfit(x, [p["L"] for p in pts], 2)
        if len(pts) < 3 or a <= 0:
            continue
        x_opt = -b / (2 * a)
        q, r0 = np.polyfit(x, np.log([p["D"] for p in pts]), 1)
        n_opt, d_opt = math.exp(x_opt), math.exp(r0 + q * x_opt)
        minima.append({"budget": budget, "N_opt": n_opt, "D_opt": d_opt, "tokens_per_param_opt": d_opt / n_opt,
                       "L_opt": float(c - b * b / (4 * a)), "inside_sweep": bool(x.min() <= x_opt <= x.max())})
    return minima


def power_law(minima):
    if len(minima) < 2:
        return None
    lc = np.log([m["budget"] for m in minima])
    a, lk = np.polyfit(lc, np.log([m["N_opt"] for m in minima]), 1)
    b, lk2 = np.polyfit(lc, np.log([m["D_opt"] for m in minima]), 1)
    return {"N_exponent": float(a), "N_coef": float(math.exp(lk)), "D_exponent": float(b), "D_coef": float(math.exp(lk2))}


# 2. Parametric fit

def _log_pred(theta, lnN, lnD):
    """theta = (ln A, ln B, ln E, alpha, beta) -> ln L."""
    a, b, e, alpha, beta = theta.unbind(-1)
    terms = torch.stack([a[..., None] - alpha[..., None] * lnN, b[..., None] - beta[..., None] * lnD,
                         e[..., None].expand(*e.shape, lnN.shape[-1])], dim=-1)
    return torch.logsumexp(terms, dim=-1)


def _huber(r, delta):
    return torch.where(r.abs() <= delta, 0.5 * r * r, delta * (r.abs() - 0.5 * delta))


def fit_parametric(points, delta=1e-3, top_k=20, init=None):
    """L(N, D) = E + A / N^alpha + B / D^beta, Huber loss on log L, L-BFGS from several starts."""
    lnN = torch.tensor([math.log(p["N"]) for p in points], dtype=torch.float64)
    lnD = torch.tensor([math.log(p["D"]) for p in points], dtype=torch.float64)
    y = torch.tensor([math.log(p["L"]) for p in points], dtype=torch.float64)
    if init is None:
        grid = torch.cartesian_prod(*[torch.tensor(v, dtype=torch.float64) for v in (
            [0.0, 2.5, 5.0, 10.0, 15.0], [0.0, 2.5, 5.0, 10.0, 15.0], [-1.5, -1.0, -0.5, 0.0],
            [0.1, 0.25, 0.5, 1.0], [0.1, 0.25, 0.5, 1.0])])
        init = grid[torch.argsort(_huber(_log_pred(grid, lnN, lnD) - y, delta).sum(-1))[:top_k]]
    best = None
    for theta0 in init:
        theta = theta0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = _huber(_log_pred(theta, lnN, lnD) - y, delta).sum()
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except RuntimeError:
            continue
        with torch.no_grad():
            loss = float(_huber(_log_pred(theta, lnN, lnD) - y, delta).sum())
        if math.isfinite(loss) and (best is None or loss < best[0]):
            best = (loss, theta.detach().clone())
    if best is None:
        return None
    theta = best[1]
    a, b, e, alpha, beta = theta.tolist()
    with torch.no_grad():
        resid = (torch.exp(_log_pred(theta, lnN, lnD)) - torch.exp(y)).numpy()
    return {"A": math.exp(a), "B": math.exp(b), "E": math.exp(e), "alpha": alpha, "beta": beta,
            "rmse": float(np.sqrt(np.mean(resid ** 2))), "max_abs_error": float(np.abs(resid).max()), "theta": theta.tolist()}


def predict(fit, n, d):
    return fit["E"] + fit["A"] / n ** fit["alpha"] + fit["B"] / d ** fit["beta"]


def rank_depths(fit, table, c_pretrain):
    rows = []
    for d, t in table.items():
        tokens = c_pretrain / t["flops_per_token"]
        rows.append({"depth": d, "width": t["width"], "N": t["N"], "tokens": tokens, "tokens_per_param": tokens / t["N"],
                     "predicted_val_bpb": predict(fit, t["N"], tokens)})
    return rows


def bootstrap(points, fit, table, c_pretrain, n_boot, seed):
    """Share of resampled fits in which each depth is the best."""
    rng = np.random.default_rng(seed)
    start = torch.tensor([fit["theta"]], dtype=torch.float64)
    wins, n_ok = {d: 0 for d in table}, 0
    for _ in range(n_boot):
        sample = [points[i] for i in rng.integers(0, len(points), len(points))]
        if len({(p["budget"], p["depth"]) for p in sample}) < 6:
            continue
        f = fit_parametric(sample, init=start)
        if f is None:
            continue
        wins[min(rank_depths(f, table, c_pretrain), key=lambda r: r["predicted_val_bpb"])["depth"]] += 1
        n_ok += 1
    return {d: w / n_ok for d, w in wins.items()}


def plot(points, minima, pl, fit, table, c_pretrain, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot")
        return
    budgets = sorted({p["budget"] for p in points})
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(budgets) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    all_n = [t["N"] for t in table.values()] + [p["N"] for p in points]
    ns = np.exp(np.linspace(math.log(min(all_n) / 1.5), math.log(max(all_n) * 1.5), 300))
    fpt = np.polyfit(np.log([t["N"] for t in table.values()]), np.log([t["flops_per_token"] for t in table.values()]), 1)
    for color, budget in zip(colors, budgets + [c_pretrain]):
        pts = [p for p in points if p["budget"] == budget]
        ax1.scatter([p["N"] for p in pts], [p["L"] for p in pts], color=color, zorder=3)
        d = budget / np.exp(fpt[1] + fpt[0] * np.log(ns))
        ax1.plot(ns, predict(fit, ns, d), color=color, ls="--" if budget == c_pretrain else "-",
                 label=f"C = {budget:.2g}" + (" (target)" if budget == c_pretrain else ""))
    ax1.scatter([m["N_opt"] for m in minima], [m["L_opt"] for m in minima], marker="*", s=150, color="k", zorder=4)
    ax1.set(xscale="log", xlabel="scaling parameters N", ylabel="validation bits per byte",
            title="Iso-FLOP curves (points: sweep, lines: L(N, D) fit, *: parabola minima)")
    ax1.legend(fontsize=8)
    ax2.scatter([m["budget"] for m in minima], [m["N_opt"] for m in minima], color="k", label="iso-FLOP minima")
    if pl:
        cs = np.exp(np.linspace(math.log(min(budgets) / 2), math.log(c_pretrain * 2), 100))
        ax2.plot(cs, pl["N_coef"] * cs ** pl["N_exponent"], "k-", label=f"N_opt ~ C^{pl['N_exponent']:.2f}")
    for d, t in table.items():
        ax2.axhline(t["N"], color="0.85", lw=0.8, zorder=0)
        ax2.text(min(budgets) / 2, t["N"], f" d{d}", fontsize=7, va="bottom", color="0.4")
    ax2.set(xscale="log", yscale="log", xlabel="pretraining compute C (FLOPs)", ylabel="optimal N",
            title="Compute-optimal model size")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"plot -> {path}")


def main():
    parser = argparse.ArgumentParser(description="Fit scaling laws to an iso-FLOP sweep and extrapolate to the budget")
    parser.add_argument("--config", required=True, help="the sweep config (configs/sweeps/*.json)")
    parser.add_argument("--out-dir", default=None, help="default: sweeps/<name>")
    parser.add_argument("--reserve", type=float, default=0.02, help="fraction of B kept for SFT + RL")
    parser.add_argument("--depths", default="8,10,12,14,16,18,20", help="candidate depths at the target")
    parser.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = args.out_dir or os.path.join("sweeps", cfg["name"])
    points = load_points(out_dir)
    c_pretrain = TOTAL_BUDGET_FLOPS * (1 - args.reserve)
    table = depth_table({**MODEL_DEFAULTS, **cfg.get("model", {})}, [int(d) for d in args.depths.split(",")])
    print(f"{len(points)} points, target C_pretrain = {c_pretrain:.3e}")

    minima = isoflop_minima(points)
    print("\nIso-FLOP minima:")
    for m in minima:
        print(f"  C={m['budget']:.0e}: N_opt={m['N_opt'] / 1e6:6.1f}M  D_opt={m['D_opt']:.2e}  tok/param={m['tokens_per_param_opt']:5.1f}"
              f"  L_opt={m['L_opt']:.4f}" + ("" if m["inside_sweep"] else "  (outside the sweep's depths)"))
    pl = power_law(minima)
    if pl:
        n_t, d_t = pl["N_coef"] * c_pretrain ** pl["N_exponent"], pl["D_coef"] * c_pretrain ** pl["D_exponent"]
        print(f"  power law: N_opt ~ C^{pl['N_exponent']:.3f}, D_opt ~ C^{pl['D_exponent']:.3f} -> at target: "
              f"N_opt={n_t / 1e6:.1f}M, D_opt={d_t:.2e}, tok/param={d_t / n_t:.1f}")

    fit = fit_parametric(points)
    print(f"\nParametric fit: L = {fit['E']:.4f} + {fit['A']:.4g}/N^{fit['alpha']:.3f} + {fit['B']:.4g}/D^{fit['beta']:.3f}"
          f"   (rmse {fit['rmse']:.4f}, max error {fit['max_abs_error']:.4f} bpb)")
    ranked = rank_depths(fit, table, c_pretrain)
    boot = bootstrap(points, fit, table, c_pretrain, args.bootstrap, args.seed)
    best = min(ranked, key=lambda r: r["predicted_val_bpb"])
    print(f"\n  {'depth':>5} {'params':>8} {'tokens':>9} {'tok/param':>9} {'pred bpb':>9} {'boot best':>9}")
    for r in ranked:
        print(f"  {r['depth']:5d} {r['N'] / 1e6:7.1f}M {r['tokens']:9.2e} {r['tokens_per_param']:9.1f} "
              f"{r['predicted_val_bpb']:9.4f} {boot[r['depth']]:9.0%}" + ("  <- best" if r is best else ""))

    result = {"config": args.config, "c_pretrain": c_pretrain, "points": points, "isoflop_minima": minima,
              "power_law": pl, "parametric": fit, "depths_at_target": ranked, "bootstrap_best_share": boot}
    with open(os.path.join(out_dir, "scaling_fit.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot(points, minima, pl, fit, table, c_pretrain, os.path.join(out_dir, "scaling_fit.png"))


if __name__ == "__main__":
    main()
