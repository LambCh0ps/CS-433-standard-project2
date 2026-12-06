"""
Scaling-law fit of an iso-FLOP sweep (scripts/sweep_isoflop.py), extrapolated to the real pretraining budget.

Two standard estimates (Hoffmann et al. 2022, "Chinchilla"), both on the base model's validation bits per byte:

  1. Iso-FLOP parabolas ("approach 2"): at each sweep budget C, fit val_bpb as a parabola in ln N and take its
     minimum N_opt(C). A power law N_opt = k * C^a through those minima is then extrapolated to the target.
  2. Parametric loss ("approach 3"): fit L(N, D) = E + A / N^alpha + B / D^beta to every point (Huber loss on
     log L, L-BFGS from many starting points). At the target pretraining compute C_pretrain, each candidate depth
     gets D = C_pretrain / (FLOPs per token of that depth) and a predicted val_bpb; the best depth is the argmin.
     A bootstrap over the sweep points says how stable that choice is.

N is the scaling parameter count of base_train (transformer matrices + lm_head) and D the pretraining tokens.

Usage (after the sweep points have finished; reads sweeps/<name>/*.json directly, no --collect needed):
  python -m scripts.fit_scaling --config configs/sweeps/isoflop_v1.json
  python -m scripts.fit_scaling --config configs/sweeps/isoflop_v1.json --reserve 0.04 --depths 8,10,12,14,16,18
Output: sweeps/<name>/scaling_fit.json (+ scaling_fit.png if matplotlib is installed: uv sync --extra gpu --group dev)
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

METRICS = ("val_bpb", "min_val_bpb")


# -----------------------------------------------------------------------------
# Loading the sweep results

def load_points(out_dir, metric):
    points = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        if "plan" not in r or "base" not in r: # scaling_fit.json and other non-point files
            continue
        p = r["plan"]
        points.append({
            "tag": p["tag"], "budget": float(p["budget"]), "depth": int(p["depth"]),
            "N": float(p["scaling_params"]), "D": float(p["tokens"]), "C": float(p["c_pretrain"]),
            "flops_per_token": float(p["flops_per_token"]), "L": float(r["base"][metric]),
        })
    return points


def depth_table(spec, depths):
    """N and FLOPs per token of each candidate depth, with the sweep's model shape."""
    rows = {}
    for d in depths:
        model = build_model({**spec, "depth": d})
        rows[d] = {"N": float(scaling_params(model)), "flops_per_token": float(model.estimate_flops()),
                   "width": model.config.n_embd}
    return rows


# -----------------------------------------------------------------------------
# 1. Iso-FLOP parabolas

def isoflop_minima(points):
    """Per sweep budget: the minimum of a parabola fitted to L against ln N (needs >= 3 depths)."""
    out = []
    for budget in sorted({p["budget"] for p in points}):
        pts = sorted((p for p in points if p["budget"] == budget), key=lambda p: p["N"])
        row = {"budget": budget, "n_points": len(pts), "depths": [p["depth"] for p in pts]}
        if len(pts) < 3:
            row["status"] = "fewer than 3 points"
            out.append(row)
            continue
        x = np.log([p["N"] for p in pts])
        a, b, c = np.polyfit(x, [p["L"] for p in pts], 2)
        row["parabola"] = [float(a), float(b), float(c)]
        if a <= 0:
            row["status"] = "no minimum (curve is not convex)"
            out.append(row)
            continue
        x_opt = -b / (2 * a)
        # ln D is (almost exactly) linear in ln N at fixed compute: interpolate the optimal token count with it
        q, r0 = np.polyfit(x, np.log([p["D"] for p in pts]), 1)
        row.update({
            "N_opt": float(math.exp(x_opt)), "D_opt": float(math.exp(r0 + q * x_opt)),
            "L_opt": float(c - b * b / (4 * a)),
            "status": "ok" if x.min() <= x_opt <= x.max() else "minimum outside the sweep's depths (extrapolated)",
        })
        row["tokens_per_param_opt"] = row["D_opt"] / row["N_opt"]
        out.append(row)
    return out


def power_law(minima):
    """N_opt = k * C^a and D_opt = k' * C^b through the iso-FLOP minima."""
    good = [m for m in minima if "N_opt" in m]
    if len(good) < 2:
        return None
    lc = np.log([m["budget"] for m in good])
    a, lk = np.polyfit(lc, np.log([m["N_opt"] for m in good]), 1)
    b, lk2 = np.polyfit(lc, np.log([m["D_opt"] for m in good]), 1)
    return {"N_exponent": float(a), "N_coef": float(math.exp(lk)), "D_exponent": float(b), "D_coef": float(math.exp(lk2)),
            "budgets_used": [m["budget"] for m in good]}


def power_law_predict(pl, c):
    return pl["N_coef"] * c ** pl["N_exponent"], pl["D_coef"] * c ** pl["D_exponent"]


# -----------------------------------------------------------------------------
# 2. Parametric fit L(N, D) = E + A / N^alpha + B / D^beta

def _log_pred(theta, lnN, lnD):
    """theta = (ln A, ln B, ln E, alpha, beta) -> ln L, written as a log-sum-exp as in Chinchilla."""
    a, b, e, alpha, beta = theta.unbind(-1)
    terms = torch.stack([a[..., None] - alpha[..., None] * lnN, b[..., None] - beta[..., None] * lnD,
                         e[..., None].expand(*e.shape, lnN.shape[-1])], dim=-1)
    return torch.logsumexp(terms, dim=-1)


def _huber(r, delta):
    return torch.where(r.abs() <= delta, 0.5 * r * r, delta * (r.abs() - 0.5 * delta))


def fit_parametric(points, delta=1e-3, top_k=20, init=None):
    """Best (lowest Huber loss) fit over a grid of starting points; `init` restricts it to given starting points."""
    lnN = torch.tensor([math.log(p["N"]) for p in points], dtype=torch.float64)
    lnD = torch.tensor([math.log(p["D"]) for p in points], dtype=torch.float64)
    y = torch.tensor([math.log(p["L"]) for p in points], dtype=torch.float64)
    if init is None:
        grid = torch.cartesian_prod(*[torch.tensor(v, dtype=torch.float64) for v in (
            [0.0, 2.5, 5.0, 10.0, 15.0], [0.0, 2.5, 5.0, 10.0, 15.0], [-1.5, -1.0, -0.5, 0.0],
            [0.1, 0.25, 0.5, 1.0], [0.1, 0.25, 0.5, 1.0])])
        losses = _huber(_log_pred(grid, lnN, lnD) - y, delta).sum(-1)
        init = grid[torch.argsort(losses)[:top_k]]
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
    loss, theta = best
    a, b, e, alpha, beta = theta.tolist()
    with torch.no_grad():
        pred = torch.exp(_log_pred(theta, lnN, lnD))
    resid = (pred - torch.exp(y)).numpy()
    return {"A": math.exp(a), "B": math.exp(b), "E": math.exp(e), "alpha": alpha, "beta": beta,
            "huber_loss": loss, "rmse": float(np.sqrt(np.mean(resid ** 2))), "max_abs_error": float(np.abs(resid).max()),
            "theta": theta.tolist()}


def predict(fit, n, d):
    return fit["E"] + fit["A"] / n ** fit["alpha"] + fit["B"] / d ** fit["beta"]


def rank_depths(fit, table, c_pretrain):
    rows = []
    for d, t in table.items():
        tokens = c_pretrain / t["flops_per_token"]
        rows.append({"depth": d, "width": t["width"], "N": t["N"], "tokens": tokens, "tokens_per_param": tokens / t["N"],
                     "predicted_val_bpb": predict(fit, t["N"], tokens)})
    return sorted(rows, key=lambda r: r["depth"])


def continuous_optimum(fit, c_pretrain, table):
    """Optimal N on a fine log grid, with FLOPs per token interpolated between the candidate depths (ln-ln)."""
    ns = np.array([t["N"] for t in table.values()])
    fs = np.array([t["flops_per_token"] for t in table.values()])
    order = np.argsort(ns)
    ln_n, ln_f = np.log(ns[order]), np.log(fs[order])
    slope, icpt = np.polyfit(ln_n, ln_f, 1)
    grid = np.exp(np.linspace(ln_n.min() - 1.0, ln_n.max() + 1.0, 2000))
    d = c_pretrain / np.exp(icpt + slope * np.log(grid))
    l = fit["E"] + fit["A"] / grid ** fit["alpha"] + fit["B"] / d ** fit["beta"]
    i = int(np.argmin(l))
    return {"N_opt": float(grid[i]), "D_opt": float(d[i]), "tokens_per_param": float(d[i] / grid[i]),
            "predicted_val_bpb": float(l[i]), "at_grid_edge": i in (0, len(grid) - 1)}


def bootstrap(points, fit, table, c_pretrain, n_boot, seed):
    """Refit on resampled points (with replacement); count how often each depth is the predicted best."""
    rng = np.random.default_rng(seed)
    start = torch.tensor([fit["theta"]], dtype=torch.float64)
    wins, n_ok = {d: 0 for d in table}, 0
    for _ in range(n_boot):
        sample = [points[i] for i in rng.integers(0, len(points), len(points))]
        if len({(p["budget"], p["depth"]) for p in sample}) < 6: # too few distinct points for 5 parameters
            continue
        f = fit_parametric(sample, init=start)
        if f is None:
            continue
        ranked = rank_depths(f, table, c_pretrain)
        wins[min(ranked, key=lambda r: r["predicted_val_bpb"])["depth"]] += 1
        n_ok += 1
    return {"n_ok": n_ok, "best_depth_share": {d: w / n_ok for d, w in wins.items()} if n_ok else {}}


# -----------------------------------------------------------------------------
# Plot (optional)

def plot(points, minima, pl, fit, table, c_pretrain, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[fit] matplotlib not installed: no plot (uv sync --extra gpu --group dev)")
        return
    budgets = sorted({p["budget"] for p in points})
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(budgets) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    all_n = [t["N"] for t in table.values()] + [p["N"] for p in points]
    ns = np.exp(np.linspace(math.log(min(all_n) / 1.5), math.log(max(all_n) * 1.5), 300))
    fpt = np.polyfit(np.log([t["N"] for t in table.values()]), np.log([t["flops_per_token"] for t in table.values()]), 1)
    for color, budget in zip(colors, budgets + [c_pretrain]):
        pts = [p for p in points if p["budget"] == budget]
        label = f"C = {budget:.2g}" + (" (target)" if budget == c_pretrain else "")
        if pts:
            ax1.scatter([p["N"] for p in pts], [p["L"] for p in pts], color=color, zorder=3)
        if fit:
            d = budget / np.exp(fpt[1] + fpt[0] * np.log(ns))
            ax1.plot(ns, predict(fit, ns, d), color=color, ls="--" if budget == c_pretrain else "-", label=label)
    for m in minima:
        if "N_opt" in m:
            ax1.scatter([m["N_opt"]], [m["L_opt"]], marker="*", s=150, color="k", zorder=4)
    ax1.set_xscale("log")
    ax1.set_xlabel("scaling parameters N")
    ax1.set_ylabel("validation bits per byte")
    ax1.set_title("Iso-FLOP curves (points: sweep, lines: L(N, D) fit, *: parabola minima)")
    ax1.legend(fontsize=8)
    good = [m for m in minima if "N_opt" in m]
    if good:
        ax2.scatter([m["budget"] for m in good], [m["N_opt"] for m in good], color="k", label="iso-FLOP minima")
    if pl:
        cs = np.exp(np.linspace(math.log(min(budgets) / 2), math.log(c_pretrain * 2), 100))
        ax2.plot(cs, pl["N_coef"] * cs ** pl["N_exponent"], "k-", label=f"N_opt ~ C^{pl['N_exponent']:.2f}")
    if fit:
        opt = continuous_optimum(fit, c_pretrain, table)
        ax2.scatter([c_pretrain], [opt["N_opt"]], marker="*", s=200, color="C3", label="L(N, D) optimum at target", zorder=4)
    for d, t in table.items():
        ax2.axhline(t["N"], color="0.85", lw=0.8, zorder=0)
        ax2.text(min(budgets) / 2, t["N"], f" d{d}", fontsize=7, va="bottom", color="0.4")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("pretraining compute C (FLOPs)")
    ax2.set_ylabel("optimal N")
    ax2.set_title("Compute-optimal model size")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[fit] plot -> {path}")


# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fit scaling laws to an iso-FLOP sweep and extrapolate to the budget")
    parser.add_argument("--config", required=True, help="the sweep config (configs/sweeps/*.json)")
    parser.add_argument("--out-dir", default=None, help="sweep output directory (default: sweeps/<name>)")
    parser.add_argument("--metric", default="val_bpb", choices=METRICS)
    parser.add_argument("--budget", type=float, default=TOTAL_BUDGET_FLOPS, help="total budget (FLOPs)")
    parser.add_argument("--reserve", type=float, default=0.02,
                        help="fraction of the budget kept for SFT + RL (Felix's d14_math lineage: ~0.019)")
    parser.add_argument("--depths", default="8,10,12,14,16,18,20", help="candidate depths at the target")
    parser.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples (0 = none)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = args.out_dir or os.path.join("sweeps", cfg["name"])
    spec = {**MODEL_DEFAULTS, **cfg.get("model", {})}
    points = load_points(out_dir, args.metric)
    if not points:
        raise SystemExit(f"[fit] no finished sweep points in {out_dir}")
    c_pretrain = args.budget * (1 - args.reserve)
    table = depth_table(spec, [int(d) for d in args.depths.split(",")])

    print(f"[fit] {len(points)} points from {out_dir}, metric {args.metric}; "
          f"target C_pretrain = {c_pretrain:.3e} ({1 - args.reserve:.1%} of {args.budget:.0e})")

    # 1. iso-FLOP parabolas
    minima = isoflop_minima(points)
    print("\nIso-FLOP minima (parabola in ln N):")
    for m in minima:
        if "N_opt" in m:
            print(f"  C={m['budget']:.0e}: N_opt={m['N_opt'] / 1e6:6.1f}M  D_opt={m['D_opt']:.2e}  "
                  f"tok/param={m['tokens_per_param_opt']:5.1f}  L_opt={m['L_opt']:.4f}  [{m['status']}]")
        else:
            print(f"  C={m['budget']:.0e}: {m['status']} (depths {m['depths']})")
    pl = power_law(minima)
    pl_target = None
    if pl:
        n_t, d_t = power_law_predict(pl, c_pretrain)
        pl_target = {"N_opt": n_t, "D_opt": d_t, "tokens_per_param": d_t / n_t}
        print(f"  power law: N_opt ~ C^{pl['N_exponent']:.3f}, D_opt ~ C^{pl['D_exponent']:.3f} "
              f"(Chinchilla: ~0.5 each) -> at target: N_opt={n_t / 1e6:.1f}M, D_opt={d_t:.2e}, tok/param={d_t / n_t:.1f}")
        if len(pl["budgets_used"]) < 3:
            print("  (only 2 budgets: the exponent is not checked by any third point)")

    # 2. parametric fit
    fit = fit_parametric(points) if len(points) >= 6 else None
    ranked, cont, boot = None, None, None
    if fit is None:
        print("\n[fit] parametric L(N, D): needs >= 6 points")
    else:
        print(f"\nParametric fit: L = {fit['E']:.4f} + {fit['A']:.4g}/N^{fit['alpha']:.3f} + {fit['B']:.4g}/D^{fit['beta']:.3f}"
              f"   (rmse {fit['rmse']:.4f}, max error {fit['max_abs_error']:.4f} bpb)")
        if fit["alpha"] <= 0 or fit["beta"] <= 0:
            print("  WARNING: a non-positive exponent: the fit is not trustworthy, look at the iso-FLOP minima instead")
        ranked = rank_depths(fit, table, c_pretrain)
        best = min(ranked, key=lambda r: r["predicted_val_bpb"])
        cont = continuous_optimum(fit, c_pretrain, table)
        if args.bootstrap > 0:
            boot = bootstrap(points, fit, table, c_pretrain, args.bootstrap, args.seed)
        print(f"\nAt C_pretrain = {c_pretrain:.3e}:")
        print(f"  {'depth':>5} {'width':>5} {'params':>8} {'tokens':>9} {'tok/param':>9} {'pred bpb':>9}"
              + (f" {'boot best':>9}" if boot else ""))
        for r in ranked:
            share = f" {boot['best_depth_share'].get(r['depth'], 0):9.0%}" if boot and boot["n_ok"] else ""
            mark = "  <- best" if r is best else ""
            print(f"  {r['depth']:5d} {r['width']:5d} {r['N'] / 1e6:7.1f}M {r['tokens']:9.2e} "
                  f"{r['tokens_per_param']:9.1f} {r['predicted_val_bpb']:9.4f}{share}{mark}")
        print(f"  continuous optimum: N={cont['N_opt'] / 1e6:.1f}M, D={cont['D_opt']:.2e} ({cont['tokens_per_param']:.1f} tok/param)"
              + ("  [at the edge of the search range]" if cont["at_grid_edge"] else ""))
        if boot:
            print(f"  bootstrap: {boot['n_ok']}/{args.bootstrap} successful refits")
        spread = max(r["predicted_val_bpb"] for r in ranked if abs(r["depth"] - best["depth"]) <= 2) - best["predicted_val_bpb"]
        print(f"  neighbouring depths (+-2) are within {spread:.4f} bpb of the best: "
              + ("a flat optimum, choose on other grounds (speed, RL cost)" if spread < 0.01 else "a clear optimum"))

    result = {
        "config": args.config, "metric": args.metric, "budget": args.budget, "reserve": args.reserve,
        "c_pretrain": c_pretrain, "points": points, "isoflop_minima": minima, "power_law": pl,
        "power_law_at_target": pl_target, "parametric": fit, "depths_at_target": ranked,
        "continuous_optimum": cont, "bootstrap": boot,
        "model_spec": spec,
    }
    path = os.path.join(out_dir, "scaling_fit.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\n[fit] -> {path}")
    plot(points, minima, pl, fit, table, c_pretrain, os.path.join(out_dir, "scaling_fit.png"))


if __name__ == "__main__":
    main()
