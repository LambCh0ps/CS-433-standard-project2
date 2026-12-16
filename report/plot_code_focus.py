"""
Figures for the code-focused section of the report (report/code_focus.tex), read from results/*.json.

    uv run --with matplotlib python report/plot_code_focus.py

Writes to report/figures/:
  code_rl.pdf   validation final score and code-family score along the three RL runs (Fig. code-rl)
  code_sft.pdf  validation scores of the 25-step SFT checkpoints (companion to Table code-sft)
plus a .png of each for quick viewing. Include the PDFs in LaTeX with
  \\includegraphics[width=\\columnwidth]{figures/code_rl.pdf}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "figures")

SFT_REF = "sft_d14_code"  # step 0 of every RL run: the SFT checkpoint, evaluated like the RL checkpoints (4 GPUs)
RL_RUNS = [  # (label, file prefix, checkpoint steps); colors are assigned in this fixed order
    ("RL-code ($10^7$ m + $3{\\cdot}10^7$ c)", "rl_d14_code_s", [100, 200, 300, 400, 500, 600, 700, 717]),
    ("RL-even ($10^7$ m + $10^7$ c)", "rl_d14_code_m1c1_s", [100, 200, 300, 400, 417]),
    ("RL-math ($2{\\cdot}10^7$ m + $10^7$ c)", "rl_d14_code_m2c1_s", [100, 200, 300, 400, 500, 600, 631]),
]
SFT_STEPS = [25, 50, 75, 100, 125, 150]
SELECTED = ("rl_d14_code_m2c1_s", 200)  # the checkpoint the report selects

COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (blue, orange, aqua), validated palette
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def scores(name):
    """Final score and family scores (in %) of one results/<name>.json."""
    with open(os.path.join(RESULTS, name + ".json")) as f:
        summary = json.load(f)["summary"]
    acc = {k.split("/")[1]: 100 * v["accuracy"] for k, v in summary["subsets"].items()}
    return {
        "final": 100 * summary["final_score"],
        "code": (acc["python_math"] + acc["mbpp_easy"]) / 2,
        "math": (acc["arithmetic"] + acc["gsm8k_easy"]) / 2,
        **acc,
    }


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=TEXT, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT2, labelsize=7, width=0.6, length=2.5)


def plot_rl():
    sft = scores(SFT_REF)
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True)  # one IEEE column
    for ax, key, ylabel in [(axes[0], "final", "final score"), (axes[1], "code", "code family")]:
        ax.axhline(sft[key], color=TEXT2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.text(755, sft[key], "SFT", color=TEXT2, fontsize=6.5, va="bottom", ha="right")
        for (label, prefix, steps), color in zip(RL_RUNS, COLORS):
            xs = [0] + steps
            ys = [sft[key]] + [scores(f"{prefix}{s}")[key] for s in steps]
            ax.plot(xs, ys, color=color, linewidth=1.6, marker="o", markersize=3.2,
                    markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)
            if key == "final" and prefix == SELECTED[0]:
                y = scores(f"{prefix}{SELECTED[1]}")[key]
                ax.annotate(f"selected: step {SELECTED[1]} ({y:.1f})", (SELECTED[1], y), xytext=(14, 0),
                            textcoords="offset points", fontsize=6.5, color=TEXT, va="center")
        style(ax, ylabel)
    axes[1].set_xlabel("RL step", color=TEXT, fontsize=8)
    axes[1].set_xlim(-10, 760)
    axes[1].legend(fontsize=6.5, frameon=False, loc="lower left", handlelength=1.6, labelcolor=TEXT)
    fig.tight_layout(h_pad=0.6)
    save(fig, "code_rl")


def plot_sft():
    rows = [scores(f"sft_d14_code_s{s}") for s in SFT_STEPS]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    series = [("final score", "final"), ("code family", "code"), ("math family", "math")]
    for (label, key), color in zip(series, COLORS):
        ys = [r[key] for r in rows]
        ax.plot(SFT_STEPS, ys, color=color, linewidth=1.6, marker="o", markersize=3.2,
                markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)
    style(ax, "validation score")
    ax.set_xlabel("SFT step", color=TEXT, fontsize=8)
    ax.set_xticks(SFT_STEPS)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.6, labelcolor=TEXT)
    fig.tight_layout()
    save(fig, "code_sft")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", os.path.join(OUT, name + ".{pdf,png}"))


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    plot_rl()
    plot_sft()
