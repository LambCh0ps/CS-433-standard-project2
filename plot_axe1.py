import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)

# Clean academic publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ==========================================
# FIGURE 1: Progression Base -> SFT -> RL
# ==========================================
# Replace intermediate values if your eval logs report slightly different numbers
tasks = ["Arithmetic", "GSM8K-Easy", "Python-Math", "MBPP-Easy", "Overall (50/50)"]
base_scores = [11.50, 4.30, 19.68, 0.00, 8.87]
sft_scores  = [28.00, 14.20, 29.50, 0.00, 17.93]
rl_scores   = [45.00, 21.08, 37.00, 0.00, 25.77]

x = np.arange(len(tasks))
width = 0.26

fig, ax = plt.subplots(figsize=(6.8, 3.4))
rects1 = ax.bar(x - width, base_scores, width, label="Base (Pretrain d14_math)", color="#8da0cb", edgecolor="black", linewidth=0.5)
rects2 = ax.bar(x,         sft_scores,  width, label="+ SFT (40 steps)",          color="#fc8d62", edgecolor="black", linewidth=0.5)
rects3 = ax.bar(x + width, rl_scores,   width, label="+ GRPO RL (2e7 tokens)",    color="#66c2a5", edgecolor="black", linewidth=0.5)

ax.set_ylabel("Accuracy (%)")
ax.set_title("Axis 1 (d14_math): Impact of the Math Specialization Pipeline")
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.set_ylim(0, 52)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")

for rects in [rects1, rects2, rects3]:
    for rect in rects:
        h = rect.get_height()
        if h > 0:
            ax.annotate(f"{h:.1f}",
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5)

plt.tight_layout()
plt.savefig("figures/axe1_progression.pdf", bbox_inches="tight")
plt.savefig("figures/axe1_progression.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# FIGURE 2: FLOPs Budget Allocation
# ==========================================
fig, ax = plt.subplots(figsize=(6.5, 1.8))

# Total max budget = 3.00e18 FLOPs (100%)
pretrain_pct = 98.04
sft_pct      = 0.12
rl_pct       = 1.76
unused_pct   = 0.08

ax.barh(["FLOPs Budget\n(3.0e18 max)"], [pretrain_pct], color="#4c72b0", height=0.45, label=f"Pretrain ({pretrain_pct:.2f}%)")
ax.barh(["FLOPs Budget\n(3.0e18 max)"], [sft_pct], left=[pretrain_pct], color="#dd8452", height=0.45, label=f"SFT ({sft_pct:.2f}%)")
ax.barh(["FLOPs Budget\n(3.0e18 max)"], [rl_pct], left=[pretrain_pct + sft_pct], color="#55a868", height=0.45, label=f"GRPO RL ({rl_pct:.2f}%)")
ax.barh(["FLOPs Budget\n(3.0e18 max)"], [unused_pct], left=[pretrain_pct + sft_pct + rl_pct], color="#d9d9d9", height=0.45, label=f"Margin ({unused_pct:.2f}%)")

ax.set_xlim(0, 100.5)
ax.set_xlabel("Share of Maximum Allowed Budget (%)")
ax.set_title("Compute Budget Allocation — d14_math Lineage (99.92% Used)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False)

plt.tight_layout()
plt.savefig("figures/axe1_flops_budget.pdf", bbox_inches="tight")
plt.savefig("figures/axe1_flops_budget.png", dpi=300, bbox_inches="tight")
plt.close()

print("Figures successfully generated in figures/!")
