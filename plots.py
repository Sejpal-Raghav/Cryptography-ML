"""
Results Visualization — PRNG Classification Paper
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ─────────────────────────────────────────
# LOAD RESULTS
# ─────────────────────────────────────────
with open("results/evaluation_results.json", "r") as f:
    data = json.load(f)

seq_lengths  = [256, 1024, 4096, 16384]
x_labels     = ["256", "1024", "4096", "16384"]
x            = np.arange(len(seq_lengths))

models       = ["XGBoost", "RandomForest"]
colors       = {"XGBoost": "#E8593C", "RandomForest": "#1D9E75"}
labels       = {"XGBoost": "XGBoost", "RandomForest": "Random Forest"}

# ─────────────────────────────────────────
# EXTRACT METRICS
# ─────────────────────────────────────────
def get_metric(model, metric):
    return [data[str(sl)][model][metric] for sl in seq_lengths]

xgb_auc  = get_metric("XGBoost",      "roc_auc")
rf_auc   = get_metric("RandomForest", "roc_auc")

xgb_f1   = get_metric("XGBoost",      "f1")
rf_f1    = get_metric("RandomForest", "f1")

xgb_tpr  = get_metric("XGBoost",      "tpr")
rf_tpr   = get_metric("RandomForest", "tpr")

xgb_fpr  = get_metric("XGBoost",      "fpr")
rf_fpr   = get_metric("RandomForest", "fpr")

# ─────────────────────────────────────────
# PLOT SETUP
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "ML-based PRNG Classification: Performance vs Sequence Length",
    fontsize=14, fontweight="bold", y=1.01
)

plt.rcParams.update({
    "font.family"  : "serif",
    "font.size"    : 11,
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
})

bar_width = 0.35

# ─────────────────────────────────────────
# PLOT 1 — ROC-AUC
# ─────────────────────────────────────────
ax1 = axes[0, 0]
ax1.plot(x_labels, xgb_auc, marker="o", linewidth=2,
         color=colors["XGBoost"],      label="XGBoost")
ax1.plot(x_labels, rf_auc,  marker="s", linewidth=2,
         color=colors["RandomForest"], label="Random Forest")
ax1.set_title("ROC-AUC vs Sequence Length", fontweight="bold")
ax1.set_xlabel("Sequence Length (bits)")
ax1.set_ylabel("ROC-AUC")
ax1.set_ylim(0.75, 1.02)
ax1.axhline(y=0.9, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax1.text(3.05, 0.902, "0.90 threshold", fontsize=8, color="gray")
ax1.legend(fontsize=9)
ax1.grid(axis="y", alpha=0.3)

# ─────────────────────────────────────────
# PLOT 2 — F1 Score
# ─────────────────────────────────────────
ax2 = axes[0, 1]
ax2.plot(x_labels, xgb_f1, marker="o", linewidth=2,
         color=colors["XGBoost"],      label="XGBoost")
ax2.plot(x_labels, rf_f1,  marker="s", linewidth=2,
         color=colors["RandomForest"], label="Random Forest")
ax2.set_title("F1 Score vs Sequence Length", fontweight="bold")
ax2.set_xlabel("Sequence Length (bits)")
ax2.set_ylabel("F1 Score")
ax2.set_ylim(0.70, 1.02)
ax2.legend(fontsize=9)
ax2.grid(axis="y", alpha=0.3)

# ─────────────────────────────────────────
# PLOT 3 — TPR (Detection Rate)
# ─────────────────────────────────────────
ax3 = axes[1, 0]
bar1 = ax3.bar(x - bar_width/2, xgb_tpr, bar_width,
               color=colors["XGBoost"],      label="XGBoost",       alpha=0.85)
bar2 = ax3.bar(x + bar_width/2, rf_tpr,  bar_width,
               color=colors["RandomForest"], label="Random Forest",  alpha=0.85)
ax3.set_title("TPR (Detection Rate) vs Sequence Length", fontweight="bold")
ax3.set_xlabel("Sequence Length (bits)")
ax3.set_ylabel("True Positive Rate")
ax3.set_xticks(x)
ax3.set_xticklabels(x_labels)
ax3.set_ylim(0, 1.15)
ax3.legend(fontsize=9)
ax3.grid(axis="y", alpha=0.3)

# Value labels on bars
for bar in bar1:
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.01,
             f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=7.5)
for bar in bar2:
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.01,
             f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=7.5)

# ─────────────────────────────────────────
# PLOT 4 — FPR (False Alarm Rate)
# ─────────────────────────────────────────
ax4 = axes[1, 1]
bar3 = ax4.bar(x - bar_width/2, xgb_fpr, bar_width,
               color=colors["XGBoost"],      label="XGBoost",       alpha=0.85)
bar4 = ax4.bar(x + bar_width/2, rf_fpr,  bar_width,
               color=colors["RandomForest"], label="Random Forest",  alpha=0.85)
ax4.set_title("FPR (False Alarm Rate) vs Sequence Length", fontweight="bold")
ax4.set_xlabel("Sequence Length (bits)")
ax4.set_ylabel("False Positive Rate")
ax4.set_xticks(x)
ax4.set_xticklabels(x_labels)
ax4.set_ylim(0, 1.15)
ax4.axhline(y=0.05, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
ax4.text(3.05, 0.07, "5% threshold", fontsize=8, color="red")
ax4.legend(fontsize=9)
ax4.grid(axis="y", alpha=0.3)

for bar in bar3:
    ax4.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.01,
             f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=7.5)
for bar in bar4:
    ax4.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.01,
             f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=7.5)

# ─────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────
plt.tight_layout()
plt.savefig("results/performance_plots.png", dpi=300, bbox_inches="tight")
plt.savefig("results/performance_plots.pdf", bbox_inches="tight")  # for IEEE paper
plt.show()
print("Saved: results/performance_plots.png")
print("Saved: results/performance_plots.pdf")