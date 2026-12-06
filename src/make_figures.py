# notes to self: three separate PNGs, same colour per model everywhere, reads only the committed csv files
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(__file__)
EXT = os.path.join(HERE, "..", "results", "extension")
FIG = os.path.join(EXT, "figures")
os.makedirs(FIG, exist_ok=True)

runs = pd.read_csv(f"{EXT}/runs_10seed.csv")
base = pd.read_csv(f"{EXT}/baselines.csv")
summ = pd.read_csv(f"{EXT}/summary_ext.csv")

COL = {"gcn": "#3B5B92", "gat": "#D9622B", "rf": "#2A9D8F", "xgb": "#7A6C8F"}
NAME = {"gcn": "GCN", "gat": "GAT", "rf": "Random forest", "xgb": "XGBoost"}
INK, GRID, MUTED = "#1F2430", "#E6E8EE", "#6B7280"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})

def seed_vals(ds, m, col):
    df = runs if m in ("gcn", "gat") else base
    return df[(df.dataset == ds) & (df.model == m)].sort_values("seed")[col].to_numpy()

def dot_interval(ds, col, xlabel, title, subtitle, fname, better):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    order = ["gcn", "gat", "rf", "xgb"]
    rng = np.random.default_rng(1)
    for i, m in enumerate(order[::-1]):
        y = i
        r = summ[(summ.dataset == ds) & (summ.comparison == m) & (summ.kind == "model_mean")].iloc[0]
        v = seed_vals(ds, m, col)
        ax.scatter(v, y + rng.uniform(-0.13, 0.13, len(v)), s=16, color=COL[m], alpha=0.30, zorder=2, linewidths=0)
        ax.hlines(y, r.lo, r.hi, color=COL[m], lw=5, alpha=0.9, zorder=3, capstyle="round")
        ax.scatter(r.estimate, y, s=95, color="white", edgecolor=COL[m], linewidth=2.6, zorder=4)
        ax.text(r.estimate, y + 0.30, f"{r.estimate:.3f}", ha="center", va="bottom", fontsize=10,
                color=COL[m], fontweight="bold")
    ax.set_yticks(range(4)); ax.set_yticklabels([NAME[m] for m in order[::-1]], fontsize=12)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylim(-0.6, 3.7)
    fig.text(0.07, 0.955, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.07, 0.885, subtitle, fontsize=10, color=MUTED, ha="left", va="top")
    fig.text(0.07, 0.02, better, fontsize=9, color=MUTED, ha="left")
    leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK,
                  markeredgewidth=2, markersize=8, label="mean"),
           Line2D([0], [0], color=INK, lw=4, label="95% interval"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor=MUTED, alpha=0.5, markersize=5, label="single seed")]
    ax.legend(handles=leg, loc="lower right", frameon=False, fontsize=9, labelcolor=MUTED)
    fig.subplots_adjust(left=0.20, right=0.96, top=0.80, bottom=0.17)
    fig.savefig(f"{FIG}/{fname}"); plt.close(fig)

dot_interval("esol", "rmse", "Test RMSE (log mol/L)",
             "ESOL: GNNs clearly beat fingerprint baselines",
             "Scaffold split, 10 seeds per model, 95% bootstrap interval over seeds",
             "esol_rmse_intervals.png", "Lower is better")
dot_interval("bbbp", "auc", "Test ROC-AUC",
             "BBBP: fingerprints match or edge out the GNNs",
             "Scaffold split, 10 seeds per model, 95% bootstrap interval over seeds",
             "bbbp_auc_intervals.png", "Higher is better")

# paired differences, seed interval, zero marked
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
specs = [("esol", "RMSE difference (lower = first model better)", "ESOL"),
         ("bbbp", "ROC-AUC difference (higher = first model better)", "BBBP")]
for ax, (ds, xl, ttl) in zip(axes, specs):
    d = summ[(summ.dataset == ds) & (summ.kind == "paired_seed_diff")].reset_index(drop=True)
    for i, r in d[::-1].reset_index(drop=True).iterrows():
        a = r.comparison.split(" minus ")[0]
        clear = bool(r.excludes_zero)
        c = COL[a] if clear else "#9AA0AE"
        ax.hlines(i, r.lo, r.hi, color=c, lw=5, capstyle="round", zorder=3)
        ax.scatter(r.estimate, i, s=90, color="white", edgecolor=c, linewidth=2.6, zorder=4)
        ax.text(r.estimate, i + 0.22, f"{r.estimate:+.3f}", ha="center", fontsize=10, color=c, fontweight="bold")
    ax.axvline(0, color=INK, lw=1.4, zorder=1)
    labs = [f"{NAME[x.split(' minus ')[0]]} minus {NAME[x.split(' minus ')[1]]}" for x in d.comparison[::-1]]
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=11); ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(labs) - 0.2)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel(xl, labelpad=8, fontsize=10); ax.set_title(ttl, loc="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.04, 0.985, "Paired differences across seeds, with 95% interval", fontsize=14, fontweight="bold",
         color=INK, ha="left", va="top")
fig.text(0.04, 0.925, "Coloured = interval excludes zero (clear difference). Grey = it does not.", fontsize=10,
         color=MUTED, ha="left", va="top")
fig.subplots_adjust(left=0.17, right=0.97, top=0.76, bottom=0.17, wspace=0.75)
fig.savefig(f"{FIG}/paired_differences.png"); plt.close(fig)
print("saved:", sorted(os.listdir(FIG)))