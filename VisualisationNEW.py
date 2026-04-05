"""
Visualisation.py  (v2 — dynamic classifier list)
Reads lopocv_raw_results.csv and produces:
  summary_accuracy.png, summary_f1.png
  heatmap_<classifier>.png  (one per classifier)
  scatter_giver_taker.png

Usage:
  python Visualisation.py --results lopocv_raw_results.csv
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 130,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

CONDITIONS = ["Giver only", "Taker only", "Combined"]
COLORS     = {"Giver only": "#1D9E75", "Taker only": "#7F77DD", "Combined": "#D85A30"}


# ── 1. Bar summary ────────────────────────────────────────────────────────────
def plot_summary(df: pd.DataFrame, metric: str = "accuracy", save=None):
    classifiers = [c for c in df["classifier"].unique()]   # dynamic
    conditions  = [c for c in CONDITIONS if c in df["condition"].unique()]

    summary = (df.groupby(["condition", "classifier"])[metric]
                 .agg(["mean", "std"]).reset_index())

    x       = np.arange(len(classifiers))
    w       = 0.22
    offsets = np.linspace(-(len(conditions)-1)*w/2,
                           (len(conditions)-1)*w/2, len(conditions))

    fig, ax = plt.subplots(figsize=(max(8, len(classifiers)*1.6), 5))
    for offset, cond in zip(offsets, conditions):
        sub   = summary[summary["condition"] == cond].set_index("classifier")
        means = [sub.loc[c, "mean"] if c in sub.index else 0 for c in classifiers]
        stds  = [sub.loc[c, "std"]  if c in sub.index else 0 for c in classifiers]
        ax.bar(x + offset, means, w * 0.9, yerr=stds, capsize=3,
               label=cond, color=COLORS[cond], alpha=0.85,
               error_kw={"linewidth": 1.2})

    chance = 1 / len(df["condition"].unique())   # rough estimate
    ax.axhline(0.5 if "2class" in str(save) else 1/3,
               ls="--", color="gray", lw=0.9, label="Chance")
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers, rotation=20, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"LOPOCV {metric.replace('_',' ')} — all models")
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


# ── 2. Per-pair heatmap ───────────────────────────────────────────────────────
def plot_pair_heatmap(df: pd.DataFrame, classifier: str,
                       metric: str = "accuracy", save=None):
    sub   = df[df["classifier"] == classifier]
    if sub.empty:
        return
    pairs = sorted(sub["left_out_pair"].unique())
    conds = [c for c in CONDITIONS if c in sub["condition"].unique()]

    mat = np.full((len(conds), len(pairs)), np.nan)
    for i, cond in enumerate(conds):
        for j, pair in enumerate(pairs):
            cell = sub[(sub["condition"] == cond) &
                       (sub["left_out_pair"] == pair)][metric]
            if len(cell):
                mat[i, j] = cell.mean()

    fig, ax = plt.subplots(figsize=(max(6, len(pairs)*1.0), 3.2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.3, vmax=0.8)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([f"Pair {p}" for p in pairs], fontsize=9)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels(conds, fontsize=9)
    for i in range(len(conds)):
        for j in range(len(pairs)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center",
                        va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label=metric)
    ax.set_title(f"{classifier} — {metric} per pair")
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


# ── 3. Giver vs Taker scatter ─────────────────────────────────────────────────
def plot_giver_vs_taker(df: pd.DataFrame, classifier: str,
                         metric: str = "accuracy", save=None):
    sub = df[df["classifier"] == classifier]
    if sub.empty:
        return
    g = sub[sub["condition"] == "Giver only"].set_index("left_out_pair")[metric]
    t = sub[sub["condition"] == "Taker only"].set_index("left_out_pair")[metric]
    pairs = sorted(set(g.index) & set(t.index))
    if not pairs:
        return
    g_vals = [g.loc[p] for p in pairs]
    t_vals = [t.loc[p] for p in pairs]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(g_vals, t_vals, zorder=3, s=80,
               color="#7F77DD", edgecolors="#3C3489", linewidths=0.8)
    for p, gv, tv in zip(pairs, g_vals, t_vals):
        ax.annotate(f"P{p}", (gv, tv), fontsize=9,
                    xytext=(5, 4), textcoords="offset points")
    lim = [min(g_vals + t_vals) - 0.05, max(g_vals + t_vals) + 0.05]
    ax.plot(lim, lim, "k--", lw=0.8, alpha=0.5, label="Equal")
    ax.set_xlabel("Giver accuracy")
    ax.set_ylabel("Taker accuracy")
    ax.set_title(f"{classifier} — giver vs taker per pair")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


# ── 4. Model ranking (new) ────────────────────────────────────────────────────
def plot_model_ranking(df: pd.DataFrame, metric: str = "macro_f1", save=None):
    """Horizontal bar chart ranking all models by mean metric across conditions."""
    summary = (df.groupby(["condition", "classifier"])[metric]
                 .mean().reset_index())
    # Mean across conditions for overall rank
    overall = (df.groupby("classifier")[metric]
                 .agg(["mean", "std"]).sort_values("mean", ascending=True)
                 .reset_index())

    fig, ax = plt.subplots(figsize=(7, max(3, len(overall)*0.55)))
    colors = ["#1D9E75" if v >= overall["mean"].median()
              else "#D85A30" for v in overall["mean"]]
    bars = ax.barh(overall["classifier"], overall["mean"],
                   xerr=overall["std"], capsize=3,
                   color=colors, alpha=0.85, error_kw={"linewidth":1.1})
    ax.set_xlabel(f"Mean {metric.replace('_',' ')} (all conditions × all pairs)")
    ax.set_xlim(0, min(1.0, overall["mean"].max() + 0.12))
    for bar, val in zip(bars, overall["mean"]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.set_title("Overall model ranking")
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="lopocv_raw_results.csv")
    parser.add_argument("--metric",  default="macro_f1",
                        choices=["accuracy", "macro_f1"])
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    classifiers = df["classifier"].unique()
    print(f"Found classifiers: {list(classifiers)}")
    print(f"Found conditions : {list(df['condition'].unique())}")

    plot_summary(df, "accuracy",  save="summary_accuracy.png")
    plot_summary(df, "macro_f1",  save="summary_f1.png")
    plot_model_ranking(df, "macro_f1", save="model_ranking.png")

    for clf in classifiers:
        safe_name = clf.replace(" ", "_").replace("-", "")
        plot_pair_heatmap(df, clf, "accuracy",
                          save=f"heatmap_{safe_name}.png")
        plot_giver_vs_taker(df, clf, "accuracy",
                            save=f"scatter_{safe_name}.png")

    print(f"Saved plots for {len(classifiers)} classifiers.")
