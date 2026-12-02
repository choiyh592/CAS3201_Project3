"""Turns results/results.jsonl into results/curves.png and results/summary.md.
Works on partial results, so it can be run while the experiment is in progress."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/results.jsonl"
df = pd.DataFrame([json.loads(l) for l in open(path) if l.strip()])
df["method"] = df["method"].str.split("/").str[-1]
df["series"] = df["method"] + df["cond"].map({"semantic": "", "anonymised": " (anonymised columns)", "-": ""})

# Colour = method (fixed order), dashed = anonymised columns.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
llms = [m for m in df["method"].unique() if m not in ("LogisticRegression", "XGBoost")]
methods = llms + [m for m in ("LogisticRegression", "XGBoost") if m in set(df["method"])]
color = dict(zip(methods, COLORS))
shots = sorted(df["k"].unique())
xpos = {k: i for i, k in enumerate(shots)}

# mean over seeds per dataset, then a macro-average panel over datasets
per = df.groupby(["dataset", "series", "method", "cond", "k"])["auroc"].agg(["mean", "std", "count"]).reset_index()
avg = per.groupby(["series", "method", "cond", "k"]).agg(mean=("mean", "mean"), n=("dataset", "nunique")).reset_index()
avg = avg[avg["n"] == per["dataset"].nunique()].assign(dataset="Average over datasets", std=0.0)
panels = list(per["dataset"].unique()) + ["Average over datasets"]
allp = pd.concat([per, avg])

fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True)
for ax, name in zip(axes.ravel(), panels):
    sub = allp[allp["dataset"] == name]
    ax.axhline(0.5, color="#999999", lw=1, ls=":")
    for (series, method, cond), g in sub.groupby(["series", "method", "cond"], sort=False):
        g = g.sort_values("k")
        x = [xpos[k] for k in g["k"]]
        ax.plot(x, g["mean"], color=color[method], lw=2, ls="--" if cond == "anonymised" else "-",
                marker="o", ms=5, mfc="white" if cond == "anonymised" else color[method], mew=1.5, label=series)
        if g["std"].fillna(0).any():
            ax.fill_between(x, g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0),
                            color=color[method], alpha=0.08, lw=0)
    ax.set_title(name, fontsize=11, color="#191919", loc="left")
    ax.set_xticks(range(len(shots)), shots)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors="#666666", labelsize=9)
for ax in axes[1]:
    ax.set_xlabel("labelled training rows (k)", color="#666666")
for ax in axes[:, 0]:
    ax.set_ylabel("test AUROC", color="#666666")
for ax in axes.ravel()[len(panels):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle("Few-shot tabular classification: LLM in-context prediction vs classical baselines "
             "(mean over seeds, band = 1 s.d.; dotted line = chance)", fontsize=12, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.08, 1, 0.96))
fig.savefig("results/curves.png", dpi=170)

table = avg.pivot(index="series", columns="k", values="mean").round(3)
with open("results/summary.md", "w") as f:
    f.write(f"Mean test AUROC, averaged over {per['dataset'].nunique()} datasets and seeds "
            f"({len(df)} finished cells)\n\n" + table.to_markdown() + "\n\n")
    for name in per["dataset"].unique():
        t = per[per["dataset"] == name].pivot(index="series", columns="k", values="mean").round(3)
        f.write(f"### {name}\n\n" + t.to_markdown() + "\n\n")
print(table.to_string())

# ---- one large panel for slides: average over datasets ----
fig, ax = plt.subplots(figsize=(9.5, 5.6))
ax.axhline(0.5, color="#999999", lw=1, ls=":")
for (series, method, cond), g in avg.groupby(["series", "method", "cond"], sort=False):
    g = g.sort_values("k")
    ax.plot([xpos[k] for k in g["k"]], g["mean"], color=color[method], lw=2.5,
            ls="--" if cond == "anonymised" else "-", marker="o", ms=7,
            mfc="white" if cond == "anonymised" else color[method], mew=1.8, label=series)
ax.set_xticks(range(len(shots)), shots)
ax.set_xlabel("labelled training rows (k)", color="#666666", fontsize=13)
ax.set_ylabel("mean test AUROC over 5 datasets", color="#666666", fontsize=13)
ax.grid(axis="y", color="#e7e7e7", lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#cccccc")
ax.tick_params(colors="#666666", labelsize=12)
ax.legend(frameon=False, fontsize=11, loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig("results/average.png", dpi=200)
