"""Collect RF and MLP test results into one table and one chart.

Writes results/comparison.csv, results/comparison.md, results/comparison.png.
MLP values are mean (± std) over seeds; RF is a single deterministic run.

Usage:  .venv/bin/python src/05_compare.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import RESULTS

METRICS = ["roc_auc", "pr_auc", "macro_f1", "precision_damage", "recall_damage"]
MODELS = [("Random Forest", "rf_{split}_{fs}"),
          ("MLP-A (32)", "mlpA_{split}_set{fs}"),
          ("MLP-B (64-32, dropout)", "mlpB_{split}_set{fs}")]


def flat(m: dict) -> dict:
    t = m["test"]
    return {"roc_auc": t["roc_auc"], "pr_auc": t["pr_auc"],
            **{k: t["at_val_threshold"][k] for k in METRICS[2:]}}


rows = []
for split in ["random", "chrono"]:
    for fs in ["A", "B"]:
        for label, pattern in MODELS:
            folder = RESULTS / pattern.format(split=split, fs=fs)
            seeds = sorted(folder.glob("seed*/metrics.json"))
            files = seeds or [folder / "metrics.json"]
            vals = pd.DataFrame([flat(json.loads(f.read_text())) for f in files])
            row = {"split": split, "features": fs, "model": label, "n_runs": len(files)}
            for k in METRICS:
                row[k] = vals[k].mean()
                row[k + "_std"] = vals[k].std(ddof=0) if len(files) > 1 else np.nan
            rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "comparison.csv", index=False)


def cell(r, k):
    s = r[k + "_std"]
    return f"{r[k]:.3f}" + (f" ± {s:.3f}" if not np.isnan(s) else "")


lines = ["| Split | Features | Model | ROC-AUC | PR-AUC | Macro-F1 | Precision (damage) | Recall (damage) |",
         "|---|---|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    lines.append(f"| {r['split']} | {r['features']} | {r['model']} | " +
                 " | ".join(cell(r, k) for k in METRICS) + " |")
(RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Chart: PR-AUC and macro-F1 per configuration.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
groups = [(s, f) for s in ["random", "chrono"] for f in ["A", "B"]]
x = np.arange(len(groups))
w = 0.26
colors = ["#7f8c8d", "#2e86de", "#e17055"]
for ax, metric, title in [(axes[0], "pr_auc", "PR-AUC (test)"),
                          (axes[1], "macro_f1", "Macro-F1 (test, val threshold)")]:
    for i, (label, _) in enumerate(MODELS):
        sub = df[df["model"] == label].set_index(["split", "features"]).loc[groups]
        ax.bar(x + (i - 1) * w, sub[metric], w, yerr=sub[metric + "_std"].fillna(0),
               label=label, color=colors[i], capsize=2)
    ax.set_xticks(x, [f"{s}\nset {f}" for s, f in groups])
    ax.set_title(title)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "comparison.png", dpi=130)
print("\nsaved results/comparison.{csv,md,png}")
