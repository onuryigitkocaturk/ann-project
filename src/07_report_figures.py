"""Figures for the report (stratified split, feature set B, seed 0 for curves).

  results/fig_loss_curves.png  training vs validation loss, MLP-A and MLP-B
  results/fig_pr_curves.png    precision-recall curves of RF, MLP-A, MLP-B

Usage:  .venv/bin/python src/07_report_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from data import load_dataset, split_random
from evaluate import RESULTS

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, DARK = "#2e6fdb", "#9a9a9a", "#333333"

# --- loss curves -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, arch, title in [(axes[0], "mlpA", "MLP-A (32)"),
                        (axes[1], "mlpB", "MLP-B (64-32, dropout 0.3)")]:
    h = json.loads((RESULTS / f"{arch}_random_setB/seed0/history.json").read_text())
    ep = np.arange(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], color=GREY, label="training")
    ax.plot(ep, h["val_loss"], color=BLUE, label="validation")
    ax.axvline(h["best_epoch"], ls="--", color=DARK, lw=0.8)
    ax.text(h["best_epoch"] + 0.3, max(h["train_loss"]) * 0.995,
            f"best epoch {h['best_epoch']}", fontsize=9, color=DARK, va="top")
    ax.set(title=title, xlabel="epoch")
axes[0].set_ylabel("weighted BCE loss")
axes[0].legend(frameon=False)
fig.suptitle("Validation loss stops improving after about 15 epochs; early stopping keeps the best weights",
             fontsize=11)
fig.tight_layout()
fig.savefig(RESULTS / "fig_loss_curves.png", dpi=160)
plt.close(fig)

# --- precision-recall curves -----------------------------------------------------
y = split_random(load_dataset("assessed"), "B")["test"][1]
models = [("Random Forest", RESULTS / "rf_random_B/test_proba.npy", GREY, ":"),
          ("MLP-A", RESULTS / "mlpA_random_setB/seed0/test_proba.npy", "#7fa7ea", "--"),
          ("MLP-B", RESULTS / "mlpB_random_setB/seed0/test_proba.npy", BLUE, "-")]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for name, path, color, ls in models:
    p = np.load(path)
    prec, rec, _ = precision_recall_curve(y, p)
    ax.plot(rec, prec, color=color, ls=ls, lw=1.6,
            label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
ax.axhline(y.mean(), color=DARK, lw=0.8, ls="--")
ax.text(0.02, y.mean() - 0.045, f"chance = damage rate {y.mean():.1%}", ha="left",
        fontsize=9, color=DARK)
ax.set(xlabel="recall (damage class)", ylabel="precision (damage class)",
       xlim=(0, 1), ylim=(0, 1),
       title="The three models' precision-recall curves almost overlap\n(stratified test split, feature set B, MLPs: seed 0)")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(RESULTS / "fig_pr_curves.png", dpi=160)
print("saved results/fig_loss_curves.png, results/fig_pr_curves.png")
