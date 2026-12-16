"""Vector figures for the IEEE-format report (report/ieee/figs/*.pdf).

Sized for IEEEtran: single column 3.5 in, double column 7.16 in.
Serif (STIX = Times-like) fonts so the figures match the LaTeX body text.

Usage:  .venv/bin/python src/08_ieee_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from data import load_dataset, split_random
from evaluate import RESULTS

OUT = Path(__file__).resolve().parent.parent / "report" / "ieee" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "pdf.fonttype": 42,
})
BLUE, LIGHT, GREY, DARK = "#1f5fbf", "#7fa7ea", "#8c8c8c", "#222222"

# --- Fig. 1: PR curves (single column) -------------------------------------
y = split_random(load_dataset("assessed"), "B")["test"][1]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for name, path, color, ls in [
        ("Random Forest", RESULTS / "rf_random_B/test_proba.npy", GREY, ":"),
        ("MLP-A", RESULTS / "mlpA_random_setB/seed0/test_proba.npy", LIGHT, "--"),
        ("MLP-B", RESULTS / "mlpB_random_setB/seed0/test_proba.npy", BLUE, "-")]:
    p = np.load(path)
    prec, rec, _ = precision_recall_curve(y, p)
    ax.plot(rec, prec, color=color, ls=ls, label=f"{name} (AP = {average_precision_score(y, p):.3f})")
ax.axhline(y.mean(), color=DARK, lw=0.6, ls="--")
ax.text(0.02, y.mean() - 0.06, f"chance ({y.mean():.1%})", fontsize=7, color=DARK)
ax.set(xlabel="Recall (damage)", ylabel="Precision (damage)", xlim=(0, 1), ylim=(0, 1))
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "pr_curves.pdf")
plt.close(fig)

# --- Fig. 2: loss curves (single column, two panels) -----------------------
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
for ax, arch, title in [(axes[0], "mlpA", "MLP-A"), (axes[1], "mlpB", "MLP-B")]:
    h = json.loads((RESULTS / f"{arch}_random_setB/seed0/history.json").read_text())
    ep = np.arange(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], color=GREY, label="Training")
    ax.plot(ep, h["val_loss"], color=BLUE, label="Validation")
    ax.axvline(h["best_epoch"], ls="--", color=DARK, lw=0.6)
    ax.set(title=title, xlabel="Epoch")
axes[0].set_ylabel("Weighted BCE loss")
axes[0].legend(frameon=False, loc=(0.22, 0.70))
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "loss_curves.pdf")
plt.close(fig)

# --- Fig. 3: errors by wildlife size (single column) -----------------------
tab = pd.DataFrame([
    # from results/error_analysis.md (MLP-B, seed-averaged, threshold 0.76)
    ("Small", 0.898, 0.006), ("Medium", 0.550, 0.137),
    ("Large", 0.059, 0.784), ("Not recorded", 0.920, 0.013)],
    columns=["size", "miss", "fa"])
fig, ax = plt.subplots(figsize=(3.5, 2.0))
yy = np.arange(len(tab))
ax.barh(yy - 0.19, tab.miss, 0.36, color=BLUE, label="Miss rate (FN / damaged)")
ax.barh(yy + 0.19, tab.fa, 0.36, color=GREY, label="False-alarm rate (FP / undamaged)")
for i, r in tab.iterrows():
    ax.text(r.miss + 0.015, i - 0.19, f"{r.miss:.0%}", va="center", fontsize=7)
    ax.text(r.fa + 0.015, i + 0.19, f"{r.fa:.0%}", va="center", fontsize=7)
ax.set_yticks(yy, tab["size"])
ax.invert_yaxis()
ax.set(xlim=(0, 1.08), xlabel="Rate")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=1)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "errors_by_size.pdf")
plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.pdf")))
