"""Which strike conditions are most often misclassified?

Uses the saved test predictions of the best model (MLP-B, random split, set B;
probabilities averaged over the 3 seeds, threshold = mean of the per-seed
validation thresholds) and breaks errors down by flight phase, wildlife size,
height band, number struck, time of day and species.

Per group:
  miss rate   = FN / (TP + FN)   damaged strikes the model did not flag
  false alarm = FP / (FP + TN)   undamaged strikes wrongly flagged
  precision   = TP / (TP + FP)

Writes results/error_analysis.md and results/error_analysis.png.
Usage:  .venv/bin/python src/06_error_analysis.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_dataset, split_random
from evaluate import RESULTS

MODEL = "mlpB_random_setB"
MIN_GROUP = 100  # groups smaller than this are not reported


def height_band(h):
    return pd.cut(h, [-1, 0, 500, 2000, 1e6],
                  labels=["0 ft (ground)", "1-500 ft", "501-2000 ft", ">2000 ft"]
                  ).astype(object).where(h.notna(), "Missing")


def group_table(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.groupby(col, dropna=False)
    t = pd.DataFrame({
        "n": g.size(),
        "damage_rate": g["y"].mean(),
        "TP": g.apply(lambda x: ((x.y == 1) & (x.pred == 1)).sum()),
        "FN": g.apply(lambda x: ((x.y == 1) & (x.pred == 0)).sum()),
        "FP": g.apply(lambda x: ((x.y == 0) & (x.pred == 1)).sum()),
        "TN": g.apply(lambda x: ((x.y == 0) & (x.pred == 0)).sum()),
    })
    t = t[t["n"] >= MIN_GROUP]
    t["miss_rate"] = t.FN / (t.TP + t.FN).replace(0, np.nan)
    t["false_alarm"] = t.FP / (t.FP + t.TN).replace(0, np.nan)
    t["precision"] = t.TP / (t.TP + t.FP).replace(0, np.nan)
    t.index = t.index.map(lambda v: "Missing" if pd.isna(v) else v)
    return t.sort_values("n", ascending=False)


def to_md(t: pd.DataFrame, title: str) -> str:
    lines = [f"### {title}", "",
             "| Group | n | Damage rate | Miss rate (FN) | False alarm (FP) | Precision |",
             "|---|---|---|---|---|---|"]
    for k, r in t.iterrows():
        lines.append(f"| {k} | {int(r.n):,} | {r.damage_rate:.1%} | {r.miss_rate:.1%} | "
                     f"{r.false_alarm:.1%} | {r.precision:.1%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    df = load_dataset("assessed")
    X_te, y_te = split_random(df, "B")["test"]
    d = df.loc[X_te.index].copy()
    assert (d["INDICATED_DAMAGE"].to_numpy() == y_te).all()

    seed_dirs = sorted((RESULTS / MODEL).glob("seed*"))
    proba = np.mean([np.load(s / "test_proba.npy") for s in seed_dirs], axis=0)
    thr = float(np.mean([json.loads((s / "metrics.json").read_text())
                         ["test"]["at_val_threshold"]["threshold"] for s in seed_dirs]))
    d["y"] = y_te
    d["p"] = proba
    d["pred"] = (proba >= thr).astype(int)
    d["HEIGHT_BAND"] = height_band(d["HEIGHT"])

    tp = int(((d.y == 1) & (d.pred == 1)).sum()); fn = int(((d.y == 1) & (d.pred == 0)).sum())
    fp = int(((d.y == 0) & (d.pred == 1)).sum())
    header = (f"# Error analysis - {MODEL} (seed-averaged, threshold {thr:.2f})\n\n"
              f"Test rows: {len(d):,}. Damaged: {int(d.y.sum()):,}. "
              f"Overall miss rate {fn / (tp + fn):.1%}, precision {tp / (tp + fp):.1%}.\n"
              f"Groups with fewer than {MIN_GROUP} test rows are omitted.\n\n")

    sections = [("PHASE_OF_FLIGHT", "Flight phase"), ("SIZE", "Wildlife size"),
                ("HEIGHT_BAND", "Height band"), ("NUM_STRUCK", "Number struck"),
                ("TIME_OF_DAY", "Time of day"), ("AC_MASS", "Aircraft mass class")]
    tables = {col: group_table(d, col) for col, _ in sections}
    md = header + "\n".join(to_md(tables[c], t) for c, t in sections)

    # Species: where are most damaged strikes missed?
    sp = group_table(d, "SPECIES")
    sp = sp[(sp.TP + sp.FN) >= 20].sort_values("FN", ascending=False).head(15)
    md += "\n" + to_md(sp, "Species with the most missed damaging strikes (>= 20 damaged in test)")

    # What do missed damages look like vs caught ones?
    pos = d[d.y == 1]
    cmp = pd.DataFrame({
        "caught (TP)": pos[pos.pred == 1][["SIZE", "PHASE_OF_FLIGHT", "HEIGHT_BAND"]]
        .apply(lambda c: c.fillna("Missing").value_counts(normalize=True).idxmax()
               + f" ({c.fillna('Missing').value_counts(normalize=True).max():.0%})"),
        "missed (FN)": pos[pos.pred == 0][["SIZE", "PHASE_OF_FLIGHT", "HEIGHT_BAND"]]
        .apply(lambda c: c.fillna("Missing").value_counts(normalize=True).idxmax()
               + f" ({c.fillna('Missing').value_counts(normalize=True).max():.0%})"),
    })
    md += "\n### Most common value among damaged strikes: caught vs missed\n\n"
    md += "| Feature | Caught (TP) | Missed (FN) |\n|---|---|---|\n"
    for k, r in cmp.iterrows():
        md += f"| {k} | {r['caught (TP)']} | {r['missed (FN)']} |\n"

    (RESULTS / "error_analysis.md").write_text(md)
    print(md)

    # Figure: miss rate and false-alarm rate by phase, size, height.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, col, title in zip(axes, ["PHASE_OF_FLIGHT", "SIZE", "HEIGHT_BAND"],
                              ["Flight phase", "Wildlife size", "Height band"]):
        t = tables[col]
        y = np.arange(len(t))
        ax.barh(y - 0.2, t.miss_rate, 0.4, label="miss rate (FN)", color="#e17055")
        ax.barh(y + 0.2, t.false_alarm, 0.4, label="false alarm (FP)", color="#2e86de")
        ax.set_yticks(y, [f"{k} (n={int(n):,})" for k, n in zip(t.index, t.n)], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Where {MODEL} goes wrong (test split)")
    fig.tight_layout()
    fig.savefig(RESULTS / "error_analysis.png", dpi=130)


if __name__ == "__main__":
    main()
