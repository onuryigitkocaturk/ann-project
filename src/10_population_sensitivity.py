"""Does excluding reports with a blank damage level change the conclusions?

Repeats the main comparison (birds only) on three study populations:
  assessed        aircraft known and damage level recorded (main analysis)
  aircraft_known  also reports whose damage level is blank (labelled 0)
  all             also reports with an unknown aircraft (as in the proposal)
Because each population has its own test set and damage rate, every model is
also scored on only the assessed reports inside its test set.

Writes results/population_sensitivity.{csv,md}.
Usage: .venv/bin/python src/10_population_sensitivity.py
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score

from data import load_dataset, make_preprocessor, split_chrono, split_random
from evaluate import RESULTS

mlp = importlib.import_module("04_mlp")
rf = importlib.import_module("03_random_forest")
rows = []
for pop in ["assessed", "aircraft_known", "all"]:
    df = load_dataset(pop)
    ok = df["AC_CLASS"].notna() & df["DAMAGE_LEVEL"].notna()
    for split, splitter in [("random", split_random), ("chrono", split_chrono)]:
        for fs in ["A", "B"]:
            parts = splitter(df, fs)
            (Xtr, ytr), (Xva, yva), (Xte, yte) = (parts[k] for k in ["train", "val", "test"])
            sub = ok.loc[Xte.index].to_numpy()

            def score(model, probas):
                r = {"population": pop, "split": split, "features": fs, "model": model,
                     "n_total": len(df), "test_rate": yte.mean(), "test_rate_assessed": yte[sub].mean()}
                for tag, m in [("", np.ones(len(yte), bool)), ("_assessed", sub)]:
                    r["pr_auc" + tag] = np.mean([ap(yte[m], p[m]) for p in probas])
                    r["roc_auc" + tag] = np.mean([roc_auc_score(yte[m], p[m]) for p in probas])
                rows.append(r)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)

            fits = [rf.make_model(fs, leaf).fit(Xtr, ytr) for leaf in rf.LEAF_GRID]
            best = max(fits, key=lambda m: ap(yva, m.predict_proba(Xva)[:, 1]))
            score("Random Forest", [best.predict_proba(Xte)[:, 1]])
            pre = make_preprocessor(fs).fit(Xtr)
            T = [mlp.to_tensor(pre.transform(x)) for x in (Xtr, Xva, Xte)]
            for arch in ["A", "B"]:
                score(f"MLP-{arch}", [mlp.predict(mlp.train(
                    arch, T[0], mlp.to_tensor(ytr), T[1], mlp.to_tensor(yva), s, mlp.MAX_EPOCHS)[0], T[2])
                    for s in mlp.SEEDS])

t = pd.DataFrame(rows)
t.to_csv(RESULTS / "population_sensitivity.csv", index=False)
md = ["# Sensitivity to the study population (birds only; MLPs: mean of 3 seeds)\n",
      "| Population | Records | Split | Set | Model | Test damage rate | PR-AUC | ROC-AUC | PR-AUC, assessed only | ROC-AUC, assessed only |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in t.itertuples():
    md.append(f"| {r.population} | {r.n_total:,} | {r.split} | {r.features} | {r.model} | {r.test_rate:.2%} | "
              f"{r.pr_auc:.3f} | {r.roc_auc:.3f} | {r.pr_auc_assessed:.3f} | {r.roc_auc_assessed:.3f} |")
(RESULTS / "population_sensitivity.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
