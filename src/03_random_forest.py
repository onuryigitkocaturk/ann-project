"""Random Forest baseline on both splits x both feature sets.

min_samples_leaf is the only tuned hyperparameter; it is picked by validation
PR-AUC (the test split is never used for any choice).

Usage:  .venv/bin/python src/03_random_forest.py
"""
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from data import SEED, load_dataset, make_preprocessor, split_chrono, split_random
from evaluate import evaluate, summary_line

LEAF_GRID = [1, 5, 20, 50]


def make_model(feature_set: str, leaf: int) -> Pipeline:
    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=leaf, max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=SEED)
    return Pipeline([("pre", make_preprocessor(feature_set)), ("rf", rf)])


def main() -> None:
    df = load_dataset("assessed")
    lines = []
    for split_name, splitter in [("random", split_random), ("chrono", split_chrono)]:
        for fs in ["A", "B"]:
            parts = splitter(df, fs)
            (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (
                parts["train"], parts["val"], parts["test"])

            t0 = time.time()
            best = None
            for leaf in LEAF_GRID:
                model = make_model(fs, leaf).fit(X_tr, y_tr)  # pre fitted on train only
                ap = average_precision_score(y_va, model.predict_proba(X_va)[:, 1])
                print(f"  {split_name}/{fs} leaf={leaf:2d} val PR-AUC {ap:.4f}")
                if best is None or ap > best[0]:
                    best = (ap, leaf, model)
            _, leaf, model = best

            name = f"rf_{split_name}_{fs}"
            res = evaluate(name, y_va, model.predict_proba(X_va)[:, 1],
                           y_te, model.predict_proba(X_te)[:, 1],
                           extra={"min_samples_leaf": leaf})
            line = summary_line(res) + f"  leaf={leaf}  [{time.time() - t0:.0f}s]"
            print(line)
            lines.append(line)

    print("\n=== Random Forest, test split ===")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
