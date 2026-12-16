"""Sanity check for src/data.py: population, splits and fitted preprocessing.

Usage:  .venv/bin/python src/02_check_data.py
"""
import numpy as np

from data import (class_weights, load_dataset, make_preprocessor,
                  split_chrono, split_random)

df = load_dataset("assessed")
print(f"population: {len(df):,} rows, damage rate {df['INDICATED_DAMAGE'].mean():.2%}")

for split_name, splitter in [("random", split_random), ("chrono", split_chrono)]:
    for fs in ["A", "B"]:
        parts = splitter(df, fs)
        pre = make_preprocessor(fs)
        X_tr, y_tr = parts["train"]
        Xt = pre.fit(X_tr).transform(X_tr)  # fitted on train only
        print(f"\n[{split_name} / set {fs}] {Xt.shape[1]} features after encoding")
        for k, (X, y) in parts.items():
            Z = pre.transform(X)
            assert not np.isnan(Z).any(), f"NaN after transform in {k}"
            print(f"  {k:5s} {len(y):7,} rows  damage {y.mean():.2%}")
        print("  class weights (train):",
              {k: round(v, 2) for k, v in class_weights(y_tr).items()})

names = make_preprocessor("B").fit(split_random(df, "B")["train"][0]).get_feature_names_out()
print("\nset B feature names (sample):", list(names[:8]), "...", list(names[-5:]))
