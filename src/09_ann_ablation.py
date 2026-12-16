"""ANN design study (feature set B).

1. Architecture ablation: separates depth, width and dropout, which differ all
   at once between MLP-A and MLP-B. Includes a no-hidden-layer (linear) model.
2. Training ablation on MLP-B: one setting changed at a time.
3. Tuning: MLP-A and MLP-B get the same budget (9 configurations each).
Stages 1-3 use ONLY the validation part of the stratified split. The selected
settings are then retrained and scored once on the test part of both splits,
with a paired bootstrap against the Random Forest and between the MLPs.

Writes results/ann_ablation.{md,json}. Usage: .venv/bin/python src/09_ann_ablation.py
"""
import importlib
import itertools
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score

from data import load_dataset, make_preprocessor, split_chrono, split_random
from evaluate import RESULTS

mlp = importlib.import_module("04_mlp")
SEEDS = [0, 1, 2, 3, 4]
TUNE_SEEDS = SEEDS[:3]
N_BOOT = 1000
A, B = ((32,), 0.0), ((64, 32), 0.3)


def prepare(splitter, df):
    parts = splitter(df, "B")
    pre = make_preprocessor("B").fit(parts["train"][0])
    X = {k: mlp.to_tensor(pre.transform(v[0])) for k, v in parts.items()}
    return X, {k: v[1] for k, v in parts.items()}


def fit(X, y, arch, seed, **kw):
    return mlp.train(arch, X["train"], mlp.to_tensor(y["train"]),
                     X["val"], mlp.to_tensor(y["val"]), seed, mlp.MAX_EPOCHS, **kw)


def val_score(X, y, arch, seeds=SEEDS, **kw):
    pr, roc, ep = [], [], []
    for s in seeds:
        model, hist = fit(X, y, arch, s, **kw)
        p = mlp.predict(model, X["val"])
        pr.append(ap(y["val"], p)); roc.append(roc_auc_score(y["val"], p))
        ep.append(hist["best_epoch"])
    n = sum(q.numel() for q in model.parameters())
    return {"params": n, "pr": float(np.mean(pr)), "pr_sd": float(np.std(pr, ddof=1)),
            "roc": float(np.mean(roc)), "epoch": float(np.mean(ep))}


def boot_diff(y, p1, p2):
    """95% CI of PR-AUC(p1) - PR-AUC(p2), resampling test strikes in pairs."""
    rng, d = np.random.default_rng(0), []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        d.append(ap(y[i], p1[i]) - ap(y[i], p2[i]))
    return [float(ap(y, p1) - ap(y, p2)), *map(float, np.percentile(d, [2.5, 97.5]))]


def table(title, rows):
    out = [f"\n## {title}\n", "| Configuration | Parameters | Val PR-AUC | Val ROC-AUC | Best epoch |",
           "|---|---|---|---|---|"]
    out += [f"| {k} | {r['params']:,} | {r['pr']:.4f} ± {r['pr_sd']:.4f} | {r['roc']:.4f} | {r['epoch']:.0f} |"
            for k, r in rows.items()]
    print("\n".join(out), flush=True)
    return out


def main():
    df = load_dataset()
    X, y = prepare(split_random, df)
    res, md = {}, ["# ANN design study (feature set B)"]

    arch = {"Linear (no hidden layer)": ((), 0.0), "32 [MLP-A]": A, "32, dropout 0.3": ((32,), 0.3),
            "64": ((64,), 0.0), "64, dropout 0.3": ((64,), 0.3), "64-32": ((64, 32), 0.0),
            "64-32, dropout 0.3 [MLP-B]": B, "128-64, dropout 0.3": ((128, 64), 0.3),
            "256-128-64, dropout 0.3": ((256, 128, 64), 0.3)}
    res["architecture"] = {k: val_score(X, y, a) for k, a in arch.items()}
    md += table("Architecture ablation (5 seeds)", res["architecture"])

    base = res["architecture"]["64-32, dropout 0.3 [MLP-B]"]
    tr = {"MLP-B as proposed": base}
    for lr in [3e-4, 3e-3]:
        tr[f"learning rate {lr:g}"] = val_score(X, y, B, lr=lr)
    for d in [0.1, 0.5]:
        tr[f"dropout {d}"] = val_score(X, y, ((64, 32), d))
    for wd in [1e-5, 1e-4]:
        tr[f"weight decay {wd:g}"] = val_score(X, y, B, weight_decay=wd)
    tr["no class weight"] = val_score(X, y, B, weight_power=0.0)
    tr["square-root class weight"] = val_score(X, y, B, weight_power=0.5)
    res["training"] = tr
    md += table("Training ablation on MLP-B (5 seeds)", tr)

    lrs, best = [3e-4, 1e-3, 3e-3], {}
    grids = {"MLP-A": [(A, dict(lr=l, weight_decay=w)) for l, w in itertools.product(lrs, [0.0, 1e-5, 1e-4])],
             "MLP-B": [(((64, 32), d), dict(lr=l)) for l, d in itertools.product(lrs, [0.1, 0.3, 0.5])]}
    res["tuning"] = {}
    for name, grid in grids.items():
        rows = {f"{name} dropout={a[1]}, {kw}": val_score(X, y, a, TUNE_SEEDS, **kw) for a, kw in grid}
        res["tuning"].update(rows)
        md += table(f"Tuning {name} (3 seeds)", rows)
        best[name] = grid[int(np.argmax([r["pr"] for r in rows.values()]))]
        md.append(f"\nSelected: {best[name]}")
        print(md[-1], flush=True)

    final = {"MLP-A proposed": (A, {}), "MLP-B proposed": (B, {}),
             "MLP-A tuned": best["MLP-A"], "MLP-B tuned": best["MLP-B"],
             "Linear": (((), 0.0), {})}
    res["test"] = {}
    for split, splitter in [("random", split_random), ("chrono", split_chrono)]:
        Xs, ys = (X, y) if split == "random" else prepare(splitter, df)
        proba = {}
        md += [f"\n## Test, {split} split (5 seeds)\n", "| Model | PR-AUC | ROC-AUC | Seed-ensemble PR-AUC |", "|---|---|---|---|"]
        for name, (a, kw) in final.items():
            ps = [mlp.predict(fit(Xs, ys, a, s, **kw)[0], Xs["test"]) for s in SEEDS]
            pr = [ap(ys["test"], p) for p in ps]; roc = [roc_auc_score(ys["test"], p) for p in ps]
            proba[name] = np.mean(ps, axis=0)
            res["test"][f"{split}/{name}"] = {"pr": pr, "roc": roc}
            md.append(f"| {name} | {np.mean(pr):.4f} ± {np.std(pr, ddof=1):.4f} | {np.mean(roc):.4f} | {ap(ys['test'], proba[name]):.4f} |")
            if split == "random" and name == "MLP-B proposed":
                old = np.load(RESULTS / "mlpB_random_setB/seed0/test_proba.npy")
                print("seed-0 MLP-B reproduces script 04:", np.allclose(old, ps[0], atol=1e-5))
        rf = np.load(RESULTS / f"rf_{split}_B/test_proba.npy")
        md.append(f"| Random Forest | {ap(ys['test'], rf):.4f} | {roc_auc_score(ys['test'], rf):.4f} | - |")
        proba["Random Forest"] = rf
        md += ["\nPaired bootstrap, PR-AUC difference (MLPs: 5-seed ensembles):\n", "| Comparison | Difference | 95% CI |", "|---|---|---|"]
        for a, b in [("MLP-B proposed", "MLP-A proposed"), ("MLP-B tuned", "MLP-A tuned"),
                     ("MLP-B tuned", "MLP-B proposed"), ("MLP-B tuned", "Random Forest"),
                     ("MLP-A proposed", "Linear")]:
            d = boot_diff(ys["test"], proba[a], proba[b])
            res["test"][f"{split}/{a} - {b}"] = d
            md.append(f"| {a} − {b} | {d[0]:+.4f} | [{d[1]:+.4f}, {d[2]:+.4f}] |")
    (RESULTS / "ann_ablation.md").write_text("\n".join(md) + "\n")
    (RESULTS / "ann_ablation.json").write_text(json.dumps(res, indent=2))
    print("\n".join(md[[i for i, l in enumerate(md) if l.startswith("\n## Test")][0]:]))


if __name__ == "__main__":
    main()
