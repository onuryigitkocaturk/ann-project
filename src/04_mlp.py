"""MLP-A and MLP-B (PyTorch) on both splits x both feature sets.

  MLP-A: input -> 32 (ReLU) -> 1
  MLP-B: input -> 64 (ReLU) -> dropout -> 32 (ReLU) -> dropout -> 1

Class imbalance: BCEWithLogitsLoss with pos_weight = n_neg / n_pos (computed on
the training split), equivalent to balanced class weights.
Training: Adam, mini-batches, early stopping on validation loss (best weights
restored). Each configuration is run with several seeds; mean +- std reported.

Result folders: results/mlpA_<split>_set<fs>/seed<k>/ (same files as the RF).
Usage:  .venv/bin/python src/04_mlp.py            (full run)
        .venv/bin/python src/04_mlp.py --quick    (1 seed, few epochs, smoke test)
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from data import load_dataset, make_preprocessor, split_chrono, split_random
from evaluate import RESULTS, evaluate, summary_line

SEEDS = [0, 1, 2]
BATCH = 512
LR = 1e-3
MAX_EPOCHS = 60
PATIENCE = 6
DROPOUT = 0.3


def build(arch, n_in: int) -> nn.Module:
    """arch: "A", "B", or (hidden_sizes, dropout) for the ablation study."""
    if isinstance(arch, tuple):
        hidden, dropout = arch
        layers, width = [], n_in
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width = h
        return nn.Sequential(*layers, nn.Linear(width, 1))
    if arch == "A":
        return nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, 1))
    if arch == "B":
        return nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(32, 1))
    raise ValueError(arch)


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.sigmoid(model(X).squeeze(1)).numpy()


def train(arch, X_tr, y_tr, X_va, y_va, seed, max_epochs,
          lr=LR, weight_decay=0.0, weight_power=1.0):
    """weight_power: pos_weight = (n_neg / n_pos) ** power; 0 = unweighted loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(arch, X_tr.shape[1])
    pos_weight = torch.tensor(((y_tr == 0).sum() / (y_tr == 1).sum()) ** weight_power,
                              dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": []}
    best_loss, best_state, bad = np.inf, None, 0
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(X_tr), generator=gen)
        total = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]).squeeze(1), y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va).squeeze(1), y_va).item()
        history["train_loss"].append(total / len(X_tr))
        history["val_loss"].append(val_loss)

        if val_loss < best_loss - 1e-4:
            best_loss, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    return model, history


def plot_history(history, path, title):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], label="train")
    ax.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], label="validation")
    ax.axvline(history["best_epoch"], ls="--", c="grey", label="best epoch")
    ax.set(xlabel="epoch", ylabel="weighted BCE loss", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def to_tensor(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


def main(quick: bool) -> None:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    seeds = SEEDS[:1] if quick else SEEDS
    max_epochs = 3 if quick else MAX_EPOCHS
    df = load_dataset("assessed")
    lines = []
    for split_name, splitter in [("random", split_random), ("chrono", split_chrono)]:
        for fs in ["A", "B"]:
            parts = splitter(df, fs)
            pre = make_preprocessor(fs).fit(parts["train"][0])  # train only
            X = {k: to_tensor(pre.transform(v[0])) for k, v in parts.items()}
            y = {k: to_tensor(v[1]) for k, v in parts.items()}

            for arch in ["A", "B"]:
                base = f"mlp{arch}_{split_name}_set{fs}"
                runs = []
                for seed in seeds:
                    t0 = time.time()
                    model, hist = train(arch, X["train"], y["train"],
                                        X["val"], y["val"], seed, max_epochs)
                    name = f"{base}/seed{seed}"
                    res = evaluate(name, parts["val"][1], predict(model, X["val"]),
                                   parts["test"][1], predict(model, X["test"]),
                                   extra={"best_epoch": hist["best_epoch"],
                                          "epochs_run": len(hist["val_loss"])})
                    (RESULTS / name / "history.json").write_text(json.dumps(hist))
                    plot_history(hist, RESULTS / name / "loss.png", name)
                    print(summary_line(res) +
                          f"  best ep {hist['best_epoch']}/{len(hist['val_loss'])}"
                          f"  [{time.time() - t0:.0f}s]", flush=True)
                    runs.append(res)

                agg = {}
                for key in ["roc_auc", "pr_auc"]:
                    v = [r["test"][key] for r in runs]
                    agg[key] = (float(np.mean(v)), float(np.std(v)))
                for key in ["macro_f1", "precision_damage", "recall_damage"]:
                    v = [r["test"]["at_val_threshold"][key] for r in runs]
                    agg[key] = (float(np.mean(v)), float(np.std(v)))
                (RESULTS / base / "summary.json").write_text(json.dumps(
                    {"seeds": seeds, "mean_std": agg}, indent=2))
                line = f"{base:24s} " + "  ".join(
                    f"{k} {m:.3f}±{s:.3f}" for k, (m, s) in agg.items())
                lines.append(line)

    print("\n=== MLP, test split, mean ± std over seeds ===")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
