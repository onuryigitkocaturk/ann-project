"""Shared evaluation: metrics, validation-based threshold, plots, result files.

All models are scored with the same function so their numbers are comparable.
The decision threshold is chosen on the VALIDATION split (max F1 of the damage
class) and then applied unchanged to the test split.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def best_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Threshold that maximizes F1 of the damage class on validation data."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "macro_f1": f1_score(y, pred, average="macro"),
        "precision_damage": precision_score(y, pred, zero_division=0),
        "recall_damage": recall_score(y, pred),
        "f1_damage": f1_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate(name: str, y_val, p_val, y_test, p_test, extra: dict = None) -> dict:
    """Score a model, save JSON + plots under results/<name>/, return summary."""
    thr = best_threshold(y_val, p_val)
    out = {
        "model": name,
        "val": {"roc_auc": roc_auc_score(y_val, p_val),
                "pr_auc": average_precision_score(y_val, p_val)},
        "test": {
            "roc_auc": roc_auc_score(y_test, p_test),
            "pr_auc": average_precision_score(y_test, p_test),
            "prevalence": float(np.mean(y_test)),
            "at_0.5": metrics_at(y_test, p_test, 0.5),
            "at_val_threshold": metrics_at(y_test, p_test, thr),
        },
        **(extra or {}),
    }
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    np.save(folder / "test_proba.npy", p_test)
    _plots(folder, name, y_test, p_test, thr)
    return out


def _plots(folder: Path, name: str, y, p, thr: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    prec, rec, _ = precision_recall_curve(y, p)
    axes[0].plot(rec, prec)
    axes[0].axhline(np.mean(y), ls="--", c="grey", label="chance (prevalence)")
    axes[0].set(xlabel="Recall (damage)", ylabel="Precision (damage)",
                title=f"PR curve, AP={average_precision_score(y, p):.3f}")
    axes[0].legend()
    ConfusionMatrixDisplay(confusion_matrix(y, (p >= thr).astype(int)),
                           display_labels=["no damage", "damage"]).plot(
        ax=axes[1], colorbar=False, values_format=",")
    axes[1].set_title(f"Test confusion @ val threshold {thr:.2f}")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(folder / "curves.png", dpi=130)
    plt.close(fig)


def summary_line(r: dict) -> str:
    t = r["test"]
    a = t["at_val_threshold"]
    return (f"{r['model']:24s} ROC-AUC {t['roc_auc']:.3f}  PR-AUC {t['pr_auc']:.3f}  "
            f"macro-F1 {a['macro_f1']:.3f}  P {a['precision_damage']:.3f}  "
            f"R {a['recall_damage']:.3f}  (thr {a['threshold']:.2f})")
