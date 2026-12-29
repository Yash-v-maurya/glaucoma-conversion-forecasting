"""Metrics shared by the baselines. Every function returns plain floats (JSON-ready)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _f(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def regression(err: np.ndarray, eye: np.ndarray | None = None) -> dict:
    """err = prediction - truth. MAE, median AE, RMSE, bias; plus MAE per eye if `eye` given."""
    err = np.asarray(err, dtype=float)
    out = {
        "n": len(err),
        "mae": _f(np.abs(err).mean()) if len(err) else None,
        "median_ae": _f(np.median(np.abs(err))) if len(err) else None,
        "rmse": _f(np.sqrt((err**2).mean())) if len(err) else None,
        "bias": _f(err.mean()) if len(err) else None,
    }
    if eye is not None and len(err):
        out["mae_per_eye"] = _f(pd.Series(np.abs(err)).groupby(np.asarray(eye)).mean().mean())
    return out


def binary(y: np.ndarray, score: np.ndarray, *, is_prob: bool) -> dict:
    """AUROC and average precision for any score; Brier and mean prediction for probabilities."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    two = len(np.unique(y)) == 2
    out = {
        "n": len(y),
        "positives": int(y.sum()),
        "prevalence": _f(y.mean()) if len(y) else None,
        "auroc": _f(roc_auc_score(y, score)) if two else None,
        "auprc": _f(average_precision_score(y, score)) if two else None,
    }
    if is_prob:
        out["brier"] = _f(((score - y) ** 2).mean()) if len(y) else None
        out["mean_pred"] = _f(score.mean()) if len(y) else None
    return out


def decision(y: np.ndarray, flag: np.ndarray) -> dict:
    """Sensitivity / specificity / PPV of a yes-no rule."""
    y, flag = np.asarray(y, dtype=bool), np.asarray(flag, dtype=bool)
    tp, fp = int((y & flag).sum()), int((~y & flag).sum())
    fn, tn = int((y & ~flag).sum()), int((~y & ~flag).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sensitivity": _f(tp / (tp + fn)) if tp + fn else None,
        "specificity": _f(tn / (tn + fp)) if tn + fp else None,
        "ppv": _f(tp / (tp + fp)) if tp + fp else None,
    }  # fmt: skip


def fold_summary(per_fold: list[dict], keys: tuple[str, ...]) -> dict:
    """Mean and SD across folds for the given metric keys (folds with None are skipped)."""
    out = {}
    for k in keys:
        v = [f[k] for f in per_fold if f.get(k) is not None]
        if v:
            out[k] = {"mean": _f(np.mean(v)), "sd": _f(np.std(v, ddof=1)) if len(v) > 1 else None}
    return out
