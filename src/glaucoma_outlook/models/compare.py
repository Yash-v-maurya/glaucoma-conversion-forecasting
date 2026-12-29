"""Paired model-vs-baseline comparison with a patient-cluster bootstrap.

Rows from one patient are correlated (two eyes, many landmarks), so we resample *patients*.
A model counts as better only if the 95 % interval of (model - baseline) improvement excludes 0.
A tie goes to the simpler baseline (evidence picks the model, BRAIN rule 7). The formal
corrected tests (Nadeau-Bengio, Holm) are M7.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def cluster_bootstrap(
    groups: np.ndarray,
    stat: Callable[[np.ndarray], float],
    *,
    n_boot: int = 1000,
    seed: int = 20261117,
) -> dict:
    """Estimate on all rows plus a percentile 95 % CI from resampling groups."""
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        reps.append(stat(np.concatenate([members[k] for k in pick])))
    reps = np.asarray([r for r in reps if np.isfinite(r)])
    est = float(stat(np.arange(len(groups))))
    if not len(reps) or not np.isfinite(est):
        return {"estimate": None if not np.isfinite(est) else round(est, 4), "ci95": None}
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"estimate": round(est, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def auroc_gain(y, model, base, groups, **kw) -> dict:
    """model AUROC - baseline AUROC (positive = model better)."""
    y, model, base = map(np.asarray, (y, model, base))
    return cluster_bootstrap(groups, lambda i: _auc(y[i], model[i]) - _auc(y[i], base[i]), **kw)


def brier_gain(y, model, base, groups, **kw) -> dict:
    """baseline Brier - model Brier (positive = model better)."""
    y, model, base = (np.asarray(a, float) for a in (y, model, base))
    d = (base - y) ** 2 - (model - y) ** 2
    return cluster_bootstrap(groups, lambda i: float(d[i].mean()), **kw)


def mae_gain(truth, model, base, groups, **kw) -> dict:
    """baseline MAE - model MAE in dB (positive = model better)."""
    truth, model, base = (np.asarray(a, float) for a in (truth, model, base))
    d = np.abs(base - truth) - np.abs(model - truth)
    return cluster_bootstrap(groups, lambda i: float(d[i].mean()), **kw)


def better(gain: dict) -> bool:
    return gain["ci95"] is not None and gain["ci95"][0] > 0


def auroc_ci(y, score, groups, **kw) -> dict:
    """AUROC with a patient-bootstrap 95 % CI."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    return cluster_bootstrap(groups, lambda i: _auc(y[i], score[i]), **kw)


def mae_ci(err, groups, **kw) -> dict:
    """MAE with a patient-bootstrap 95 % CI."""
    a = np.abs(np.asarray(err, dtype=float))
    return cluster_bootstrap(groups, lambda i: float(a[i].mean()), **kw)
