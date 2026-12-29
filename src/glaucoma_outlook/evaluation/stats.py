"""Fold-level significance with the right corrections (fixes E8).

Plain paired tests on CV folds are over-confident: the training sets overlap, so fold results
are correlated. Nadeau & Bengio (2003) inflate the variance by (1/k + n_test/n_train) instead
of 1/k. With many comparisons, Holm's step-down method controls the family-wise error.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def nadeau_bengio(diffs: np.ndarray, n_train: float, n_test: float) -> dict:
    """Corrected resampled t-test of mean(diffs) != 0 (two-sided)."""
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    if k < 2:
        raise ValueError("needs at least 2 folds")
    mean, var = float(d.mean()), float(d.var(ddof=1))
    se = np.sqrt((1 / k + n_test / n_train) * var)
    if se == 0:
        t, p = (0.0, 1.0) if mean == 0 else (float(np.sign(mean) * np.inf), 0.0)
    else:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": round(mean, 4), "t": round(float(t), 3), "df": k - 1, "p": p}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (monotone, capped at 1), same keys."""
    keys = sorted(pvalues, key=pvalues.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out
