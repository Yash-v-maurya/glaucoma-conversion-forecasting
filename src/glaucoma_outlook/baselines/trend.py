"""Ordinary least-squares trends and PoPLR (O'Leary et al., IOVS 2012).

PoPLR = Permutation of Pointwise Linear Regression. For each of the 52 tested points, regress
sensitivity on time and take the one-sided p-value for a *negative* slope. Combine them with
Fisher's statistic S = -sum(ln p). Repeat for every re-ordering of the tests (the times stay
fixed, the fields are shuffled); the PoPLR p-value is the share of orderings whose S is at least
the observed one (the observed order is one of them, so p >= 1 / n_perm). A small p means the
series worsens more consistently than its own shuffles.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

P_FLOOR = 1e-12  # a perfect fit gives p = 0; floor it so S stays finite


def ols(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(slope, intercept) of y on t. `y` is (n,) or (n, k); needs >= 2 distinct times."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    tc = t - t.mean()
    sxx = float(tc @ tc)
    if len(t) < 2 or sxx == 0:
        raise ValueError("a trend needs at least 2 distinct times")
    slope = tc @ (y - y.mean(axis=0)) / sxx
    return slope, y.mean(axis=0) - slope * t.mean()


def pointwise_pvalues(times: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slopes and one-sided (decline) p-values for many time orderings at once.

    times: (P, n), one ordering of the test times per row; y: (n, k) values per test and point.
    Returns (slopes, p), each (P, k). A constant point has slope 0 and p = 0.5.
    """
    n = y.shape[0]
    tc = times - times.mean(axis=1, keepdims=True)
    sxx = (tc**2).sum(axis=1)[:, None]
    yc = y - y.mean(axis=0)
    syy = (yc**2).sum(axis=0)[None, :]
    b = (tc @ yc) / sxx
    se = np.sqrt(np.maximum(syy - b**2 * sxx, 0.0) / (n - 2) / sxx)
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 1e-12, b / se, np.sign(b) * np.inf)
    tstat = np.where(np.abs(b) < 1e-12, 0.0, tstat)
    return b, stats.t.cdf(tstat, df=n - 2)


@dataclass(frozen=True)
class PoPLR:
    s: float  # observed Fisher statistic
    p: float  # permutation p-value, in [1 / n_perm, 1]
    n_perm: int  # orderings compared, including the observed one
    exact: bool  # True if every ordering was enumerated
    slopes: np.ndarray  # per-point slope, units of y per year


def poplr(t: np.ndarray, y: np.ndarray, *, max_perm: int = 5000, seed: int = 0) -> PoPLR:
    """PoPLR on one eye. t: (n,) test times in years; y: (n, k) sensitivities (k points).

    Enumerates all n! orderings when n! <= max_perm, else uses the observed order plus
    max_perm - 1 random orderings (seeded).
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(t)
    if n < 3:
        raise ValueError("PoPLR needs at least 3 tests")
    if y.ndim != 2 or y.shape[0] != n or np.isnan(y).any():
        raise ValueError("y must be (n_tests, n_points) without NaN")
    exact = math.factorial(n) <= max_perm
    if exact:
        perms = np.array(list(itertools.permutations(range(n))))  # identity comes first
    else:
        rng = np.random.default_rng(seed)
        perms = np.vstack([np.arange(n), [rng.permutation(n) for _ in range(max_perm - 1)]])
    b, p = pointwise_pvalues(t[perms], y)
    s = -np.log(np.maximum(p, P_FLOOR)).sum(axis=1)
    p_value = float(np.mean(s >= s[0] - 1e-9))
    return PoPLR(s=float(s[0]), p=p_value, n_perm=len(perms), exact=exact, slopes=b[0])
