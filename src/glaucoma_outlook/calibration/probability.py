"""Probability calibration (none / Platt / isotonic) and how to measure it.

- **ECE**: expected calibration error over `n_bins` equal-frequency bins,
  sum_b (n_b / n) * |mean predicted_b - observed rate_b|.
- **Calibration intercept / slope**: logistic regression of the outcome on logit(p);
  perfect calibration gives intercept 0, slope 1 (slope < 1 = predictions too extreme).
- `calibration_ok` is the bar M8 uses before it may show a percentage instead of a tier.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
ECE_MAX = 0.03  # "calibration proven" needs ECE <= 0.03 ...
SLOPE_RANGE = (0.8, 1.2)  # ... and a calibration slope in this range
METHODS = ("none", "platt", "isotonic")  # simplest first


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrator:
    """Monotone map from a raw score in [0, 1] to a calibrated probability."""

    def __init__(self, method: str = "none"):
        if method not in METHODS:
            raise ValueError(f"unknown calibration method {method!r}")
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
        if self.method == "platt":
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
            self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
            self.x_, self.y_ = iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "platt":
            return 1 / (1 + np.exp(-(self.a * logit(p) + self.b)))
        if self.method == "isotonic":
            return np.interp(p, self.x_, self.y_)
        return p

    def to_dict(self) -> dict:
        d: dict = {"method": self.method}
        if self.method == "platt":
            d |= {"a": self.a, "b": self.b}
        elif self.method == "isotonic":
            d |= {"x": self.x_, "y": self.y_}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Calibrator:
        c = cls(d["method"])
        if c.method == "platt":
            c.a, c.b = d["a"], d["b"]
        elif c.method == "isotonic":
            c.x_, c.y_ = d["x"], d["y"]
        return c


def _bins(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency bin index per row (ties stay together)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, p, side="right")


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    b = _bins(p, n_bins)
    return [
        {"n": int((b == k).sum()), "mean_pred": round(float(p[b == k].mean()), 4),
         "observed": round(float(y[b == k].mean()), 4)}
        for k in np.unique(b)
    ]  # fmt: skip


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    rel = reliability(p, y, n_bins)
    n = sum(r["n"] for r in rel)
    return float(sum(r["n"] / n * abs(r["mean_pred"] - r["observed"]) for r in rel))


def intercept_slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], np.asarray(y, int))
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def summary(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:  # slope undefined; report what we can
        icpt = slope = float("nan")
    else:
        icpt, slope = intercept_slope(p, y)
    e = ece(p, y, n_bins)
    return {
        "n": len(y),
        "prevalence": round(float(y.mean()), 4),
        "mean_pred": round(float(p.mean()), 4),
        "brier": round(float(((p - y) ** 2).mean()), 4),
        "ece": round(e, 4),
        "cal_intercept": None if np.isnan(icpt) else round(icpt, 3),
        "cal_slope": None if np.isnan(slope) else round(slope, 3),
        "calibration_ok": bool(e <= ECE_MAX and SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1]),
        "reliability": reliability(p, y, n_bins),
    }
