"""Mondrian split-conformal bands for MTD forecasts (fixes E3: bands that under-cover fast eyes).

Score = |truth - forecast| / sd, with sd the model's own predictive SD. Calibration rows are
split into groups known at prediction time, severity (stage at the anchor) x speed (the eye's
estimated slope) x horizon bin, and each group gets its own quantile, so coverage holds
*within* each group, not only on average. A group with fewer than `min_n` calibration rows
falls back to severity x speed, then speed alone (speed drives coverage more than severity:
fast eyes are rare outside the advanced stage), then all rows.

Quantile with the finite-sample correction: the ceil((n + 1) * level)-th smallest score.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from glaucoma_outlook.cohort.cohorts import stage

LEVELS = (0.5, 0.8, 0.9, 0.95)
FAST_SLOPE = -1.0  # dB/yr; the eye's estimated slope at or below this counts as fast
HORIZON_EDGES = (1.0, 2.0, 3.0)  # bins (0,1], (1,2], (2,3], (3, inf)


def groups(anchor_mtd: np.ndarray, slope: np.ndarray, horizon: np.ndarray) -> pd.DataFrame:
    """Group keys, finest first: 'stage|speed|horizon', 'stage|speed', 'speed', 'all'."""
    st = stage(anchor_mtd)
    sp = np.where(np.asarray(slope, dtype=float) <= FAST_SLOPE, "fast", "slow")
    hb = np.searchsorted(HORIZON_EDGES, np.asarray(horizon, dtype=float), side="left")
    hl = np.array(["0-1y", "1-2y", "2-3y", "3-5y"])[hb]
    s2 = pd.Series(st).str.cat(pd.Series(sp), sep="|")
    return pd.DataFrame({"g3": s2.str.cat(pd.Series(hl), sep="|"), "g2": s2, "g1": sp,
                         "g0": "all"})  # fmt: skip


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * level)
    return float(s[k - 1]) if k <= len(s) else float("inf")


class MondrianBands:
    def __init__(self, levels: tuple[float, ...] = LEVELS, min_n: int = 100):
        self.levels, self.min_n = levels, min_n

    def fit(self, truth, pred, sd, keys: pd.DataFrame) -> MondrianBands:
        score = np.abs(np.asarray(truth) - np.asarray(pred)) / np.asarray(sd)
        self.q: dict[str, dict[str, float]] = {}
        self.n: dict[str, int] = {}
        for col in ("g3", "g2", "g1", "g0"):
            for g, idx in (
                pd.Series(range(len(score))).groupby(keys[col].to_numpy()).indices.items()
            ):
                if len(idx) >= self.min_n or col == "g0":
                    self.n[g] = len(idx)
                    self.q[g] = {
                        f"{lv:g}": conformal_quantile(score[idx], lv) for lv in self.levels
                    }
        return self

    def group_used(self, keys: pd.DataFrame) -> np.ndarray:
        """The finest group with its own quantile, per row."""
        out = keys["g0"].to_numpy(dtype=object).copy()
        for col in ("g1", "g2", "g3"):
            k = keys[col].to_numpy()
            has = np.array([g in self.q for g in k])
            out[has] = k[has]
        return out

    def half_width(self, sd, keys: pd.DataFrame, level: float) -> np.ndarray:
        used = self.group_used(keys)
        q = np.array([self.q[g][f"{level:g}"] for g in used])
        return q * np.asarray(sd, dtype=float)

    @classmethod
    def from_dict(cls, d: dict) -> MondrianBands:
        b = cls(tuple(d["levels"]), d["min_n"])
        b.q, b.n = d["quantiles"], d["n"]
        return b

    def to_dict(self) -> dict:
        return {"levels": list(self.levels), "min_n": self.min_n, "fast_slope": FAST_SLOPE,
                "horizon_edges": list(HORIZON_EDGES), "quantiles": self.q, "n": self.n}  # fmt: skip


def coverage_table(
    truth, pred, half: dict[float, np.ndarray], by: np.ndarray, eye: np.ndarray | None = None
) -> dict:
    """Coverage per level, overall and per group label in `by` (+ distinct eyes if given)."""
    err = np.abs(np.asarray(truth) - np.asarray(pred))
    by = np.asarray(by)
    eye = np.asarray(eye) if eye is not None else None

    def cov(mask):
        return {f"{lv:g}": round(float((err[mask] <= h[mask]).mean()), 4) for lv, h in half.items()}

    def row(mask):
        r = {"n": int(mask.sum())}
        if eye is not None:
            r["eyes"] = len(set(eye[mask]))
        return r | cov(mask)

    out = {"all": row(np.ones(len(err), bool))}
    for g in sorted(set(by)):
        out[g] = row(by == g)
    return out
