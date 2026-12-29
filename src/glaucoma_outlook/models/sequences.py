"""Visit sequences for the neural models.

Each landmark / forecast row is encoded from the tests up to its anchor only (never later):
the last `max_len` tests, right-padded, with per-test inputs

    td_1..52 / 10, mtd / 10, years since the previous test, years before the anchor (<= 0)

plus a `lengths` vector so the GRU stops at the last real test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from glaucoma_outlook.data.grid import TESTED_IDX
from glaucoma_outlook.data.schema import TD_COLS

_TD = [TD_COLS[i] for i in TESTED_IDX]
N_STEP = len(_TD) + 3


@dataclass(frozen=True)
class EyeSeries:
    t: np.ndarray  # (n,) years from first test
    mtd: np.ndarray  # (n,)
    td: np.ndarray  # (n, 52)
    age: np.ndarray  # (n,) may hold NaN


def eye_series(visits: pd.DataFrame, eye_ids: set[str] | None = None) -> dict[str, EyeSeries]:
    v = visits if eye_ids is None else visits[visits["eye_id"].isin(eye_ids)]
    out = {}
    for eye_id, g in v.sort_values(["eye_id", "visit"]).groupby("eye_id", sort=False):
        out[eye_id] = EyeSeries(
            g["time_years"].to_numpy(float),
            g["mtd"].to_numpy(float),
            g[_TD].to_numpy(float),
            g["age_years"].to_numpy(float),
        )
    return out


def encode(
    series: dict[str, EyeSeries], eye_id: np.ndarray, anchor: np.ndarray, max_len: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """(X, lengths): X is (N, max_len, N_STEP) float32, right-padded with zeros."""
    x = np.zeros((len(eye_id), max_len, N_STEP), np.float32)
    lengths = np.zeros(len(eye_id), np.int64)
    for i, (e, a) in enumerate(zip(eye_id, anchor, strict=True)):
        s = series[e]
        lo = max(0, int(a) + 1 - max_len)
        sl = slice(lo, int(a) + 1)
        t = s.t[sl]
        k = len(t)
        x[i, :k, : len(_TD)] = s.td[sl] / 10.0
        x[i, :k, -3] = s.mtd[sl] / 10.0
        x[i, 1:k, -2] = np.diff(t)
        x[i, :k, -1] = t - t[-1]
        lengths[i] = k
    return x, lengths


class Standardiser:
    """Column mean / SD fitted on training rows; NaN becomes the training mean (i.e. 0)."""

    def fit(self, a: np.ndarray) -> Standardiser:
        self.mu = np.nanmean(a, axis=0)
        sd = np.nanstd(a, axis=0)
        self.sd = np.where(sd > 1e-8, sd, 1.0)
        return self

    def __call__(self, a: np.ndarray) -> np.ndarray:
        z = (np.asarray(a, dtype=float) - self.mu) / self.sd
        return np.nan_to_num(z, nan=0.0).astype(np.float32)
