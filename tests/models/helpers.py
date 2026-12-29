"""Synthetic eyes and rows for M5 tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from glaucoma_outlook.data.grid import TESTED_IDX
from glaucoma_outlook.data.schema import TD_COLS
from glaucoma_outlook.models.sequences import eye_series
from tests.cohort.helpers import visits as make_visits

TESTED_TD = [TD_COLS[i] for i in TESTED_IDX]


def noisy(v: pd.DataFrame, sd: float = 0.7, seed: int = 0) -> pd.DataFrame:
    """Add test-retest noise to TD (and keep mtd = mean TD, as the schema requires)."""
    v = v.copy()
    rng = np.random.default_rng(seed)
    v[TESTED_TD] += rng.normal(0, sd, (len(v), len(TESTED_TD)))
    v["mtd"] = v[TESTED_TD].mean(axis=1)
    return v


def onset_rows(n_eyes: int = 16, seed: int = 0):
    """Feature-style rows + series where onset happens early iff the field is depressed."""
    from glaucoma_outlook.baselines.onset import FEATURES

    rng = np.random.default_rng(seed)
    spec, rows = {}, []
    for i in range(n_eyes):
        bad = i % 2 == 0
        spec[f"{i}:R"] = [(t, -4.0 if bad else 0.0) for t in range(4)]
    series = eye_series(noisy(make_visits(spec), seed=seed))
    for i in range(n_eyes):
        bad = i % 2 == 0
        r = dict.fromkeys(FEATURES, 0.0) | {
            "eye_id": f"toy:{i}:R", "patient_id": f"toy:{i}", "anchor_visit": 3,
            "mtd": -4.0 if bad else 0.0, "time": 0.8 if bad else 4.0, "event": bad,
            "y_2y": int(bad), "m_2y": 1, "y_3y": int(bad), "m_3y": 1,
        }  # fmt: skip
        r["age"] = 60 + rng.normal()
        rows.append(r)
    return pd.DataFrame(rows), series
