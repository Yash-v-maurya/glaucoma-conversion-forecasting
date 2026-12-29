"""A small engine built in memory (toy forest, real-sized mixed model) and synthetic eyes."""

from __future__ import annotations

import numpy as np
from sksurv.util import Surv

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.calibration.conformal import MondrianBands
from glaucoma_outlook.cohort.criterion import field_loss
from glaucoma_outlook.data.grid import BLIND_IDX, TESTED_IDX, loc_index
from glaucoma_outlook.engine.build import guard_limits
from glaucoma_outlook.engine.outlook import Engine, native_order
from glaucoma_outlook.models.progression_models import LinearMixedModel

# Rounded from the real development fit (27 Nov 2026).
LMM = {"beta": [-9.1, -0.25], "G": [[37.7, -0.36], [-0.36, 0.26]], "s2": 4.3}
ARC = [loc_index(x, 15) for x in (-9, -3, 3)] + [loc_index(-15, 9), loc_index(-9, 9)]


def _q(scale: float) -> dict:
    return {"0.5": 0.7 * scale, "0.8": 1.3 * scale, "0.9": 1.7 * scale, "0.95": 2.1 * scale}


BANDS = {
    "levels": [0.5, 0.8, 0.9, 0.95], "min_n": 100,
    "quantiles": {"all": _q(1.0), "slow": _q(0.9), "fast": _q(1.4), "advanced|slow": _q(1.2)},
    "n": {"all": 1000, "slow": 900, "fast": 100, "advanced|slow": 300},
}  # fmt: skip


def field_series(seed: int, n: int | None = None, cluster: bool | None = None):
    """(years, canonical TD (n, 54)) of one synthetic eye. A cluster deepens over time if set."""
    rng = np.random.default_rng(seed)
    n = n or int(rng.integers(3, 9))
    years = np.r_[0.0, np.cumsum(rng.uniform(0.3, 1.5, n - 1))]
    base = rng.uniform(-6, 1) + rng.normal(0, 1.2, 54)
    td = base[None] + rng.normal(0, 0.8, (n, 54))
    if cluster if cluster is not None else rng.random() < 0.5:
        depth = rng.uniform(4, 16)
        td[:, ARC] -= depth * np.linspace(rng.uniform(0, 0.6), 1, n)[:, None]
    td = np.clip(td, -30, 5)
    td[:, list(BLIND_IDX)] = np.nan
    return years, td


def history(years, td, eye: str = "R", age: float | None = 60.0, sex: str = "unknown") -> dict:
    """EyeHistory dict from canonical TD (left eyes are written in their printed order)."""
    order = native_order(eye)
    visits = [
        {"years": float(t), "age": None if age is None else age + float(t),
         "td": [None if np.isnan(v) else float(v) for v in row[order]]}
        for t, row in zip(years, td, strict=True)
    ]  # fmt: skip
    return {"eye": eye, "sex": sex, "visits": visits}


def toy_engine(n_eyes: int = 300, trees: int = 30, seed: int = 0) -> Engine:
    """Forest fitted on synthetic at-risk eyes whose risk rises as the field gets worse."""
    rng = np.random.default_rng(seed)
    rows, times, events = [], [], []
    for k in range(n_eyes):
        years, td = field_series(seed * 10_000 + k, cluster=False)
        full = td.copy()
        tested = full[:, list(TESTED_IDX)]
        flags = field_loss(full)
        a = len(years) - 1
        f = BO.anchor_features(years, tested.mean(axis=1), tested, flags,
                               60 + years, "unknown", "R", a)  # fmt: skip
        rows.append([f[c] for c in BO.FEATURES])
        hazard = 0.05 * np.exp(-0.5 * f["mtd"])
        times.append(float(rng.exponential(1 / hazard)) + 0.1)
        events.append(bool(rng.random() < 0.8))
    x = np.array(rows, float)
    rsf = BO.make_rsf(BO.OnsetConfig(rsf_trees=trees)).fit(x, Surv.from_arrays(events, times))
    risk = {h: 1 - BO._surv_at(rsf.predict_survival_function(x), h) for h in (2.0, 3.0)}
    onset = {f"{h:g}y": {"tau": float(np.quantile(r, 0.4)), "high": float(np.quantile(r, 0.9))}
             for h, r in risk.items()}  # fmt: skip
    return Engine(
        rsf=rsf, median=np.nanmedian(x, axis=0), onset=onset,
        lmm=LinearMixedModel.from_dict(LMM), bands=MondrianBands.from_dict(BANDS),
        guard_max=guard_limits(rsf), version="toy",
    )  # fmt: skip
