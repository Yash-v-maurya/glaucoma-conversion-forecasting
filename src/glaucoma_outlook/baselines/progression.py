"""Progression baselines on the glaucoma pathway (progression cohort).

1. **MTD forecast.** For each eye and each anchor test `a` on the glaucoma pathway
   (a >= entry_visit) with >= `min_context` tests up to `a`, forecast the mean TD of every later
   test up to `max_horizon` years ahead, using only tests 0..a:
   - `last_value`: mtd at the anchor;
   - `context_mean`: mean mtd of the last `window` tests;
   - `linear_trend`: OLS line through all tests 0..a, extrapolated.
2. **PoPLR as a progression test.** One row per eye: PoPLR on the first tests (>= `poplr_context`,
   on the glaucoma pathway) predicts whether the *later, separate* tests fall fast
   (OLS mtd slope <= `fast_slope` dB/yr over >= `min_future` tests spanning >= `min_future_years`).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from glaucoma_outlook.baselines import metrics as M
from glaucoma_outlook.baselines.trend import ols, poplr
from glaucoma_outlook.data.grid import TESTED_IDX
from glaucoma_outlook.data.schema import SENS_COLS

FORECASTERS = ("last_value", "context_mean", "linear_trend")
SENS_TESTED = [SENS_COLS[i] for i in TESTED_IDX]
POPLR_COLS = [
    "dataset", "patient_id", "eye_id", "anchor_visit", "n_context", "future_tests",
    "future_years", "future_slope", "fast", "poplr_p", "poplr_s", "poplr_exact", "md_slope",
    "anchor_mtd",
]  # fmt: skip


class ProgressionConfig(BaseModel, frozen=True):
    min_context: int = Field(default=3, ge=2)
    window: int = Field(default=3, ge=1)
    max_horizon: float = 5.0
    horizon_bins: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)  # upper edges, years
    poplr_context: int = Field(default=5, ge=3)
    min_future: int = Field(default=3, ge=2)
    min_future_years: float = 2.0
    fast_slope: float = -1.0  # dB/yr
    poplr_alpha: float = 0.05
    max_perm: int = 5000
    seed: int = 20261117


def _eyes(visits: pd.DataFrame, eyes: pd.DataFrame) -> Iterator[tuple[pd.Series, pd.DataFrame]]:
    """(eye row, its visits sorted by visit) for every progression-cohort eye."""
    pc = eyes[eyes["in_progression_cohort"]].set_index("eye_id")
    v = visits[visits["eye_id"].isin(pc.index)].sort_values(["eye_id", "visit"])
    for eye_id, g in v.groupby("eye_id", sort=True):
        yield pc.loc[eye_id], g


def forecast_rows(visits: pd.DataFrame, eyes: pd.DataFrame, cfg: ProgressionConfig) -> pd.DataFrame:
    """One row per (eye, anchor, target) with the truth and every forecaster's prediction."""
    out = []
    for e, g in _eyes(visits, eyes):
        t, mtd = g["time_years"].to_numpy(), g["mtd"].to_numpy()
        first = max(int(e["entry_visit"]), cfg.min_context - 1)
        for a in range(first, len(t) - 1):
            j = np.arange(a + 1, len(t))
            j = j[t[j] - t[a] <= cfg.max_horizon]
            if not len(j):
                continue
            slope, icpt = ols(t[: a + 1], mtd[: a + 1])
            out.append(
                pd.DataFrame(
                    {
                        "dataset": e["dataset"],
                        "patient_id": e["patient_id"],
                        "eye_id": e.name,
                        "anchor_visit": a,
                        "target_visit": j,
                        "horizon": t[j] - t[a],
                        "truth": mtd[j],
                        "last_value": mtd[a],
                        "context_mean": mtd[max(0, a - cfg.window + 1) : a + 1].mean(),
                        "linear_trend": icpt + slope * t[j],
                    }
                )
            )
    cols = ["dataset", "patient_id", "eye_id", "anchor_visit", "target_visit", "horizon",
            "truth", *FORECASTERS]  # fmt: skip
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def _bins(cfg: ProgressionConfig) -> list[tuple[float, float]]:
    edges = (0.0, *cfg.horizon_bins)
    return list(itertools.pairwise(edges))


def evaluate_forecasts(rows: pd.DataFrame, cfg: ProgressionConfig) -> dict:
    """Pooled metrics (overall and by horizon bin) plus mean/SD over the `fold` column."""
    out: dict = {"rows": len(rows), "eyes": int(rows["eye_id"].nunique()), "methods": {}}
    for m in FORECASTERS:
        err = (rows[m] - rows["truth"]).to_numpy()
        res = M.regression(err, rows["eye_id"].to_numpy())
        res["by_horizon"] = {
            f"{lo:g}-{hi:g}y": M.regression(err[(rows["horizon"] > lo) & (rows["horizon"] <= hi)])
            for lo, hi in _bins(cfg)
        }
        if "fold" in rows:
            per = [M.regression(err[rows["fold"] == f]) for f in sorted(rows["fold"].unique())]
            res["folds"] = M.fold_summary(per, ("mae", "rmse", "bias"))
        out["methods"][m] = res
    return out


def poplr_rows(visits: pd.DataFrame, eyes: pd.DataFrame, cfg: ProgressionConfig) -> pd.DataFrame:
    """One row per eligible eye: PoPLR and MTD slope on the context, the later slope and label."""
    out = []
    for e, g in _eyes(visits, eyes):
        t, mtd = g["time_years"].to_numpy(), g["mtd"].to_numpy()
        sens = g[SENS_TESTED].to_numpy()
        a = max(int(e["entry_visit"]), cfg.poplr_context - 1)
        fut = np.arange(a + 1, len(t))
        if len(fut) < cfg.min_future or t[-1] - t[fut[0]] < cfg.min_future_years:
            continue
        pr = poplr(t[: a + 1], sens[: a + 1], max_perm=cfg.max_perm, seed=cfg.seed)
        fut_slope = float(ols(t[fut], mtd[fut])[0])
        out.append(
            {
                "dataset": e["dataset"],
                "patient_id": e["patient_id"],
                "eye_id": e.name,
                "anchor_visit": a,
                "n_context": a + 1,
                "future_tests": len(fut),
                "future_years": float(t[-1] - t[fut[0]]),
                "future_slope": fut_slope,
                "fast": fut_slope <= cfg.fast_slope,
                "poplr_p": pr.p,
                "poplr_s": pr.s,
                "poplr_exact": pr.exact,
                "md_slope": float(ols(t[: a + 1], mtd[: a + 1])[0]),
                "anchor_mtd": float(mtd[a]),
            }
        )
    return pd.DataFrame(out, columns=POPLR_COLS)


def evaluate_poplr(rows: pd.DataFrame, cfg: ProgressionConfig) -> dict:
    """How well context-only scores pick the eyes that later fall fast."""
    if rows.empty:
        return {"eyes": 0}
    y = rows["fast"].to_numpy()
    return {
        "eyes": len(rows),
        "fast_definition": f"later mtd slope <= {cfg.fast_slope:g} dB/yr",
        "scores": {
            "poplr": M.binary(y, -np.log10(rows["poplr_p"]), is_prob=False),
            "md_slope": M.binary(y, -rows["md_slope"], is_prob=False),
            "anchor_mtd": M.binary(y, -rows["anchor_mtd"], is_prob=False),
        },
        f"poplr_p_below_{cfg.poplr_alpha:g}": M.decision(y, rows["poplr_p"] < cfg.poplr_alpha),
    }
