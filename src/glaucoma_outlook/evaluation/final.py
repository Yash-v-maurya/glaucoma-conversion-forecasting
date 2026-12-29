"""Final models: fit once on all UWHVF development rows, apply the M6 artefacts, and predict the
held-back cohorts (the locked UWHVF test set and Rotterdam). Nothing here is tuned on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.calibration import conformal as CF
from glaucoma_outlook.calibration.probability import Calibrator
from glaucoma_outlook.cohort.splits import EXTERNAL, SPLIT_DATASET
from glaucoma_outlook.models import onset_gru as OG
from glaucoma_outlook.models import progression_models as PM

TEST = f"{SPLIT_DATASET}_test"
COHORTS = (TEST, *EXTERNAL)  # held-back cohorts, scored once
COMPARATORS = ("logistic", "anchor_mtd")  # simpler onset scores reported alongside
# Deep-learning comparison on the held-back cohorts (added 27 Nov 2026, after their first
# scoring): the GRUs that lost the development selection, fitted like a shipped model would be.
# Reported next to the selected models; nothing shipped depends on it.
DEEP = {"onset": "gru", "progression": "rate_gru"}


def gru_onset(
    dev: pd.DataFrame, target: pd.DataFrame, series, horizons, cfg: OG.OnsetGRUConfig | None = None
) -> dict[float, np.ndarray]:
    """Survival GRU fitted on all development rows; risk per horizon for the target rows."""
    cfg = cfg or OG.OnsetGRUConfig()
    model, std, _ = OG.fit(dev, series, cfg)
    return OG.predict(model, std, target, series, cfg, horizons)


def rate_gru_forecast(
    rows: pd.DataFrame, is_dev: np.ndarray, series, eyes, cfg: PM.RateGRUConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Rate GRU fitted on the development rows: (forecast, Laplace scale) for the other rows."""
    cfg = cfg or PM.RateGRUConfig()
    st_all = PM.static_features(rows, series, eyes)
    net, std, _ = PM.fit_rate_gru(rows[is_dev], st_all[is_dev], series, cfg)
    return PM.predict_rate_gru(
        net,
        std,
        rows[~is_dev].reset_index(drop=True),
        st_all[~is_dev].reset_index(drop=True),
        series,
        cfg,
    )


def cohort_of(df: pd.DataFrame, folds: dict[str, str]) -> np.ndarray:
    """'dev' | '<split>_test' | external dataset name, per row."""
    out = np.where(df["dataset"].isin(EXTERNAL), df["dataset"], "dev").astype(object)
    split = df["dataset"] == SPLIT_DATASET
    out[split.to_numpy() & (df["patient_id"].map(folds) == "test").to_numpy()] = TEST
    return out


def onset_final(
    dev: pd.DataFrame, target: pd.DataFrame, artefacts: dict, series, ocfg: BO.OnsetConfig
) -> pd.DataFrame:
    """Per target row: raw score, calibrated probability and flag per horizon, plus comparators."""
    out = target[["eye_id", "anchor_visit"]].copy()
    cache: dict[str, dict] = {}

    def scores(method: str) -> dict:
        if method not in cache:
            if method == "gru":
                cache[method] = gru_onset(dev, target, series, ocfg.horizons)
            else:
                cache[method] = BO.fit_predict(method, dev, target, ocfg)
        return cache[method]

    for key, art in artefacts.items():
        h = float(key.rstrip("y"))
        raw = scores(art["model"])[h]
        out[f"raw_{key}"] = raw
        out[f"p_{key}"] = Calibrator.from_dict(art["calibrator"])(raw)
        out[f"flag_{key}"] = raw >= art["flag"]["tau"]
        for c in COMPARATORS:
            out[f"{c}_{key}"] = scores(c)[h]
    return out


def progression_final(
    rows: pd.DataFrame, is_dev: np.ndarray, series, eyes, artefacts: dict
) -> pd.DataFrame:
    """Per target forecast row: prediction, predictive SD, eye slope and band half-widths."""
    dev, target = rows[is_dev], rows[~is_dev].reset_index(drop=True)
    model = artefacts["model"]
    lmm = PM.LinearMixedModel().fit(series, sorted(dev["eye_id"].unique()))
    full = lmm.predict_full(target, series)
    pred, sd = full["pred"].to_numpy(), full["sd"].to_numpy()
    if model == "rate_gru":
        pred, scale = rate_gru_forecast(rows, is_dev, series, eyes)
        sd = scale * np.sqrt(2)
    elif model != "lmm":  # a baseline forecaster shipped
        pred, sd = target[model].to_numpy(), np.ones(len(target))
    out = target.copy()
    out["pred"], out["sd"], out["slope"] = pred, sd, full["slope"].to_numpy()
    bands = CF.MondrianBands.from_dict(artefacts["bands"])
    keys = CF.groups(
        out["last_value"].to_numpy(), out["slope"].to_numpy(), out["horizon"].to_numpy()
    )
    for c in keys:
        out[c] = keys[c].to_numpy()
    for lv in bands.levels:
        out[f"half_{lv:g}"] = bands.half_width(sd, keys, lv)
    return out
