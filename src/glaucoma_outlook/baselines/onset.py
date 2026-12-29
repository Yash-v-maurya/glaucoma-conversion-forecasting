"""Onset baselines on the at-risk pathway (onset cohort, one row per landmark).

Features use only tests 0..anchor. Labels come from M3: for horizon H, rows with `m_H = 0`
(censored) are never used as negatives; classifiers train and are scored on `m_H = 1` rows only.
Survival models (Cox, RSF) train on every row with time = onset time (event) or the last
onset-free test (censored), measured from the anchor, and predict risk = 1 - S(H).

Probabilities are *not* re-weighted (no class weights): the legacy 20x up-weighting made
scores look like chances when they were not (E2). Calibration is checked in M6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from glaucoma_outlook.baselines import metrics as M
from glaucoma_outlook.baselines.trend import ols
from glaucoma_outlook.cohort.cohorts import hcol
from glaucoma_outlook.cohort.criterion import last_onset_free
from glaucoma_outlook.data.grid import TESTED_IDX, hemifield
from glaucoma_outlook.data.schema import TD_COLS

FEATURES = [
    "age", "sex_M", "sex_F", "sex_unknown", "eye_L", "n_tests", "years_followed",
    "mtd", "mtd_mean", "mtd_slope", "td_sd", "td_min", "n_td_le_minus5",
    "sup_mean", "inf_mean", "hemi_diff", "n_prior_loss_tests",
]  # fmt: skip
SCORES = ("anchor_mtd", "mtd_slope")  # unfitted: AUROC / AUPRC only
CLASSIFIERS = ("logistic", "gbm")
SURVIVAL = ("cox", "rsf")
METHODS = SCORES + CLASSIFIERS + SURVIVAL

_TD = [TD_COLS[i] for i in TESTED_IDX]
_SUP = np.array([hemifield(i) == "superior" for i in TESTED_IDX])


class OnsetConfig(BaseModel, frozen=True):
    horizons: tuple[float, ...] = (2.0, 3.0)
    logistic_c: float = 1.0
    cox_alpha: float = 0.1  # ridge penalty
    gbm_max_iter: int = 200
    rsf_trees: int = 300
    rsf_min_leaf: int = 15
    rsf_max_features: str | float = "sqrt"  # share of features tried per split
    seed: int = 20261117


# ------------------------------------------------------------------------------ data
def anchor_features(
    t: np.ndarray,
    mtd: np.ndarray,
    td: np.ndarray,
    flags: np.ndarray,
    ages: np.ndarray,
    sex: str,
    eye: str,
    a: int,
) -> dict:
    """FEATURES of one eye at anchor test `a`, from tests 0..a only. `td` holds the 52 tested
    points (TESTED_IDX order). Shared by training (`features`) and the outlook engine."""
    sup, inf = td[a, _SUP].mean(), td[a, ~_SUP].mean()
    return {
        "age": ages[a], "sex_M": sex == "M", "sex_F": sex == "F",
        "sex_unknown": sex == "unknown", "eye_L": eye == "L",
        "n_tests": a + 1, "years_followed": t[a],
        "mtd": mtd[a], "mtd_mean": mtd[: a + 1].mean(),
        "mtd_slope": ols(t[: a + 1], mtd[: a + 1])[0],
        "td_sd": td[a].std(), "td_min": td[a].min(),
        "n_td_le_minus5": int((td[a] <= -5).sum()),
        "sup_mean": sup, "inf_mean": inf, "hemi_diff": sup - inf,
        "n_prior_loss_tests": int(flags[:a].sum()),
    }  # fmt: skip


def features(
    landmarks: pd.DataFrame, visits: pd.DataFrame, visit_labels: pd.DataFrame, eyes: pd.DataFrame
) -> pd.DataFrame:
    """Landmark rows + FEATURES + survival target (`time`, `event`) from the anchor."""
    v = visits.merge(visit_labels[["eye_id", "visit", "field_loss"]], on=["eye_id", "visit"])
    v = v[v["eye_id"].isin(landmarks["eye_id"])].sort_values(["eye_id", "visit"])
    meta = eyes.set_index("eye_id")
    rows = []
    for eye_id, g in v.groupby("eye_id", sort=False):
        t, mtd = g["time_years"].to_numpy(), g["mtd"].to_numpy()
        td, flags = g[_TD].to_numpy(), g["field_loss"].to_numpy()
        ages = g["age_years"].to_numpy()
        e = meta.loc[eye_id]
        free = last_onset_free(flags)
        end = e["onset_time"] if pd.notna(e["onset_time"]) else t[free]
        for a in landmarks.loc[landmarks["eye_id"] == eye_id, "anchor_visit"]:
            rows.append(
                {"eye_id": eye_id, "anchor_visit": a}
                | anchor_features(t, mtd, td, flags, ages, e["sex"], e["eye"], a)
                | {"time": float(end - t[a]), "event": pd.notna(e["onset_time"])}
            )
    f = pd.DataFrame(rows)
    f[FEATURES] = f[FEATURES].astype(float)
    return landmarks.merge(f, on=["eye_id", "anchor_visit"], validate="1:1")


# ------------------------------------------------------------------------------ models
def _surv_at(fns, h: float) -> np.ndarray:
    """S(h) from sksurv step functions; 1 before the first event time, last value after."""
    out = []
    for fn in fns:
        i = np.searchsorted(fn.x, h, side="right") - 1
        out.append(1.0 if i < 0 else float(fn.a * fn.y[i] + fn.b))
    return np.array(out)


def train_medians(train: pd.DataFrame) -> np.ndarray:
    """Per-feature training medians; they fill a rare missing value (age)."""
    return np.nanmedian(train[FEATURES].to_numpy(dtype=float), axis=0)


def design(df: pd.DataFrame, med: np.ndarray) -> np.ndarray:
    a = df[FEATURES].to_numpy(dtype=float)
    return np.where(np.isnan(a), med, a)


def fit_rsf(train: pd.DataFrame, cfg: OnsetConfig) -> tuple[RandomSurvivalForest, np.ndarray]:
    """The RSF exactly as `fit_predict("rsf", ...)` fits it, plus the medians for `design`."""
    med = train_medians(train)
    y = Surv.from_arrays(event=train["event"].to_numpy(bool), time=train["time"].to_numpy())
    return make_rsf(cfg).fit(design(train, med), y), med


def make_rsf(cfg: OnsetConfig) -> RandomSurvivalForest:
    """The random survival forest used in CV, the final evaluation and the engine."""
    return RandomSurvivalForest(
        n_estimators=cfg.rsf_trees, min_samples_leaf=cfg.rsf_min_leaf,
        max_features=cfg.rsf_max_features, n_jobs=-1, random_state=cfg.seed,
    )  # fmt: skip


def fit_predict(
    method: str, train: pd.DataFrame, test: pd.DataFrame, cfg: OnsetConfig
) -> dict[float, np.ndarray]:
    """Scores for `test` at each horizon (probabilities except for the unfitted SCORES)."""
    hs = cfg.horizons
    if method == "anchor_mtd":
        return dict.fromkeys(hs, -test["mtd"].to_numpy())
    if method == "mtd_slope":
        return dict.fromkeys(hs, -test["mtd_slope"].to_numpy())
    med = train_medians(train)
    xtr, xte = design(train, med), design(test, med)
    if method in CLASSIFIERS:
        out = {}
        for h in hs:
            known = train[hcol("m", h)].to_numpy() == 1
            y = train.loc[known, hcol("y", h)].to_numpy()
            if len(np.unique(y)) < 2:
                out[h] = np.full(len(test), y.mean() if len(y) else 0.0)
                continue
            if method == "logistic":
                clf = make_pipeline(
                    StandardScaler(), LogisticRegression(C=cfg.logistic_c, max_iter=5000)
                )
            else:
                clf = HistGradientBoostingClassifier(
                    max_depth=3, learning_rate=0.05, max_iter=cfg.gbm_max_iter,
                    l2_regularization=1.0, random_state=cfg.seed,
                )  # fmt: skip
            clf.fit(xtr[known], y)
            out[h] = clf.predict_proba(xte)[:, 1]
        return out
    if method in SURVIVAL:
        y = Surv.from_arrays(event=train["event"].to_numpy(bool), time=train["time"].to_numpy())
        if method == "cox":
            model = make_pipeline(StandardScaler(), CoxPHSurvivalAnalysis(alpha=cfg.cox_alpha))
        else:
            model = make_rsf(cfg)
        model.fit(xtr, y)
        fns = model.predict_survival_function(xte)
        return {h: 1.0 - _surv_at(fns, h) for h in hs}
    raise ValueError(f"unknown method {method!r}")


# ------------------------------------------------------------------------------ CV
def cross_validate(
    df: pd.DataFrame, cfg: OnsetConfig, methods: tuple[str, ...] = METHODS
) -> tuple[dict, pd.DataFrame]:
    """Leave-one-fold-out over the `fold` column. Returns (results, out-of-fold predictions)."""
    folds = sorted(df["fold"].unique())
    oof = df[["dataset", "patient_id", "eye_id", "anchor_visit", "fold"]].copy()
    per: dict = {m: {h: [] for h in cfg.horizons} for m in methods}
    for f in folds:
        tr, te = df[df["fold"] != f], df[df["fold"] == f]
        if set(tr["patient_id"]) & set(te["patient_id"]):
            raise AssertionError("patient in both train and test fold")
        for m in methods:
            pred = fit_predict(m, tr, te, cfg)
            for h in cfg.horizons:
                oof.loc[te.index, f"{m}_{h:g}y"] = pred[h]
                known = te[hcol("m", h)].to_numpy() == 1
                per[m][h].append(
                    M.binary(te.loc[known, hcol("y", h)], pred[h][known], is_prob=m not in SCORES)
                )
    results: dict = {}
    for m in methods:
        results[m] = {}
        for h in cfg.horizons:
            known = df[hcol("m", h)].to_numpy() == 1
            pooled = M.binary(
                df.loc[known, hcol("y", h)], oof.loc[known, f"{m}_{h:g}y"], is_prob=m not in SCORES
            )
            pooled["folds"] = M.fold_summary(per[m][h], ("auroc", "auprc", "brier"))
            results[m][f"{h:g}y"] = pooled
    return results, oof
