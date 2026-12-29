"""Nested cross-validation: every setting is chosen without seeing the outer fold it is scored on.

- **RSF:** for outer fold f, each grid setting is scored by inner CV over the other four folds
  (fit on three, predict the fourth; pooled AUROC averaged over the horizons). One fit that leaves
  out folds {f, g} serves both "outer f, inner g" and "outer g, inner f", so the search needs
  10 fits per setting instead of 20. The search uses fewer trees; the chosen setting is refitted
  with the full forest on all four folds and scores fold f.
- **GRUs:** each setting is trained once per outer fold with its usual early stopping on a
  patient-level validation share of the training folds. The setting with the lowest validation
  loss (the training objective, a proper scoring rule) predicts fold f.

Ties go to the default (first) setting.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.cohort.cohorts import hcol
from glaucoma_outlook.models import onset_gru as OG
from glaucoma_outlook.models import progression_models as PM
from glaucoma_outlook.models.compare import _auc


def mean_auroc(df: pd.DataFrame, pred: dict[float, np.ndarray], horizons) -> float:
    """Pooled AUROC on labelled rows, averaged over the horizons (NaN if undefined)."""
    vals = []
    for h in horizons:
        known = df[hcol("m", h)].to_numpy() == 1
        vals.append(_auc(df.loc[known, hcol("y", h)].to_numpy(), pred[h][known]))
    return float(np.mean(vals))


def _pick(scores: Sequence[float], higher_better: bool) -> int:
    s = np.asarray(scores, float)
    s = np.where(np.isfinite(s), s, -np.inf if higher_better else np.inf)
    best = s.max() if higher_better else s.min()
    return int(np.flatnonzero(np.isclose(s, best, rtol=0, atol=1e-12))[0])


# ------------------------------------------------------------------------------ RSF
def rsf_nested(
    feats: pd.DataFrame, base: BO.OnsetConfig, grid: Sequence[dict], search_trees: int
) -> tuple[pd.DataFrame, dict]:
    """Returns (out-of-fold tuned predictions `rsf_tuned_{h}y`, report)."""
    hs, folds = base.horizons, sorted(feats["fold"].unique())
    # inner[c][f]: predictions for the rows of folds != f, from fits that never saw fold f
    inner = {c: {f: {h: np.full(len(feats), np.nan) for h in hs} for f in folds}
             for c in range(len(grid))}  # fmt: skip
    for c, params in enumerate(grid):
        cfg = base.model_copy(update=params | {"rsf_trees": search_trees})
        for f, g in itertools.combinations(folds, 2):
            out = ~feats["fold"].isin((f, g)).to_numpy()
            left = ~out
            pred = BO.fit_predict("rsf", feats[out], feats[left], cfg)
            fold_left = feats.loc[left, "fold"].to_numpy()
            idx = np.flatnonzero(left)
            for h in hs:
                inner[c][f][h][idx[fold_left == g]] = pred[h][fold_left == g]
                inner[c][g][h][idx[fold_left == f]] = pred[h][fold_left == f]

    oof = feats[["eye_id", "anchor_visit", "fold"]].copy()
    per_fold, score = [], np.zeros((len(grid), len(folds)))
    for j, f in enumerate(folds):
        rest = (feats["fold"] != f).to_numpy()
        for c in range(len(grid)):
            pc = {h: inner[c][f][h][rest] for h in hs}
            score[c, j] = mean_auroc(feats[rest], pc, hs)
        c_best = _pick(score[:, j], higher_better=True)
        cfg = base.model_copy(update=grid[c_best])
        te = ~rest
        pred = BO.fit_predict("rsf", feats[rest], feats[te], cfg)
        for h in hs:
            oof.loc[te, f"rsf_tuned_{h:g}y"] = pred[h]
        per_fold.append({"fold": f, "chosen": grid[c_best],
                         "inner_auroc": round(float(score[c_best, j]), 4)})  # fmt: skip
    overall = score.mean(axis=1)
    report = {
        "grid": list(grid),
        "search_trees": search_trees,
        "final_trees": base.rsf_trees,
        "inner_score": "pooled inner-CV AUROC, mean of the horizons",
        "inner_auroc_by_setting": [
            {"setting": g, "mean_over_outer_folds": round(float(s), 4)}
            for g, s in zip(grid, overall, strict=True)
        ],
        "per_outer_fold": per_fold,
        "best_overall": grid[_pick(overall, higher_better=True)],
    }
    return oof, report


# ------------------------------------------------------------------------------ GRUs
def _min_val(hist) -> float:
    v = [x[2] for x in hist if x[2] is not None]
    return float(min(v)) if v else float("inf")


def _with(cfg, params: dict):
    return cfg.model_copy(update={"train": cfg.train.model_copy(update=params)})


def gru_nested(
    feats: pd.DataFrame, series, base: OG.OnsetGRUConfig, grid: Sequence[dict], horizons
) -> tuple[pd.DataFrame, dict]:
    """Survival GRU. Returns (out-of-fold tuned predictions `gru_tuned_{h}y`, report)."""
    folds = sorted(feats["fold"].unique())
    oof = feats[["eye_id", "anchor_visit", "fold"]].copy()
    per_fold, losses = [], np.zeros((len(grid), len(folds)))
    for j, f in enumerate(folds):
        tr, te = feats[feats["fold"] != f], (feats["fold"] == f).to_numpy()
        fits = []
        for c, params in enumerate(grid):
            cfg = _with(base, params)
            model, std, hist = OG.fit(tr, series, cfg)
            losses[c, j] = _min_val(hist)
            fits.append((model, std, cfg))
        c_best = _pick(losses[:, j], higher_better=False)
        model, std, cfg = fits[c_best]
        pred = OG.predict(model, std, feats[te], series, cfg, horizons)
        for h in horizons:
            oof.loc[te, f"gru_tuned_{h:g}y"] = pred[h]
        per_fold.append({"fold": f, "chosen": grid[c_best],
                         "val_loss": round(float(losses[c_best, j]), 5)})  # fmt: skip
    return oof, _gru_report(grid, losses, per_fold)


def rate_gru_nested(
    rows: pd.DataFrame, static: pd.DataFrame, series, base: PM.RateGRUConfig, grid: Sequence[dict]
) -> tuple[pd.DataFrame, dict]:
    """Rate GRU. Returns (out-of-fold tuned forecasts `rate_gru_tuned`, report)."""
    rows, static = rows.reset_index(drop=True), static.reset_index(drop=True)
    folds = sorted(rows["fold"].unique())
    oof = rows[["eye_id", "anchor_visit", "target_visit", "fold"]].copy()
    per_fold, losses = [], np.zeros((len(grid), len(folds)))
    for j, f in enumerate(folds):
        tr, te = (rows["fold"] != f).to_numpy(), (rows["fold"] == f).to_numpy()
        fits = []
        for c, params in enumerate(grid):
            cfg = _with(base, params)
            net, std, hist = PM.fit_rate_gru(rows[tr], static[tr], series, cfg)
            losses[c, j] = _min_val(hist)
            fits.append((net, std, cfg))
        c_best = _pick(losses[:, j], higher_better=False)
        net, std, cfg = fits[c_best]
        pred, _ = PM.predict_rate_gru(net, std, rows[te].reset_index(drop=True),
                                      static[te].reset_index(drop=True), series, cfg)  # fmt: skip
        oof.loc[te, "rate_gru_tuned"] = pred
        per_fold.append({"fold": f, "chosen": grid[c_best],
                         "val_loss": round(float(losses[c_best, j]), 5)})  # fmt: skip
    return oof, _gru_report(grid, losses, per_fold)


def _gru_report(grid, losses: np.ndarray, per_fold: list) -> dict:
    overall = losses.mean(axis=1)
    return {
        "grid": list(grid),
        "inner_score": "lowest early-stopping validation loss (patient-level 15 % of the "
        "training folds)",
        "val_loss_by_setting": [
            {"setting": g, "mean_over_outer_folds": round(float(s), 5)}
            for g, s in zip(grid, overall, strict=True)
        ],
        "per_outer_fold": per_fold,
        "best_overall": grid[_pick(overall, higher_better=False)],
    }
