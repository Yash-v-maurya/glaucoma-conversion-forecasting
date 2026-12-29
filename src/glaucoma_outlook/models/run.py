"""M5: cross-validate the models against the M4 baselines on the same rows and folds, decide.

Writes `results/model_results.json` and the out-of-fold predictions (`results/oof_*.parquet`,
inputs for M6 calibration). UWHVF development folds only; the locked test set and Rotterdam
stay untouched.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch
from pydantic import BaseModel

from glaucoma_outlook.baselines import metrics as M
from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.baselines import progression as BP
from glaucoma_outlook.baselines.run import _load, dev_only
from glaucoma_outlook.cohort.cohorts import hcol
from glaucoma_outlook.cohort.splits import load_splits, split_of
from glaucoma_outlook.models import compare as C
from glaucoma_outlook.models import onset_gru as OG
from glaucoma_outlook.models import progression_models as PM
from glaucoma_outlook.models.sequences import eye_series

VERSIONED = ("glaucoma-outlook", "torch", "statsmodels", "scikit-learn", "scikit-survival")
PROGRESSION_MODELS = ("lmm", "rate_gru")  # simplest first
ONSET_BASELINES = BO.CLASSIFIERS + BO.SURVIVAL  # fitted probability baselines


class ModelsConfig(BaseModel, frozen=True):
    onset: OG.OnsetGRUConfig = OG.OnsetGRUConfig()
    rate: PM.RateGRUConfig = PM.RateGRUConfig()
    baselines: BO.OnsetConfig = BO.OnsetConfig()
    progression: BP.ProgressionConfig = BP.ProgressionConfig()
    n_boot: int = 1000


def results_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "results"


# ------------------------------------------------------------------------------ onset
def onset_cv(feats: pd.DataFrame, series, cfg: ModelsConfig) -> tuple[dict, pd.DataFrame]:
    hs = cfg.baselines.horizons
    base_res, oof = BO.cross_validate(feats, cfg.baselines, ONSET_BASELINES)
    per = {h: [] for h in hs}
    for f in sorted(feats["fold"].unique()):
        tr, te = feats[feats["fold"] != f], feats[feats["fold"] == f]
        model, std, _ = OG.fit(tr, series, cfg.onset)
        pred = OG.predict(model, std, te, series, cfg.onset, hs)
        for h in hs:
            oof.loc[te.index, f"gru_{h:g}y"] = pred[h]
            known = te[hcol("m", h)].to_numpy() == 1
            per[h].append(M.binary(te.loc[known, hcol("y", h)], pred[h][known], is_prob=True))

    out: dict = {"rows": len(feats), "eyes": int(feats["eye_id"].nunique()), "horizons": {}}
    for h in hs:
        key = f"{h:g}y"
        known = feats[hcol("m", h)].to_numpy() == 1
        y = feats.loc[known, hcol("y", h)].to_numpy()
        grp = feats.loc[known, "patient_id"].to_numpy()
        gru = M.binary(y, oof.loc[known, f"gru_{key}"], is_prob=True)
        gru["folds"] = M.fold_summary(per[h], ("auroc", "auprc", "brier"))
        methods = {m: base_res[m][key] for m in ONSET_BASELINES} | {"gru": gru}
        best = max(ONSET_BASELINES, key=lambda m: base_res[m][key]["auroc"])
        p_gru, p_base = oof.loc[known, f"gru_{key}"], oof.loc[known, f"{best}_{key}"]
        auc = C.auroc_gain(y, p_gru, p_base, grp, n_boot=cfg.n_boot)
        brier = C.brier_gain(y, p_gru, p_base, grp, n_boot=cfg.n_boot)
        out["horizons"][key] = {
            "methods": methods,
            "best_baseline": best,
            "gru_vs_best_baseline": {"auroc_gain": auc, "brier_gain": brier},
            "selected": "gru" if C.better(auc) else best,
        }
    return out, oof


# ------------------------------------------------------------------------------ progression
def progression_cv(
    rows: pd.DataFrame, series, eyes, cfg: ModelsConfig
) -> tuple[dict, pd.DataFrame]:
    rows = rows.reset_index(drop=True)
    static = PM.static_features(rows, series, eyes)
    oof = rows.copy()
    for f in sorted(rows["fold"].unique()):
        tr, te = (rows["fold"] != f).to_numpy(), (rows["fold"] == f).to_numpy()
        model, std, _ = PM.fit_rate_gru(rows[tr], static[tr], series, cfg.rate)
        pred, scale = PM.predict_rate_gru(model, std, rows[te], static[te], series, cfg.rate)
        oof.loc[te, "rate_gru"], oof.loc[te, "rate_gru_scale"] = pred, scale
        train_eyes = sorted(rows.loc[tr, "eye_id"].unique())
        lmm = PM.LinearMixedModel().fit(series, train_eyes)
        full = lmm.predict_full(rows[te].reset_index(drop=True), series)
        oof.loc[te, ["lmm", "lmm_sd", "lmm_slope"]] = full.to_numpy()

    methods = (*BP.FORECASTERS, *PROGRESSION_MODELS)
    res: dict = {"rows": len(rows), "eyes": int(rows["eye_id"].nunique()), "methods": {}}
    for m in methods:
        err = (oof[m] - oof["truth"]).to_numpy()
        r = M.regression(err, oof["eye_id"].to_numpy())
        per = [M.regression(err[oof["fold"] == f]) for f in sorted(oof["fold"].unique())]
        r["folds"] = M.fold_summary(per, ("mae", "rmse", "bias"))
        res["methods"][m] = r
    best = min(BP.FORECASTERS, key=lambda m: res["methods"][m]["mae"])
    res["best_baseline"] = best

    def gain(m: str, ref: str) -> dict:
        return C.mae_gain(oof["truth"], oof[m], oof[ref], oof["patient_id"], n_boot=cfg.n_boot)

    gains = {m: gain(m, best) for m in PROGRESSION_MODELS}
    res["vs_best_baseline"] = {m: {"mae_gain_db": g} for m, g in gains.items()}
    res["selected"], pairwise = choose(best, PROGRESSION_MODELS, gains, gain)
    res["model_vs_model"] = {k: {"mae_gain_db": g} for k, g in pairwise.items()}
    return res, oof


def choose(baseline: str, models: tuple[str, ...], vs_baseline: dict, gain) -> tuple[str, dict]:
    """Simplest model that clearly beats the baseline; a more complex one replaces it only if
    it clearly beats that model too. `models` is ordered simplest first."""
    selected, pairwise = baseline, {}
    for m in models:
        if not C.better(vs_baseline[m]):
            continue
        if selected != baseline:
            pairwise[f"{m}_vs_{selected}"] = g = gain(m, selected)
            if not C.better(g):
                continue
        selected = m
    return selected, pairwise


# ------------------------------------------------------------------------------ run
def run(data_dir: Path, cfg: ModelsConfig | None = None) -> dict:
    cfg = cfg or ModelsConfig()
    t0 = time.perf_counter()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tab = _load(data_dir)
    splits = load_splits(data_dir, tab["eyes"])
    folds = split_of(splits)

    lm = dev_only(tab["onset_landmarks"], folds)
    feats = BO.features(lm, tab["visits"], tab["visit_labels"], tab["eyes"])
    rows = dev_only(BP.forecast_rows(tab["visits"], tab["eyes"], cfg.progression), folds)
    series = eye_series(tab["visits"], set(feats["eye_id"]) | set(rows["eye_id"]))

    onset, oof_on = onset_cv(feats, series, cfg)
    prog, oof_pr = progression_cv(rows, series, tab["eyes"], cfg)
    report = {
        "scope": "uwhvf development folds only (locked test set and external data unused)",
        "splits_sha256": splits["sha256"],
        "versions": {p: version(p) for p in VERSIONED},
        "config": cfg.model_dump(),
        "decision_rule": "a model is selected only if the patient-bootstrap 95% CI of its gain "
        "over the best baseline excludes 0; otherwise the baseline ships",
        "onset": onset,
        "progression": prog,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    out = results_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    oof_on.to_parquet(out / "oof_onset.parquet", index=False)
    oof_pr.to_parquet(out / "oof_progression.parquet", index=False)
    return report
