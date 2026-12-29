"""Hyperparameter tuning by nested CV on the UWHVF development folds (`outlook tune run`).

Added on 27 Nov 2026, after the held-back cohorts were first scored. It asks one question: would
tuning have changed which models ship? The tuned out-of-fold predictions are compared with the
default-setting predictions of M5 (same rows, same folds) using the M5 patient bootstrap and
decision rule. The locked test set and Rotterdam are not used. Nothing shipped is changed here.

Writes `results/tuning_results.json` and `results/oof_tuned_{onset,progression}.parquet`.
"""

from __future__ import annotations

import json
import time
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
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.models import compare as C
from glaucoma_outlook.models import onset_gru as OG
from glaucoma_outlook.models import progression_models as PM
from glaucoma_outlook.models.sequences import eye_series
from glaucoma_outlook.tuning import search as S

INPUTS = ("model_results.json", "oof_onset.parquet", "oof_progression.parquet")
# The default (shipped) setting comes first in every grid, so a tie keeps it.
RSF_GRID = tuple(
    {"rsf_min_leaf": leaf, "rsf_max_features": mf}
    for leaf, mf in [(15, "sqrt")]
    + [(lf, m) for lf in (5, 15, 30, 60) for m in ("sqrt", 0.5) if (lf, m) != (15, "sqrt")]
)
GRU_GRID = tuple(
    {"hidden": h, "weight_decay": wd}
    for h, wd in [(32, 1e-4)]
    + [(h, w) for h in (16, 32, 64) for w in (1e-4, 1e-3) if (h, w) != (32, 1e-4)]
)


class TuningConfig(BaseModel, frozen=True):
    baselines: BO.OnsetConfig = BO.OnsetConfig()
    onset: OG.OnsetGRUConfig = OG.OnsetGRUConfig()
    rate: PM.RateGRUConfig = PM.RateGRUConfig()
    progression: BP.ProgressionConfig = BP.ProgressionConfig()
    rsf_grid: tuple[dict, ...] = RSF_GRID
    gru_grid: tuple[dict, ...] = GRU_GRID
    rsf_search_trees: int = 100
    n_boot: int = 1000


def _read(res: Path) -> dict:
    for f in INPUTS:
        if not (res / f).exists():
            raise DataError(f"{res / f} not found; run `outlook models run` first")
    return {
        f: json.loads((res / f).read_text("utf-8"))
        if f.endswith(".json")
        else pd.read_parquet(res / f)
        for f in INPUTS
    }


def onset_comparison(d: pd.DataFrame, horizons, n_boot: int) -> dict:
    """Per horizon: AUROC of each column and the paired gains that decide."""
    pairs = {
        "rsf_tuned_vs_rsf": ("rsf_tuned", "rsf"),
        "gru_tuned_vs_gru": ("gru_tuned", "gru"),
        "gru_tuned_vs_rsf": ("gru_tuned", "rsf"),
        "gru_tuned_vs_rsf_tuned": ("gru_tuned", "rsf_tuned"),
    }
    out = {}
    for h in horizons:
        key = f"{h:g}y"
        k = d[d[hcol("m", h)] == 1]
        y, grp = k[hcol("y", h)].to_numpy(), k["patient_id"].to_numpy()
        r = {
            "auroc": {
                m: M.binary(y, k[f"{m}_{key}"], is_prob=True)["auroc"]
                for m in ("rsf", "rsf_tuned", "gru", "gru_tuned")
            },
            "gains": {},
        }
        for name, (a, b) in pairs.items():
            g = C.auroc_gain(y, k[f"{a}_{key}"], k[f"{b}_{key}"], grp, n_boot=n_boot)
            r["gains"][name] = {"auroc_gain": g, "clearly_better": C.better(g)}
        out[key] = r
    return out


def progression_comparison(p: pd.DataFrame, n_boot: int) -> dict:
    truth, grp = p["truth"], p["patient_id"]
    mae = {m: round(float((p[m] - truth).abs().mean()), 4)
           for m in ("last_value", "lmm", "rate_gru", "rate_gru_tuned")}  # fmt: skip
    gains = {}
    for name, (a, b) in {
        "rate_gru_tuned_vs_rate_gru": ("rate_gru_tuned", "rate_gru"),
        "rate_gru_tuned_vs_lmm": ("rate_gru_tuned", "lmm"),
    }.items():
        g = C.mae_gain(truth, p[a], p[b], grp, n_boot=n_boot)
        gains[name] = {"mae_gain_db": g, "clearly_better": C.better(g)}
    return {"mae": mae, "gains": gains}


def decision(onset: dict, prog: dict) -> dict:
    """Would tuning change what ships? Same rule as M5: only a clear gain changes a choice."""
    on = {}
    for key, r in onset.items():
        g = r["gains"]
        if (
            g["gru_tuned_vs_rsf"]["clearly_better"]
            and g["gru_tuned_vs_rsf_tuned"]["clearly_better"]
        ):
            on[key] = "gru (tuned)"
        elif g["rsf_tuned_vs_rsf"]["clearly_better"]:
            on[key] = "rsf (tuned settings)"
        else:
            on[key] = "rsf (default settings, unchanged)"
    clear = prog["gains"]["rate_gru_tuned_vs_lmm"]["clearly_better"]
    return {
        "onset": on,
        "progression": "rate_gru (tuned)" if clear else "lmm (unchanged)",
        "changes_shipped_models": any("default" not in v for v in on.values()) or clear,
    }


def run(data_dir: Path, cfg: TuningConfig | None = None) -> dict:
    cfg = cfg or TuningConfig()
    t0 = time.perf_counter()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    res = Path(data_dir) / "results"
    inp = _read(res)
    tab = _load(data_dir)
    splits = load_splits(data_dir, tab["eyes"])
    if inp["model_results.json"]["splits_sha256"] != splits["sha256"]:
        raise DataError("model results were made with a different split file; rerun them")
    folds = split_of(splits)
    hs = cfg.baselines.horizons

    lm = dev_only(tab["onset_landmarks"], folds)
    feats = BO.features(lm, tab["visits"], tab["visit_labels"], tab["eyes"])
    rows = dev_only(BP.forecast_rows(tab["visits"], tab["eyes"], cfg.progression), folds)
    rows = rows.reset_index(drop=True)
    series = eye_series(tab["visits"], set(feats["eye_id"]) | set(rows["eye_id"]))

    rsf_oof, rsf_rep = S.rsf_nested(feats, cfg.baselines, cfg.rsf_grid, cfg.rsf_search_trees)
    gru_oof, gru_rep = S.gru_nested(feats, series, cfg.onset, cfg.gru_grid, hs)
    static = PM.static_features(rows, series, tab["eyes"])
    rate_oof, rate_rep = S.rate_gru_nested(rows, static, series, cfg.rate, cfg.gru_grid)

    key = ["eye_id", "anchor_visit"]
    m5 = inp["oof_onset.parquet"]
    on = (
        feats[[*key, "patient_id", "fold", *[hcol(x, h) for h in hs for x in ("y", "m")]]]
        .merge(m5[[*key, *[f"{m}_{h:g}y" for m in ("rsf", "gru") for h in hs]]], on=key)
        .merge(rsf_oof.drop(columns="fold"), on=key)
        .merge(gru_oof.drop(columns="fold"), on=key)
    )
    pkey = [*key, "target_visit"]
    m5p = inp["oof_progression.parquet"]
    pr = (
        m5p[[*pkey, "patient_id", "truth", "last_value", "lmm", "rate_gru"]]
        .merge(rate_oof.drop(columns="fold"), on=pkey)
    )  # fmt: skip
    if len(on) != len(feats) or len(pr) != len(rows):
        raise DataError("tuned and M5 out-of-fold rows do not match; rerun `outlook models run`")

    onset = onset_comparison(on, hs, cfg.n_boot)
    prog = progression_comparison(pr, cfg.n_boot)
    report = {
        "note": "Added on 27 Nov 2026, after the held-back cohorts were first scored. Nested CV "
        "on the UWHVF development folds only; the shipped models are unchanged. Positive gains "
        "mean the first-named model is better.",
        "splits_sha256": splits["sha256"],
        "config": cfg.model_dump(mode="json"),
        "rsf": rsf_rep,
        "gru": gru_rep,
        "rate_gru": rate_rep,
        "onset": onset,
        "progression": prog,
        "decision": decision(onset, prog),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (res / "tuning_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    on.to_parquet(res / "oof_tuned_onset.parquet", index=False)
    pr.to_parquet(res / "oof_tuned_progression.parquet", index=False)
    return report
