"""M6: calibrate the selected models and check every guarantee on held-out folds.

Inputs are the M5 out-of-fold predictions (each fold's predictions come from a model that never
saw that fold). Cross-fold scheme, so calibration data never overlap the rows they are judged on
(E9): for each development fold k, fit the calibrator / flag threshold / bands on the other four
folds' predictions and apply them to fold k. Final artefacts (for M8) are then fitted on all
development folds. The locked test set and Rotterdam are untouched (M7).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from glaucoma_outlook.calibration import conformal as CF
from glaucoma_outlook.calibration import probability as PR
from glaucoma_outlook.calibration import risk_control as RC
from glaucoma_outlook.cohort.cohorts import hcol, processed_dir
from glaucoma_outlook.data.acquire import DataError

TOLERANCE = 0.02  # plan M6: coverage within +-2 % of nominal per subgroup
MIN_EVAL_N = 200  # groups smaller than this are reported but not judged (binomial noise)


class CalibrationConfig(BaseModel, frozen=True):
    alpha: float = 0.10  # flag: expected share of converters missed
    levels: tuple[float, ...] = CF.LEVELS
    min_group_n: int = 100
    n_bins: int = 10


def _results(data_dir: Path) -> Path:
    return Path(data_dir) / "results"


def _need(path: Path) -> None:
    if not path.exists():
        raise DataError(f"{path} not found; run `outlook models run` first")


# ------------------------------------------------------------------------------ onset
def onset_part(oof: pd.DataFrame, selected: dict[str, str], cfg: CalibrationConfig):
    folds = sorted(oof["fold"].unique())
    report, artefacts = {}, {}
    held_out = oof[["dataset", "patient_id", "eye_id", "anchor_visit", "fold"]].copy()
    for key, model in selected.items():
        h = float(key.rstrip("y"))
        known = (oof[hcol("m", h)] == 1).to_numpy()
        d = oof[known].reset_index(drop=True)
        y, raw = d[hcol("y", h)].to_numpy(), d[f"{model}_{key}"].to_numpy()
        held = {m: np.empty(len(d)) for m in PR.METHODS}
        flag_folds = []
        flags = np.zeros(len(d), bool)
        for f in folds:
            cal, ev = (d["fold"] != f).to_numpy(), (d["fold"] == f).to_numpy()
            for m in PR.METHODS:
                held[m][ev] = PR.Calibrator(m).fit(raw[cal], y[cal])(raw[ev])
            thr = RC.crc_threshold(raw[cal], y[cal], cfg.alpha)
            flags[ev] = raw[ev] >= thr["tau"]
            flag_folds.append(RC.evaluate(raw[ev], y[ev], thr["tau"])["fnr"])
        methods = {m: PR.summary(held[m], y, cfg.n_bins) for m in PR.METHODS}
        best = min(PR.METHODS, key=lambda m: methods[m]["brier"])  # ties -> simplest (order)
        held_out.loc[known, f"p_{key}"] = held[best]
        held_out.loc[known, f"flag_{key}"] = flags
        pooled_flag = RC.evaluate(flags.astype(float), y, 0.5)
        report[key] = {
            "model": model,
            "methods_held_out": methods,
            "selected_method": best,
            "flag_held_out": pooled_flag | {"fnr_per_fold": flag_folds, "fnr_target": cfg.alpha},
        }
        artefacts[key] = {
            "model": model,
            "calibrator": PR.Calibrator(best).fit(raw, y).to_dict(),
            "flag": RC.crc_threshold(raw, y, cfg.alpha),
        }
    return report, artefacts, held_out


# ------------------------------------------------------------------------------ progression
def _pred_sd(oof: pd.DataFrame, model: str) -> tuple[np.ndarray, np.ndarray]:
    if model == "lmm":
        return oof["lmm"].to_numpy(), oof["lmm_sd"].to_numpy()
    if model == "rate_gru":  # Laplace scale b -> SD b * sqrt(2)
        return oof["rate_gru"].to_numpy(), oof["rate_gru_scale"].to_numpy() * np.sqrt(2)
    return oof[model].to_numpy(), np.ones(len(oof))  # baseline: plain absolute residuals


def judge(table: dict, levels: tuple[float, ...]) -> dict:
    """Groups (n >= MIN_EVAL_N) whose coverage misses nominal by more than TOLERANCE."""
    fails = [
        {"group": g, "level": f"{lv:g}", "n": r["n"], "coverage": r[f"{lv:g}"]}
        for g, r in table.items()
        for lv in levels
        if g != "all" and r["n"] >= MIN_EVAL_N and abs(r[f"{lv:g}"] - lv) > TOLERANCE
    ]
    judged = sum(r["n"] >= MIN_EVAL_N for g, r in table.items() if g != "all")
    return {"judged_groups": judged,
            "failures": fails, "ok": not fails}  # fmt: skip


def progression_part(oof: pd.DataFrame, model: str, cfg: CalibrationConfig):
    pred, sd = _pred_sd(oof, model)
    truth = oof["truth"].to_numpy()
    keys = CF.groups(oof["last_value"].to_numpy(), oof["lmm_slope"].to_numpy(),
                     oof["horizon"].to_numpy())  # fmt: skip
    out = {}
    held_out = oof[["patient_id", "eye_id", "anchor_visit", "target_visit", "fold"]].copy()
    held_out["pred"], held_out["sd"] = pred, sd
    for name, min_n in (("mondrian", cfg.min_group_n), ("global", 10**12)):
        half = {lv: np.empty(len(oof)) for lv in cfg.levels}
        for f in sorted(oof["fold"].unique()):
            cal, ev = (oof["fold"] != f).to_numpy(), (oof["fold"] == f).to_numpy()
            bands = CF.MondrianBands(cfg.levels, min_n).fit(
                truth[cal], pred[cal], sd[cal], keys[cal].reset_index(drop=True)
            )
            for lv in cfg.levels:
                half[lv][ev] = bands.half_width(sd[ev], keys[ev].reset_index(drop=True), lv)
        if name == "mondrian":
            for lv, h in half.items():
                held_out[f"half_{lv:g}"] = h
        tables = {
            col: CF.coverage_table(
                truth, pred, half, keys[col].to_numpy(), oof["eye_id"].to_numpy()
            )
            for col in ("g3", "g2", "g1")
        }
        out[name] = {
            "coverage": tables,
            "check_speed": judge(tables["g1"], cfg.levels),
            "check_stage_x_speed": judge(tables["g2"], cfg.levels),
            "check_stage_x_speed_x_horizon": judge(tables["g3"], cfg.levels),
            "median_half_width_db": {
                f"{lv:g}": round(float(np.median(h)), 3) for lv, h in half.items()
            },
        }
    final = CF.MondrianBands(cfg.levels, cfg.min_group_n).fit(truth, pred, sd, keys)
    return out, {"model": model, "bands": final.to_dict()}, held_out


# ------------------------------------------------------------------------------ run
def run(data_dir: Path, cfg: CalibrationConfig | None = None) -> dict:
    cfg = cfg or CalibrationConfig()
    t0 = time.perf_counter()
    res = _results(data_dir)
    for f in ("model_results.json", "oof_onset.parquet", "oof_progression.parquet"):
        _need(res / f)
    models = json.loads((res / "model_results.json").read_text(encoding="utf-8"))
    lm = pd.read_parquet(processed_dir(data_dir) / "onset_landmarks.parquet")
    oof_on = pd.read_parquet(res / "oof_onset.parquet").merge(
        lm.drop(columns=["dataset", "patient_id"]), on=["eye_id", "anchor_visit"], validate="1:1"
    )
    oof_pr = pd.read_parquet(res / "oof_progression.parquet")
    if "lmm_slope" not in oof_pr:
        raise DataError("oof_progression.parquet predates M6; rerun `outlook models run`")

    sel_on = {h: r["selected"] for h, r in models["onset"]["horizons"].items()}
    on_rep, on_art, on_held = onset_part(oof_on, sel_on, cfg)
    sel_pr = models["progression"]["selected"]
    pr_rep, pr_art, pr_held = progression_part(oof_pr, sel_pr, cfg)

    report = {
        "scope": "uwhvf development folds, cross-fold (calibrate on 4 folds, judge on the 5th)",
        "splits_sha256": models["splits_sha256"],
        "config": cfg.model_dump(),
        "criteria": {
            "calibration_ok": f"ECE <= {PR.ECE_MAX} and slope in {list(PR.SLOPE_RANGE)}",
            "coverage_ok": f"|coverage - nominal| <= {TOLERANCE} in every group with n >= "
            f"{MIN_EVAL_N}",
        },
        "onset": on_rep,
        "progression": {"model": sel_pr, **pr_rep},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (res / "calibration_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    art = {"splits_sha256": models["splits_sha256"], "onset": on_art, "progression": pr_art}
    (res / "calibration_artifacts.json").write_text(json.dumps(art, indent=2), encoding="utf-8")
    on_held.to_parquet(res / "heldout_onset.parquet", index=False)
    pr_held.to_parquet(res / "heldout_progression.parquet", index=False)
    return report
