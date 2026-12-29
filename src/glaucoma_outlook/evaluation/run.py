"""M7: one place for every reported number.

1. Internal CV (UWHVF development folds): headline numbers from M5 / M6, fold-level
   Nadeau-Bengio tests of the selected model against every alternative, Holm-corrected.
2. Held-back cohorts, scored once with models fitted on all development rows: the locked UWHVF
   test set and Rotterdam (external, same device, different clinic and country).
3. Fairness by age, sex, laterality and severity in all three (rules in `fairness.py`).
GRAPE is not evaluated: its Octopus G pattern does not map onto the 24-2 grid without guessing.

Writes `results/evaluation_results.json`, `results/evaluation_tables.md` and the held-back
predictions (`results/eval_{onset,progression}.parquet`).
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from glaucoma_outlook.baselines import metrics as M
from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.baselines import progression as BP
from glaucoma_outlook.baselines.run import _load
from glaucoma_outlook.calibration import conformal as CF
from glaucoma_outlook.calibration import probability as PR
from glaucoma_outlook.calibration import risk_control as RC
from glaucoma_outlook.calibration.run import judge
from glaucoma_outlook.cohort.cohorts import hcol
from glaucoma_outlook.cohort.splits import load_splits, split_of
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.evaluation import decision as DC
from glaucoma_outlook.evaluation import fairness as FA
from glaucoma_outlook.evaluation import final as FN
from glaucoma_outlook.evaluation import stats as ST
from glaucoma_outlook.evaluation.tables import markdown
from glaucoma_outlook.models import compare as C
from glaucoma_outlook.models.sequences import eye_series

INPUTS = (
    "model_results.json",
    "calibration_results.json",
    "calibration_artifacts.json",
    "oof_onset.parquet",
    "oof_progression.parquet",
    "heldout_onset.parquet",
    "heldout_progression.parquet",
)
ONSET_METHODS = ("logistic", "gbm", "cox", "rsf", "gru")
PROGRESSION_METHODS = (*BP.FORECASTERS, "lmm", "rate_gru")


class EvaluationConfig(BaseModel, frozen=True):
    n_boot: int = 1000
    baselines: BO.OnsetConfig = BO.OnsetConfig()
    progression: BP.ProgressionConfig = BP.ProgressionConfig()
    deep_comparison: bool = True  # score the losing GRUs on the held-back cohorts too
    onset_gru: FN.OG.OnsetGRUConfig = FN.OG.OnsetGRUConfig()
    rate_gru: FN.PM.RateGRUConfig = FN.PM.RateGRUConfig()


def _read(res: Path) -> dict:
    for f in INPUTS:
        if not (res / f).exists():
            raise DataError(f"{res / f} not found; run the earlier steps (`outlook reproduce`)")
    j = {f: json.loads((res / f).read_text("utf-8")) for f in INPUTS if f.endswith(".json")}
    return j | {f: pd.read_parquet(res / f) for f in INPUTS if f.endswith(".parquet")}


# ------------------------------------------------------------------------------ cohorts
def onset_metrics(t: pd.DataFrame, art: dict, n_boot: int) -> dict:
    out = {}
    for key, a in art.items():
        h = float(key[:-1])
        d = t[t[hcol("m", h)] == 1]
        y, raw, p = d[hcol("y", h)].to_numpy(), d[f"raw_{key}"].to_numpy(), d[f"p_{key}"].to_numpy()
        grp = d["patient_id"].to_numpy()
        cal = PR.summary(p, y)
        out[key] = {
            "model": a["model"],
            "rows": len(d),
            "eyes": int(d["eye_id"].nunique()),
            "converters": int(y.sum()),
            "auroc": C.auroc_ci(y, raw, grp, n_boot=n_boot),
            "calibration": cal,
            "flag": RC.evaluate(raw, y, a["flag"]["tau"]) | {"target_fnr": a["flag"]["alpha"]},
            "comparators_auroc": {
                c: M.binary(y, d[f"{c}_{key}"], is_prob=False)["auroc"] for c in FN.COMPARATORS
            },
            "gain_vs_logistic": C.auroc_gain(y, raw, d[f"logistic_{key}"], grp, n_boot=n_boot),
        }
    return out


def progression_metrics(t: pd.DataFrame, levels, n_boot: int) -> dict:
    err = (t["pred"] - t["truth"]).to_numpy()
    grp = t["patient_id"].to_numpy()
    half = {lv: t[f"half_{lv:g}"].to_numpy() for lv in levels}
    tables = {
        c: CF.coverage_table(t["truth"], t["pred"], half, t[c].to_numpy(), t["eye_id"].to_numpy())
        for c in ("g1", "g2", "g3")
    }
    edges = (0.0, *BP.ProgressionConfig().horizon_bins)
    return {
        "rows": len(t),
        "eyes": int(t["eye_id"].nunique()),
        "mae": C.mae_ci(err, grp, n_boot=n_boot),
        "summary": M.regression(err, t["eye_id"].to_numpy()),
        "by_horizon": {
            f"{lo:g}-{hi:g}y": M.regression(
                err[(t["horizon"] > lo).to_numpy() & (t["horizon"] <= hi).to_numpy()]
            )
            for lo, hi in itertools.pairwise(edges)
        },
        "last_value": M.regression((t["last_value"] - t["truth"]).to_numpy()),
        "gain_vs_last_value_db": C.mae_gain(
            t["truth"], t["pred"], t["last_value"], grp, n_boot=n_boot
        ),
        "coverage": tables,
        "check_speed": judge(tables["g1"], levels),
        "check_stage_x_speed": judge(tables["g2"], levels),
        "check_stage_x_speed_x_horizon": judge(tables["g3"], levels),
    }


def deep_metrics(o: pd.DataFrame, p: pd.DataFrame, art: dict, n_boot: int) -> dict:
    """The GRUs on one held-back cohort, against the selected models (positive gain = the
    selected model is better)."""
    onset = {}
    for key in art:
        h = float(key[:-1])
        d = o[o[hcol("m", h)] == 1]
        y, grp, gru = d[hcol("y", h)].to_numpy(), d["patient_id"].to_numpy(), d[f"gru_{key}"]
        onset[key] = {
            "model": FN.DEEP["onset"],
            "rows": len(d),
            "auroc": C.auroc_ci(y, gru, grp, n_boot=n_boot),
            "selected_auroc_gain": C.auroc_gain(y, d[f"raw_{key}"], gru, grp, n_boot=n_boot),
            "logistic_auroc": M.binary(y, d[f"logistic_{key}"], is_prob=False)["auroc"],
        }
    out = {"onset": onset}
    if len(p):
        grp, truth, gru = p["patient_id"].to_numpy(), p["truth"], p["rate_gru"]
        out["progression"] = {
            "model": FN.DEEP["progression"],
            "rows": len(p),
            "mae": C.mae_ci((gru - truth).to_numpy(), grp, n_boot=n_boot),
            "bias": round(float((gru - truth).mean()), 4),
            "selected_mae_gain_db": C.mae_gain(truth, p["pred"], gru, grp, n_boot=n_boot),
            "gain_vs_last_value_db": C.mae_gain(truth, gru, p["last_value"], grp, n_boot=n_boot),
        }
    return out


# Decision curves: the shipped calibrated probability, and the simpler / deep alternatives as
# their own probabilities; the shipped flag is a fixed rule.
DECISION_MODELS = {"rsf_calibrated": "p_{}", "logistic": "logistic_{}", "gru": "gru_{}"}


def onset_decision(d: pd.DataFrame, keys, n_boot: int) -> dict:
    out = {}
    for key in keys:
        h = float(key[:-1])
        k = d[d[hcol("m", h)] == 1]
        models = {m: k[c.format(key)].to_numpy() for m, c in DECISION_MODELS.items()
                  if c.format(key) in k}  # fmt: skip
        out[key] = DC.decision_curves(
            k[hcol("y", h)].to_numpy(),
            models,
            k["patient_id"].to_numpy(),
            {"flag": k[f"flag_{key}"].to_numpy(bool)},
            n_boot=n_boot,
        )
    return out


# ------------------------------------------------------------------------------ CV statistics
def cv_statistics(oof_on: pd.DataFrame, oof_pr: pd.DataFrame, models: dict) -> dict:
    """Selected model vs every alternative, per fold; positive mean_diff = selected better."""
    tests, folds = {}, sorted(oof_on["fold"].unique())

    def ratio(df):
        sizes = np.array([(df["fold"] == f).sum() for f in folds], float)
        return float(np.mean(sizes.sum() - sizes)), float(np.mean(sizes))

    for key, r in models["onset"]["horizons"].items():
        h, sel = float(key[:-1]), r["selected"]
        d = oof_on[oof_on[hcol("m", h)] == 1]
        n_tr, n_te = ratio(d)
        for other in ONSET_METHODS:
            if other == sel or f"{other}_{key}" not in d:
                continue
            diffs = [
                M.binary(g[hcol("y", h)], g[f"{sel}_{key}"], is_prob=False)["auroc"]
                - M.binary(g[hcol("y", h)], g[f"{other}_{key}"], is_prob=False)["auroc"]
                for _, g in d.groupby("fold")
            ]
            tests[f"onset {key}: {sel} vs {other} (AUROC)"] = ST.nadeau_bengio(diffs, n_tr, n_te)
    sel = models["progression"]["selected"]
    n_tr, n_te = ratio(oof_pr)
    for other in PROGRESSION_METHODS:
        if other == sel or other not in oof_pr:
            continue
        diffs = [
            float((g[other] - g["truth"]).abs().mean() - (g[sel] - g["truth"]).abs().mean())
            for _, g in oof_pr.groupby("fold")
        ]
        tests[f"progression: {sel} vs {other} (MAE, dB)"] = ST.nadeau_bengio(diffs, n_tr, n_te)
    adj = ST.holm({k: v["p"] for k, v in tests.items()})
    for k, v in tests.items():
        v["p"], v["p_holm"] = round(v["p"], 5), round(adj[k], 5)
        v["significant"] = adj[k] < 0.05
    return {
        "method": "Nadeau-Bengio corrected resampled t-test over the 5 development folds, "
        "Holm-adjusted across all comparisons",
        "tests": tests,
    }


# ------------------------------------------------------------------------------ run
def run(data_dir: Path, cfg: EvaluationConfig | None = None) -> dict:
    cfg = cfg or EvaluationConfig()
    t0 = time.perf_counter()
    res = Path(data_dir) / "results"
    inp = _read(res)
    models, cal, art = (
        inp[f]
        for f in ("model_results.json", "calibration_results.json", "calibration_artifacts.json")
    )
    tab = _load(data_dir)
    splits = load_splits(data_dir, tab["eyes"])
    if models["splits_sha256"] != splits["sha256"] or art["splits_sha256"] != splits["sha256"]:
        raise DataError("results were made with a different split file; rerun `outlook reproduce`")
    folds = split_of(splits)
    alpha = cal["config"]["alpha"]
    levels = tuple(cal["config"]["levels"])

    feats = BO.features(tab["onset_landmarks"], tab["visits"], tab["visit_labels"], tab["eyes"])
    feats["cohort"] = FN.cohort_of(feats, folds)
    rows = BP.forecast_rows(tab["visits"], tab["eyes"], cfg.progression)
    rows["cohort"] = FN.cohort_of(rows, folds)
    series = eye_series(tab["visits"], set(feats["eye_id"]) | set(rows["eye_id"]))

    dev_f = feats[feats["cohort"] == "dev"]
    tgt_f = feats[feats["cohort"].isin(FN.COHORTS)]
    on = tgt_f.merge(
        FN.onset_final(dev_f, tgt_f, art["onset"], series, cfg.baselines),
        on=["eye_id", "anchor_visit"],
    )
    keep = rows["cohort"].isin(("dev", *FN.COHORTS)).to_numpy()
    rows = rows[keep].reset_index(drop=True)
    is_dev = (rows["cohort"] == "dev").to_numpy()
    pr = FN.progression_final(rows, is_dev, series, tab["eyes"], art["progression"])
    if cfg.deep_comparison:
        gru = FN.gru_onset(dev_f, tgt_f, series, cfg.baselines.horizons, cfg.onset_gru)
        g = tgt_f[["eye_id", "anchor_visit"]].copy()
        for key in art["onset"]:
            g[f"gru_{key}"] = gru[float(key[:-1])]
        on = on.merge(g, on=["eye_id", "anchor_visit"])
        pr["rate_gru"] = FN.rate_gru_forecast(rows, is_dev, series, tab["eyes"], cfg.rate_gru)[0]

    held_back, fairness, deep = {}, {}, {}
    for c in FN.COHORTS:
        o, p = on[on["cohort"] == c], pr[pr["cohort"] == c]
        held_back[c] = {
            "onset": onset_metrics(o, art["onset"], cfg.n_boot) if len(o) else {"rows": 0},
            "progression": progression_metrics(p, levels, cfg.n_boot) if len(p) else {"rows": 0},
        }
        fairness[c] = {
            "onset": FA.onset_report(o, FA.onset_groups(o), cfg.baselines.horizons, alpha),
            "progression": FA.progression_report(p, FA.progression_groups(p, series, tab["eyes"])),
        }
        if cfg.deep_comparison and len(o):
            deep[c] = deep_metrics(o, p, art["onset"], cfg.n_boot)

    # internal CV: M6 held-out (calibrated) predictions, with labels and subgroups
    ho = inp["heldout_onset.parquet"].merge(
        dev_f.drop(columns=["dataset", "patient_id"]), on=["eye_id", "anchor_visit"]
    )
    oof_pr, held = inp["oof_progression.parquet"], inp["heldout_progression.parquet"]
    if len(oof_pr) != len(held) or (oof_pr["eye_id"].to_numpy() != held["eye_id"].to_numpy()).any():
        raise DataError("held-out progression rows out of order; rerun `outlook calibrate run`")
    extra = ["pred", "sd", *[c for c in held if c.startswith("half_")]]
    hp = pd.concat([oof_pr, held[extra]], axis=1)
    fairness["internal_cv"] = {
        "onset": FA.onset_report(ho, FA.onset_groups(ho), cfg.baselines.horizons, alpha),
        "progression": FA.progression_report(hp, FA.progression_groups(hp, series, tab["eyes"])),
    }
    oof_on = inp["oof_onset.parquet"].merge(
        tab["onset_landmarks"].drop(columns=["dataset", "patient_id"]),
        on=["eye_id", "anchor_visit"],
    )
    probs = [f"{m}_{k}" for m in ("logistic", "gru") for k in art["onset"]]
    ho_dc = ho.merge(
        inp["oof_onset.parquet"][["eye_id", "anchor_visit", *probs]], on=["eye_id", "anchor_visit"]
    )
    decision = {"internal_cv": onset_decision(ho_dc, art["onset"], cfg.n_boot)} | {
        c: onset_decision(on[on["cohort"] == c], art["onset"], cfg.n_boot)
        for c in FN.COHORTS
        if (on["cohort"] == c).any()
    }

    report = {
        "splits_sha256": splits["sha256"],
        "not_evaluated": {
            "grape": "Octopus G pattern does not map onto the 24-2 grid without "
            "guessing; left out rather than forced"
        },
        "internal_cv": {
            "onset": {
                k: {
                    "selected": r["selected"],
                    **{m: r["methods"][m] for m in (r["selected"], r["best_baseline"])},
                }
                for k, r in models["onset"]["horizons"].items()
            },
            "onset_calibration": {
                k: {
                    "method": r["selected_method"],
                    **{
                        x: r["methods_held_out"][r["selected_method"]][x]
                        for x in ("brier", "ece", "cal_slope", "calibration_ok")
                    },
                    "flag": r["flag_held_out"],
                }
                for k, r in cal["onset"].items()
            },
            "progression": {
                "selected": models["progression"]["selected"],
                "mae": {
                    m: models["progression"]["methods"][m]["mae"]
                    for m in models["progression"]["methods"]
                },
                "bands": {
                    k: cal["progression"]["mondrian"][k]
                    for k in ("check_speed", "check_stage_x_speed", "check_stage_x_speed_x_horizon")
                },
            },
            "statistics": cv_statistics(oof_on, oof_pr, models),
        },
        "held_back": held_back,
        **(
            {
                "deep_learning_comparison": {
                    "note": "Added on 27 Nov 2026, after the held-back cohorts were first scored: "
                    "the GRUs that lost the development selection, fitted on all development rows "
                    "with their M5 settings and scored once. The shipped models are unchanged. "
                    "Positive gains mean the selected model is better.",
                    **deep,
                }
            }
            if cfg.deep_comparison
            else {}
        ),
        "decision_curves": {
            "note": "Added on 27 Nov 2026, after the held-back cohorts were first scored; built "
            "from the predictions above, nothing shipped changed. Net benefit per landmark row "
            "with a known label; rsf_calibrated is the shipped probability (cross-fold calibrated "
            "in internal_cv); logistic and gru are their own uncalibrated probabilities; flag is "
            "the shipped flag rule.",
            **decision,
        },
        "fairness": {"rules": FA.RULES, **fairness},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (res / "evaluation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (res / "evaluation_tables.md").write_text(markdown(report), encoding="utf-8")
    on.to_parquet(res / "eval_onset.parquet", index=False)
    pr.to_parquet(res / "eval_progression.parquet", index=False)
    return report
