"""Subgroup report: age, sex, laterality and severity. Rules are fixed here, before any numbers
are seen, and every breach is listed (BRAIN rule 6: report subgroup failures).

Onset (per horizon, groups with >= MIN_ROWS rows and >= MIN_POS converters):
- calibration gap: |mean predicted - observed| > CAL_GAP;
- discrimination gap: AUROC below the cohort's overall AUROC by more than AUROC_GAP;
- missed converters: flag FNR > alpha + FNR_SLACK.
Progression (groups with >= MIN_ROWS rows): 90 % band coverage off by more than COVERAGE_GAP.
MAE per group is reported for information (worse fields are noisier, so it is not a failure).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from glaucoma_outlook.baselines import metrics as M
from glaucoma_outlook.cohort.cohorts import hcol, stage

MIN_ROWS, MIN_POS = 100, 10
CAL_GAP, AUROC_GAP, FNR_SLACK, COVERAGE_GAP = 0.05, 0.10, 0.10, 0.03
RULES = {
    "min_rows": MIN_ROWS,
    "min_converters": MIN_POS,
    "calibration_gap": CAL_GAP,
    "auroc_gap": AUROC_GAP,
    "fnr_above_target": FNR_SLACK,
    "coverage90_gap": COVERAGE_GAP,
}


def age_band(age: np.ndarray) -> np.ndarray:
    a = np.asarray(age, dtype=float)
    return np.select([np.isnan(a), a < 50, a < 70], ["unknown", "<50", "50-69"], ">=70")


def onset_groups(feats: pd.DataFrame) -> pd.DataFrame:
    sex = np.select([feats["sex_M"] == 1, feats["sex_F"] == 1], ["M", "F"], "unknown")
    mtd = feats["mtd"].to_numpy()
    sev = np.select([mtd > 0, mtd > -2], ["mtd > 0", "-2 < mtd <= 0"], "mtd <= -2")
    return pd.DataFrame(
        {
            "age": age_band(feats["age"]),
            "sex": sex,
            "eye": np.where(feats["eye_L"] == 1, "L", "R"),
            "severity": sev,
        },
        index=feats.index,
    )


def progression_groups(rows: pd.DataFrame, series, eyes: pd.DataFrame) -> pd.DataFrame:
    meta = eyes.set_index("eye_id")
    age = [series[e].age[a] for e, a in zip(rows["eye_id"], rows["anchor_visit"], strict=True)]
    return pd.DataFrame(
        {
            "age": age_band(np.array(age)),
            "sex": meta.loc[rows["eye_id"], "sex"].to_numpy(),
            "eye": meta.loc[rows["eye_id"], "eye"].to_numpy(),
            "severity": stage(rows["last_value"].to_numpy()),
        },
        index=rows.index,
    )


def onset_report(d: pd.DataFrame, groups: pd.DataFrame, horizons, alpha: float) -> dict:
    """d: rows with y_/m_ labels, p_<h> calibrated probability and flag_<h>."""
    out: dict = {"groups": {}, "failures": []}
    for key in (f"{h:g}y" for h in horizons):
        h = float(key[:-1])
        known = (d[hcol("m", h)] == 1).to_numpy() & d[f"p_{key}"].notna().to_numpy()
        y, p = d.loc[known, hcol("y", h)].to_numpy(), d.loc[known, f"p_{key}"].to_numpy()
        flag = d.loc[known, f"flag_{key}"].to_numpy(bool)
        overall = M.binary(y, p, is_prob=True)["auroc"]
        for attr in groups.columns:
            g = groups.loc[known, attr].to_numpy()
            for val in sorted(set(g)):
                m = g == val
                r = M.binary(y[m], p[m], is_prob=True)
                fn = M.decision(y[m], flag[m])
                r["fnr"] = None if fn["sensitivity"] is None else round(1 - fn["sensitivity"], 4)
                r["observed"] = r["prevalence"]
                out["groups"].setdefault(key, {}).setdefault(attr, {})[val] = r
                if r["n"] < MIN_ROWS or r["positives"] < MIN_POS:
                    continue
                name = f"{key} {attr}={val}"
                if abs(r["mean_pred"] - r["observed"]) > CAL_GAP:
                    out["failures"].append(
                        {
                            "group": name,
                            "rule": "calibration_gap",
                            "mean_pred": r["mean_pred"],
                            "observed": r["observed"],
                        }
                    )
                if (
                    overall is not None
                    and r["auroc"] is not None
                    and r["auroc"] < overall - AUROC_GAP
                ):
                    out["failures"].append(
                        {
                            "group": name,
                            "rule": "auroc_gap",
                            "auroc": r["auroc"],
                            "overall": overall,
                        }
                    )
                if r["fnr"] is not None and r["fnr"] > alpha + FNR_SLACK:
                    out["failures"].append(
                        {
                            "group": name,
                            "rule": "missed_converters",
                            "fnr": r["fnr"],
                            "target": alpha,
                        }
                    )
    return out


def progression_report(d: pd.DataFrame, groups: pd.DataFrame) -> dict:
    """d: rows with truth, pred and half_0.9."""
    err = (d["pred"] - d["truth"]).to_numpy()
    inside = np.abs(err) <= d["half_0.9"].to_numpy()
    out: dict = {"groups": {}, "failures": []}
    for attr in groups.columns:
        g = groups[attr].to_numpy()
        for val in sorted(set(g)):
            m = g == val
            r = M.regression(err[m]) | {"coverage_0.9": round(float(inside[m].mean()), 4)}
            out["groups"].setdefault(attr, {})[val] = r
            if r["n"] >= MIN_ROWS and abs(r["coverage_0.9"] - 0.9) > COVERAGE_GAP:
                out["failures"].append(
                    {
                        "group": f"{attr}={val}",
                        "rule": "coverage90_gap",
                        "coverage": r["coverage_0.9"],
                        "n": r["n"],
                    }
                )
    return out
