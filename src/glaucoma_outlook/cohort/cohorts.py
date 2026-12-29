"""Test exclusions, per-eye labels and the two cohorts (onset and progression).

Onset cohort, one **landmark row** per eligible anchor test `a` of an eye:
- the eye is on the at-risk pathway at `a` (no confirmed onset yet) and test `a` shows no field
  loss; at least `min_context` tests of history up to `a`;
- for each horizon H: `y_H = 1` if onset happens by `t_a + H`; `y_H = 0` only if the eye is
  *known* onset-free at some test at or after `t_a + H`; otherwise the label is unknown
  (`m_H = 0`, censored). Censored is never counted as negative.

Progression cohort: eyes with a confirmed onset. They enter the glaucoma pathway at the
confirming test (`entry_visit`) and need `min_progression_tests` tests from there on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from glaucoma_outlook.cohort.criterion import (
    PRESETS,
    Criterion,
    field_loss,
    last_onset_free,
    onset_index,
)
from glaucoma_outlook.data.schema import TD_COLS, validate_visits

IMPLAUSIBLE_MTD = 10.0  # mean TD above +10 dB is not physiological (false-positive responses)


class CohortConfig(BaseModel, frozen=True):
    criterion: str = "moderate"
    horizons: tuple[float, ...] = (2.0, 3.0)  # years; the 1-yr flag was degenerate (E4)
    min_context: int = Field(default=3, ge=1)
    min_progression_tests: int = Field(default=3, ge=2)

    @property
    def crit(self) -> Criterion:
        return PRESETS[self.criterion]


def hcol(prefix: str, h: float) -> str:
    return f"{prefix}_{h:g}y"


def stage(mtd: np.ndarray | pd.Series) -> np.ndarray:
    """Severity by mean TD (Hodapp-style): early > -6, moderate -6..-12, advanced <= -12."""
    m = np.asarray(mtd, dtype=float)
    return np.select([m > -6, m > -12], ["early", "moderate"], "advanced")


# ------------------------------------------------------------------------------ exclusions
def exclude_tests(visits: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop implausible tests, then renumber visits and rebase time so the schema still holds."""
    bad = visits["mtd"] > IMPLAUSIBLE_MTD
    report = {
        ds: {"implausible_mtd_tests": int(n)}
        for ds, n in bad.groupby(visits["dataset"]).sum().items()
    }
    kept = visits.loc[~bad].sort_values(["eye_id", "visit"]).reset_index(drop=True)
    g = kept.groupby("eye_id", sort=False)
    kept["visit"] = g.cumcount()
    kept["time_years"] = kept["time_years"] - g["time_years"].transform("first")
    lost = set(visits["eye_id"]) - set(kept["eye_id"])
    for ds in report:
        report[ds]["eyes_lost"] = sum(e.startswith(ds + ":") for e in lost)
    return validate_visits(kept), report


# ------------------------------------------------------------------------------ labelling
def landmark_rows(eye_id: str, t: np.ndarray, flags: np.ndarray, cfg: CohortConfig) -> list[dict]:
    """Landmark rows for one eye (see module docstring)."""
    on = onset_index(flags)
    free_t = t[last_onset_free(flags)] if last_onset_free(flags) >= 0 else -np.inf
    last_anchor = len(t) - 1 if on is None else on - 1
    rows = []
    for a in range(cfg.min_context - 1, last_anchor + 1):
        if flags[a]:
            continue
        row: dict = {"eye_id": eye_id, "anchor_visit": a, "anchor_time": float(t[a])}
        for h in cfg.horizons:
            target = t[a] + h
            if on is not None and t[on] <= target:
                y, m = 1, 1
            elif free_t >= target:
                y, m = 0, 1
            else:
                y, m = 0, 0
            row[hcol("y", h)], row[hcol("m", h)] = y, m
        if any(row[hcol("m", h)] for h in cfg.horizons):
            rows.append(row)
    return rows


def label(
    visits: pd.DataFrame, cfg: CohortConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (visit_labels, eyes, onset_landmarks) for a validated visits table."""
    v = visits.sort_values(["eye_id", "visit"]).reset_index(drop=True)
    flags_all = field_loss(v[TD_COLS].to_numpy(), cfg.crit)
    visit_labels = pd.DataFrame(
        {
            "eye_id": v["eye_id"],
            "visit": v["visit"],
            "field_loss": flags_all,
            "stage": stage(v["mtd"]),
        }
    )

    eyes, lm = [], []
    starts = np.flatnonzero(np.r_[True, v["eye_id"].to_numpy()[1:] != v["eye_id"].to_numpy()[:-1]])
    ends = np.r_[starts[1:], len(v)]
    t_all, mtd_all = v["time_years"].to_numpy(), v["mtd"].to_numpy()
    for s, e in zip(starts, ends, strict=True):
        first = v.iloc[s]
        t, f = t_all[s:e], flags_all[s:e]
        on = onset_index(f)
        rows = landmark_rows(first["eye_id"], t, f, cfg)
        lm.extend(rows)
        entry = None if on is None else on + 1
        n_prog = 0 if entry is None else len(t) - entry
        eyes.append(
            {
                "dataset": first["dataset"],
                "patient_id": first["patient_id"],
                "eye_id": first["eye_id"],
                "eye": first["eye"],
                "sex": first["sex"],
                "baseline_age": first["age_years"],
                "baseline_mtd": mtd_all[s],
                "n_tests": len(t),
                "follow_up_years": float(t[-1]),
                "n_field_loss_tests": int(f.sum()),
                "onset_visit": on,
                "onset_time": None if on is None else float(t[on]),
                "pathway_at_last": "at_risk" if on is None else "glaucoma",
                "needs_confirmation": bool(on is None and f[-1]),
                "in_onset_cohort": bool(rows),
                "onset_converter": bool(rows) and on is not None,
                "entry_visit": entry,
                "entry_stage": None if entry is None else str(stage(mtd_all[s + entry])),
                "in_progression_cohort": entry is not None and n_prog >= cfg.min_progression_tests,
            }
        )
    eyes_df = pd.DataFrame(eyes)
    for c in ("onset_visit", "entry_visit"):
        eyes_df[c] = eyes_df[c].astype("Int64")
    lm_df = pd.DataFrame(lm, columns=_lm_columns(cfg))
    lm_df = lm_df.merge(eyes_df[["eye_id", "dataset", "patient_id"]], on="eye_id")
    return visit_labels, eyes_df, lm_df[["dataset", "patient_id", *_lm_columns(cfg)]]


def _lm_columns(cfg: CohortConfig) -> list[str]:
    hs = [c for h in cfg.horizons for c in (hcol("y", h), hcol("m", h))]
    return ["eye_id", "anchor_visit", "anchor_time", *hs]


# ------------------------------------------------------------------------------ report
def summarise(eyes: pd.DataFrame, lm: pd.DataFrame, cfg: CohortConfig) -> dict:
    out = {}
    for ds, e in eyes.groupby("dataset"):
        oc, pc = e[e["in_onset_cohort"]], e[e["in_progression_cohort"]]
        r = lm[lm["dataset"] == ds]
        out[ds] = {
            "eyes": len(e),
            "eyes_with_any_field_loss_test": int((e["n_field_loss_tests"] > 0).sum()),
            "eyes_confirmed_onset": int(e["onset_visit"].notna().sum()),
            "eyes_onset_at_first_test": int((e["onset_visit"] == 0).sum()),
            "eyes_awaiting_confirmation": int(e["needs_confirmation"].sum()),
            "onset_cohort": {
                "eyes": len(oc),
                "patients": int(oc["patient_id"].nunique()),
                "converters": int(oc["onset_converter"].sum()),
                "landmark_rows": len(r),
                **{
                    f"{h:g}y": {
                        "labelled": int(r[hcol("m", h)].sum()),
                        "positive": int(r[hcol("y", h)].sum()),
                        "censored": int((r[hcol("m", h)] == 0).sum()),
                    }
                    for h in cfg.horizons
                },
            },
            "progression_cohort": {
                "eyes": len(pc),
                "patients": int(pc["patient_id"].nunique()),
                "entry_stage": {k: int(n) for k, n in pc["entry_stage"].value_counts().items()},
            },
        }
    return out


def sensitivity(visits: pd.DataFrame) -> dict:
    """Eyes with confirmed onset under each preset, per dataset (rule sensitivity analysis)."""
    v = visits.sort_values(["eye_id", "visit"])
    td = v[TD_COLS].to_numpy()
    out: dict = {}
    for name, crit in PRESETS.items():
        f = pd.Series(field_loss(td, crit), index=v.index)
        conf = (f & f.groupby(v["eye_id"]).shift(-1, fill_value=False)).groupby(v["eye_id"]).any()
        by_ds = conf.groupby(conf.index.str.split(":").str[0]).sum()
        for ds, n in by_ds.items():
            out.setdefault(ds, {})[name] = int(n)
    return out


# ------------------------------------------------------------------------------ build
def processed_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "processed"


def build(visits: pd.DataFrame, data_dir: Path, cfg: CohortConfig | None = None) -> dict:
    """Exclude, label, build cohorts; write `processed/*.parquet` + `cohort_report.json`."""
    cfg = cfg or CohortConfig()
    kept, excl = exclude_tests(visits)
    visit_labels, eyes, lm = label(kept, cfg)
    report = {
        "config": cfg.model_dump(),
        "exclusions": excl,
        "cohorts": summarise(eyes, lm, cfg),
        "criterion_sensitivity": sensitivity(kept),
    }
    out = processed_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(out / "visits.parquet", index=False)
    visit_labels.to_parquet(out / "visit_labels.parquet", index=False)
    eyes.to_parquet(out / "eyes.parquet", index=False)
    lm.to_parquet(out / "onset_landmarks.parquet", index=False)
    (out / "cohort_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
