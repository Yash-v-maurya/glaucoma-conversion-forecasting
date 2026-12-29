"""M2: turn each raw dataset into the common `visits` table (see `schema.py`).

Every cleaning rule is counted in a report, so nothing changes silently:
- UWHVF: Age <= 0 -> missing; Gender missing/"O" -> unknown; already in right-eye layout.
- Rotterdam: left eyes mirrored to right-eye layout; THRESHOLD -1 ("<0 dB, not seen") -> 0 dB;
  IOP -1 -> missing; AGE in days -> years; time = age minus the eye's first age.
- Both: blind-spot sensitivity set to NaN; `mtd` recomputed as mean TD over the 52 points.

Output: <data_dir>/interim/visits.parquet  +  harmonise_report.json
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from glaucoma_outlook.data.acquire import DataError, dataset_dir, summarize, verify
from glaucoma_outlook.data.grid import BLIND_IDX, N_POINTS, TESTED_IDX, loc_index, to_canonical_x
from glaucoma_outlook.data.registry import get_dataset
from glaucoma_outlook.data.schema import (
    COLUMNS,
    MIN_AGE,
    SENS_COLS,
    TD_COLS,
    validate_visits,
)

DAYS_PER_YEAR = 365.25


def _with_points(meta: pd.DataFrame, sens: np.ndarray, td: np.ndarray) -> pd.DataFrame:
    """Attach the 2 x 54 point columns in one go (avoids a fragmented frame)."""
    pts = pd.DataFrame(np.hstack([sens, td]), columns=SENS_COLS + TD_COLS, index=meta.index)
    return pd.concat([meta, pts], axis=1)


def _finalise(df: pd.DataFrame, order_by: list[str]) -> pd.DataFrame:
    """Common last steps: blind spots NaN, visit index, mtd, column order, validation."""
    df = df.sort_values(["eye_id", *order_by]).reset_index(drop=True)
    for i in BLIND_IDX:
        df[SENS_COLS[i]] = np.nan
        df[TD_COLS[i]] = np.nan
    df["visit"] = df.groupby("eye_id").cumcount()
    df["mtd"] = df[[TD_COLS[i] for i in TESTED_IDX]].mean(axis=1)
    return validate_visits(df[COLUMNS])


def _counts(df: pd.DataFrame) -> dict:
    return {
        "tests": len(df),
        "patients": int(df["patient_id"].nunique()),
        "eyes": int(df["eye_id"].nunique()),
        "sex": {
            k: int(v) for k, v in df.groupby("patient_id")["sex"].first().value_counts().items()
        },
        "tests_per_eye_median": float(df.groupby("eye_id").size().median()),
        "follow_up_years_median": float(df.groupby("eye_id")["time_years"].max().median()),
        "age_missing_tests": int(df["age_years"].isna().sum()),
        "implausible_mtd_gt_10dB_tests": int((df["mtd"] > 10).sum()),  # excluded later in M3
    }


# ---------------------------------------------------------------------------------- UWHVF
def read_uwhvf(raw: Path) -> tuple[pd.DataFrame, dict]:
    u = pd.read_csv(raw / "VF_Data.csv")
    rep: dict = {"rows_in": len(u)}
    dup = u.duplicated(["PatID", "Eye", "FieldN"])
    rep["duplicates_dropped"] = int(dup.sum())
    u = u[~dup]

    age = u["Age"].astype(float)
    rep["age_under_5_set_missing"] = int((age < MIN_AGE).sum())
    rep["age_5_to_18_kept"] = int(((age >= MIN_AGE) & (age < 18)).sum())
    sex = u["Gender"].map({"M": "M", "F": "F"}).fillna("unknown")
    rep["sex_unknown_tests"] = int((sex == "unknown").sum())

    out = pd.DataFrame(
        {
            "dataset": "uwhvf",
            "patient_id": "uwhvf:" + u["PatID"].astype(str),
            "eye": u["Eye"].map({"Right": "R", "Left": "L"}),
            "age_years": age.where(age >= MIN_AGE),
            "time_years": u["Time_from_Baseline"].astype(float),
            "sex": sex,
            "device": "HFA",
            "strategy": None,  # SITA Standard/Fast or Full Threshold; not recorded per test
            "iop": np.nan,
            "md_device": u["MTD"].astype(float),
            "psd_device": u["PSD"].astype(float),
            "_order": u["FieldN"],
        }
    )
    if out["eye"].isna().any():
        raise DataError("UWHVF: unexpected Eye values")
    out["eye_id"] = out["patient_id"] + ":" + out["eye"]
    # UWHVF stores every eye in right-eye layout already (blind spot at LocID 26/35 for all).
    sens = u[[f"Sens_{i}" for i in range(1, N_POINTS + 1)]].to_numpy(float)
    td = u[[f"TD_{i}" for i in range(1, N_POINTS + 1)]].to_numpy(float)
    return _finalise(_with_points(out, sens, td), ["_order"]), rep


# ------------------------------------------------------------------------------ Rotterdam
def read_rotterdam(raw: Path) -> tuple[pd.DataFrame, dict]:
    pts = pd.read_csv(raw / "Patients.csv")
    vf = pd.read_csv(raw / "VisualFields.csv")
    pt = pd.read_csv(raw / "VFPoints.csv")
    rep: dict = {"rows_in": len(vf)}

    vf = vf.merge(pts, on="STUDY_ID", how="left", validate="many_to_one")
    vf["eye"] = vf["SITE"].map({"OD": "R", "OS": "L"})
    if vf["eye"].isna().any():
        raise DataError("Rotterdam: unexpected SITE values")

    pt = pt.merge(vf[["FIELD_ID", "eye"]], on="FIELD_ID", how="inner", validate="many_to_one")
    pt["loc"] = [
        loc_index(to_canonical_x(x, e), y) for x, y, e in zip(pt.X, pt.Y, pt.eye, strict=True)
    ]
    if pt.duplicated(["FIELD_ID", "loc"]).any():
        raise DataError("Rotterdam: two values for one location in a field")

    tested = ~pt["loc"].isin(BLIND_IDX)
    not_seen = tested & (pt["THRESHOLD"] == -1)
    rep["threshold_minus1_set_0dB"] = int(not_seen.sum())
    pt.loc[pt["THRESHOLD"] == -1, "THRESHOLD"] = 0

    sens = pt.pivot(index="FIELD_ID", columns="loc", values="THRESHOLD").reindex(
        columns=range(N_POINTS)
    )
    td = pt.pivot(index="FIELD_ID", columns="loc", values="TOTAL_DEVIATION").reindex(
        columns=range(N_POINTS)
    )
    vf = vf.set_index("FIELD_ID").loc[sens.index].reset_index()

    age = vf["AGE"].astype(float) / DAYS_PER_YEAR
    iop = vf["IOP"].astype(float)
    rep["iop_minus1_set_missing"] = int((iop == -1).sum())
    out = pd.DataFrame(
        {
            "dataset": "rotterdam",
            "patient_id": "rotterdam:" + vf["STUDY_ID"].astype(str),
            "eye": vf["eye"],
            "age_years": age.where(age >= MIN_AGE),
            "sex": vf["SEX"].map({"M": "M", "F": "F"}).fillna("unknown"),
            "device": "HFA",
            "strategy": "Full Threshold",
            "iop": iop.where(iop >= 0),
            "md_device": vf["MD"].astype(float),
            "psd_device": np.nan,
            "_order": vf["AGE"],
        }
    )
    out["eye_id"] = out["patient_id"] + ":" + out["eye"]
    out["time_years"] = out["age_years"] - out.groupby("eye_id")["age_years"].transform("min")
    return _finalise(_with_points(out, sens.to_numpy(float), td.to_numpy(float)), ["_order"]), rep


READERS: dict[str, Callable[[Path], tuple[pd.DataFrame, dict]]] = {
    "uwhvf": read_uwhvf,
    "rotterdam": read_rotterdam,
}


def interim_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "interim"


def harmonise(data_dir: Path, keys: list[str] | None = None, *, check_raw: bool = True) -> dict:
    """Read each dataset, harmonise, validate, write visits.parquet + report. Returns the report."""
    keys = keys or list(READERS)
    frames, report = [], {}
    for key in keys:
        if key not in READERS:
            raise DataError(f"no harmoniser for {key!r} (available: {', '.join(READERS)})")
        if check_raw:
            state = summarize(verify(get_dataset(key), data_dir))
            if state != "ok":
                raise DataError(f"{key}: raw data is {state}; run `outlook data fetch {key}` first")
        df, rep = READERS[key](dataset_dir(data_dir, key))
        rep.update(_counts(df))
        frames.append(df)
        report[key] = rep

    visits = validate_visits(pd.concat(frames, ignore_index=True))
    out = interim_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    visits.to_parquet(out / "visits.parquet", index=False)
    (out / "harmonise_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_visits(data_dir: Path) -> pd.DataFrame:
    """Load and re-validate the harmonised table."""
    path = interim_dir(data_dir) / "visits.parquet"
    if not path.exists():
        raise DataError(f"{path} not found; run `outlook data harmonise` first")
    return validate_visits(pd.read_parquet(path))
