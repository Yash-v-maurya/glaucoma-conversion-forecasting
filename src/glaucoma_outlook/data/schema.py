"""The harmonised `visits` table: one row per visual-field test, every dataset in one layout.

Rules every row satisfies (enforced by `validate_visits`):
- 54 sensitivity (`sens_*`) and 54 total-deviation (`td_*`) values in right-eye 24-2 layout;
  blind spots (LocID 26, 35) are NaN, all other 52 points are present;
- `sex` is M / F / unknown (missing is never imputed);
- per eye, `visit` runs 0..n-1 in time order, `time_years` starts at 0 and strictly increases;
- `mtd` = mean TD over the 52 tested points (computed the same way for every dataset);
  `md_device` / `psd_device` keep whatever the source reported (methods differ by device).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel, Field, field_validator, model_validator

from glaucoma_outlook.data.grid import BLIND_IDX, N_POINTS, TESTED_IDX

SENS_COLS = [f"sens_{i}" for i in range(1, N_POINTS + 1)]
TD_COLS = [f"td_{i}" for i in range(1, N_POINTS + 1)]
BLIND_COLS = [SENS_COLS[i] for i in BLIND_IDX] + [TD_COLS[i] for i in BLIND_IDX]
TESTED_COLS = [SENS_COLS[i] for i in TESTED_IDX] + [TD_COLS[i] for i in TESTED_IDX]
META_COLS = [
    "dataset", "patient_id", "eye", "eye_id", "visit", "age_years", "time_years", "sex",
    "device", "strategy", "iop", "md_device", "psd_device", "mtd",
]  # fmt: skip
COLUMNS = META_COLS + SENS_COLS + TD_COLS
SEXES = ("M", "F", "unknown")
MIN_AGE = 5.0  # automated perimetry is not performed below ~5 years; younger ages are errors


def _f(lo: float, hi: float, nullable: bool = True) -> pa.Column:
    return pa.Column(float, pa.Check.in_range(lo, hi), nullable=nullable, coerce=True)


def _eye_rules(df: pd.DataFrame) -> bool:
    g = df.groupby("eye_id", sort=False)
    contiguous = (g["visit"].transform("min") == 0).all() and (
        g["visit"].transform("max") + 1 == g["visit"].transform("size")
    ).all()
    ordered = df.sort_values(["eye_id", "visit"])
    first_zero = (ordered.groupby("eye_id")["time_years"].first() == 0).all()
    increasing = (ordered.groupby("eye_id")["time_years"].diff().dropna() > 0).all()
    return bool(contiguous and first_zero and increasing)


VISITS_SCHEMA = pa.DataFrameSchema(
    {
        "dataset": pa.Column(str),
        "patient_id": pa.Column(str),
        "eye": pa.Column(str, pa.Check.isin(["R", "L"])),
        "eye_id": pa.Column(str),
        "visit": pa.Column(int, pa.Check.ge(0), coerce=True),
        "age_years": _f(MIN_AGE, 110),
        "time_years": _f(0, 60, nullable=False),
        "sex": pa.Column(str, pa.Check.isin(SEXES)),
        "device": pa.Column(str),
        "strategy": pa.Column(str, nullable=True),
        "iop": _f(0, 80),
        # wide physical ranges: implausible-but-recorded tests (e.g. mtd > +10 dB from
        # false positives) are kept here and excluded, with counts, in M3 cohort rules
        "md_device": _f(-40, 25),
        "psd_device": _f(0, 30),
        "mtd": _f(-40, 25, nullable=False),
        **{c: _f(0, 55) for c in SENS_COLS},
        **{c: _f(-45, 35) for c in TD_COLS},
    },
    checks=[
        pa.Check(
            lambda d: (d["eye_id"] == d["patient_id"] + ":" + d["eye"]).all(),
            error="eye_id must be '<patient_id>:<eye>'",
        ),
        pa.Check(
            lambda d: (d["patient_id"].str.split(":").str[0] == d["dataset"]).all(),
            error="patient_id must be prefixed with '<dataset>:'",
        ),
        pa.Check(
            lambda d: not d.duplicated(["eye_id", "visit"]).any(), error="duplicate (eye_id, visit)"
        ),
        pa.Check(lambda d: d[BLIND_COLS].isna().all().all(), error="blind spots must be NaN"),
        pa.Check(
            lambda d: d[TESTED_COLS].notna().all().all(),
            error="all 52 tested points must be present",
        ),
        pa.Check(
            lambda d: np.allclose(d["mtd"], d[[TD_COLS[i] for i in TESTED_IDX]].mean(axis=1)),
            error="mtd must equal the mean TD of the 52 tested points",
        ),
        pa.Check(
            _eye_rules, error="per eye: visit 0..n-1, time starts at 0 and strictly increases"
        ),
    ],
    strict=True,
    ordered=True,
)


def validate_visits(df: pd.DataFrame) -> pd.DataFrame:
    """Validate (and dtype-coerce) a visits table. Raises pandera SchemaErrors with all failures."""
    return VISITS_SCHEMA.validate(df, lazy=True)


# ------------------------------------------------------------------- single-record I/O model
def _nan_to_none(v: float | None) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


class Visit(BaseModel):
    """One visual-field test, for APIs and uploads. Same rules as a row of the visits table."""

    age_years: float | None = Field(default=None, ge=MIN_AGE, le=110)
    time_years: float = Field(ge=0)
    sex: str = "unknown"
    eye: str
    iop: float | None = Field(default=None, ge=0, le=80)
    sens: list[float | None] = Field(min_length=N_POINTS, max_length=N_POINTS)
    td: list[float | None] = Field(min_length=N_POINTS, max_length=N_POINTS)

    @field_validator("sex")
    @classmethod
    def _sex(cls, v: str) -> str:
        if v not in SEXES:
            raise ValueError(f"sex must be one of {SEXES}")
        return v

    @field_validator("eye")
    @classmethod
    def _eye(cls, v: str) -> str:
        if v not in ("R", "L"):
            raise ValueError("eye must be 'R' or 'L'")
        return v

    @model_validator(mode="after")
    def _points(self) -> Visit:
        for name, vals, lo, hi in (("sens", self.sens, 0, 55), ("td", self.td, -45, 35)):
            for i, v in enumerate(vals):
                if i in BLIND_IDX:
                    if v is not None:
                        raise ValueError(f"{name}[{i + 1}] is a blind spot and must be empty")
                elif v is None or not (lo <= v <= hi):
                    raise ValueError(f"{name}[{i + 1}] must be a number in [{lo}, {hi}]")
        return self

    @property
    def mtd(self) -> float:
        return float(np.mean([self.td[i] for i in TESTED_IDX]))

    @classmethod
    def from_row(cls, row: pd.Series) -> Visit:
        return cls(
            age_years=_nan_to_none(row["age_years"]),
            time_years=float(row["time_years"]),
            sex=row["sex"],
            eye=row["eye"],
            iop=_nan_to_none(row["iop"]),
            sens=[_nan_to_none(row[c]) for c in SENS_COLS],
            td=[_nan_to_none(row[c]) for c in TD_COLS],
        )
