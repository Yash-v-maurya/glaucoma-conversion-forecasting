"""Tiny synthetic raw files in each dataset's real format, so harmonisation is tested offline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from glaucoma_outlook.data.grid import BLIND_IDX, COORDS, N_POINTS, TESTED_IDX
from glaucoma_outlook.data.schema import COLUMNS, SENS_COLS, TD_COLS


def td_map(seed: int, shift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    td = rng.normal(-2 + shift, 2, N_POINTS).round(2)
    td[list(BLIND_IDX)] = np.nan
    return td


def write_uwhvf(raw: Path) -> None:
    """2 patients: P1 both eyes (3 + 2 tests, Gender missing, first Age 0), P2 right eye, 'O'."""
    rows = []
    spec = [(1, "Right", np.nan, [0.0, 61.0, 62.0]), (1, "Left", np.nan, [60.0, 61.5]),
            (2, "Right", "O", [50.0, 51.0])]  # fmt: skip
    for pid, eye, gender, ages in spec:
        for n, age in enumerate(ages, start=1):
            td = td_map(pid * 100 + n)
            sens = np.nan_to_num(td, nan=0.0) + 30
            row = {
                "PatID": pid,
                "Gender": gender,
                "Eye": eye,
                "FieldN": n,
                "Age": age,
                "Time_from_Baseline": float(n - 1),
                "MTD": np.nanmean(td),
                "PSD": 2.0,
            }
            row |= {f"Sens_{i + 1}": sens[i] for i in range(N_POINTS)}
            row |= {f"TD_{i + 1}": td[i] for i in range(N_POINTS)}
            row |= {f"PD_{i + 1}": 0.0 for i in range(N_POINTS)}
            rows.append(row)
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(raw / "VF_Data.csv", index=False)


def write_rotterdam(raw: Path, left_marker_x: int = -27) -> dict:
    """1 patient, OD 2 tests + OS 2 tests, OS in native (mirrored) layout.

    Puts a unique TD marker -30 at canonical (left_marker_x, 3) for every OS test so the test can
    check it lands at the mirrored location. Returns facts the tests assert on.
    """
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"STUDY_ID": [7], "SEX": ["F"]}).to_csv(raw / "Patients.csv", index=False)
    fields = [
        (11, "OD", 20000, 15),
        (12, "OD", 20365, -1),
        (21, "OS", 20000, 14),
        (22, "OS", 20500, 16),
    ]
    pd.DataFrame(
        [
            {"STUDY_ID": 7, "FIELD_ID": f, "SITE": s, "MD": -3.0, "AGE": a, "IOP": iop}
            for f, s, a, iop in fields
        ]
    ).to_csv(raw / "VisualFields.csv", index=False)

    pts = []
    for f, site, _, _ in fields:
        td = td_map(f)
        for i, (x, y) in enumerate(COORDS):
            v_td = td[i]
            if site == "OS" and (x, y) == (left_marker_x, 3):
                v_td = -30.0
            thr = -1 if (i == TESTED_IDX[0] and f == 11) else (np.nan if np.isnan(v_td) else 28)
            if i in BLIND_IDX:
                thr = 2
            native_x = x if site == "OD" else -x  # OS stored mirrored, like the real files
            pts.append(
                {"FIELD_ID": f, "X": native_x, "Y": y, "THRESHOLD": thr, "TOTAL_DEVIATION": v_td}
            )
    pd.DataFrame(pts).to_csv(raw / "VFPoints.csv", index=False)
    return {"marker_idx": COORDS.index((left_marker_x, 3))}


def valid_visits(n_eyes: int = 2, n_visits: int = 3) -> pd.DataFrame:
    """A small, already-valid visits table for schema tests."""
    rows = []
    for e in range(n_eyes):
        eye = "R" if e % 2 == 0 else "L"
        pid = f"toy:{e // 2}"
        for v in range(n_visits):
            td = td_map(e * 10 + v)
            sens = np.where(np.isnan(td), np.nan, td + 30)
            r = {
                "dataset": "toy",
                "patient_id": pid,
                "eye": eye,
                "eye_id": f"{pid}:{eye}",
                "visit": v,
                "age_years": 60.0 + v,
                "time_years": float(v),
                "sex": "unknown",
                "device": "HFA",
                "strategy": None,
                "iop": np.nan,
                "md_device": -2.0,
                "psd_device": np.nan,
                "mtd": float(np.nanmean(td)),
            }
            r |= dict(zip(SENS_COLS, sens, strict=True)) | dict(zip(TD_COLS, td, strict=True))
            rows.append(r)
    return pd.DataFrame(rows)[COLUMNS]
