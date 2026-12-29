"""Hand-built eyes for M3 tests: flat fields with an optional, clearly glaucomatous cluster."""

from __future__ import annotations

import numpy as np
import pandas as pd

from glaucoma_outlook.data.grid import BLIND_IDX, N_POINTS, loc_index
from glaucoma_outlook.data.schema import COLUMNS, SENS_COLS, TD_COLS

# superior arcuate cluster: 3 contiguous points, one deep
CLUSTER = {(-9, 15): -12.0, (-3, 15): -7.0, (3, 15): -7.0}


def td(points: dict[tuple[int, int], float] | None = None, base: float = 0.0) -> np.ndarray:
    v = np.full(N_POINTS, base)
    for (x, y), val in (points or {}).items():
        v[loc_index(x, y)] = val
    v[list(BLIND_IDX)] = np.nan
    return v


def visits(spec: dict[str, list[tuple[float, bool | float]]], dataset: str = "toy") -> pd.DataFrame:
    """spec: {"<pid>:<eye>": [(time, loss), ...]}; loss=True adds CLUSTER, a float sets flat TD."""
    rows = []
    for key, tests in spec.items():
        pid_local, eye = key.split(":")
        pid = f"{dataset}:{pid_local}"
        for k, (t, loss) in enumerate(tests):
            field = td(CLUSTER) if loss is True else td(base=0.0 if loss is False else loss)
            r = {
                "dataset": dataset, "patient_id": pid, "eye": eye, "eye_id": f"{pid}:{eye}",
                "visit": k, "age_years": 60.0 + t, "time_years": float(t), "sex": "unknown",
                "device": "HFA", "strategy": None, "iop": np.nan, "md_device": np.nan,
                "psd_device": np.nan, "mtd": float(np.nanmean(field)),
            }  # fmt: skip
            sens = np.where(np.isnan(field), np.nan, field + 30)
            r |= dict(zip(SENS_COLS, sens, strict=True)) | dict(zip(TD_COLS, field, strict=True))
            rows.append(r)
    return pd.DataFrame(rows)[COLUMNS]
