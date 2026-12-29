"""Run every baseline on the UWHVF development folds and write `results/baseline_results.json`.

The locked test set and Rotterdam are never touched here (they belong to M7).
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from glaucoma_outlook.baselines import onset as O
from glaucoma_outlook.baselines import progression as P
from glaucoma_outlook.cohort.cohorts import processed_dir
from glaucoma_outlook.cohort.splits import SPLIT_DATASET, load_splits, split_of
from glaucoma_outlook.data.acquire import DataError

RESULTS_FILE = "baseline_results.json"
VERSIONED = ("glaucoma-outlook", "scikit-learn", "scikit-survival")


def results_path(data_dir: Path) -> Path:
    return Path(data_dir) / "results" / RESULTS_FILE


def _load(data_dir: Path) -> dict[str, pd.DataFrame]:
    d = processed_dir(data_dir)
    names = ("visits", "visit_labels", "eyes", "onset_landmarks")
    missing = [n for n in names if not (d / f"{n}.parquet").exists()]
    if missing:
        raise DataError(f"missing {missing} in {d}; run `outlook cohort build` first")
    return {n: pd.read_parquet(d / f"{n}.parquet") for n in names}


def dev_only(df: pd.DataFrame, folds: dict[str, str]) -> pd.DataFrame:
    """Rows of the split dataset in a development fold, with a `fold` column (test rows dropped)."""
    out = df[df["dataset"] == SPLIT_DATASET].copy()
    out["fold"] = out["patient_id"].map(folds)
    if out["fold"].isna().any():
        raise DataError("rows whose patient is not in the split file")
    return out[out["fold"] != "test"].reset_index(drop=True)


def run(
    data_dir: Path,
    pcfg: P.ProgressionConfig | None = None,
    ocfg: O.OnsetConfig | None = None,
    methods: tuple[str, ...] = O.METHODS,
) -> dict:
    pcfg, ocfg = pcfg or P.ProgressionConfig(), ocfg or O.OnsetConfig()
    t0 = time.perf_counter()
    tab = _load(data_dir)
    splits = load_splits(data_dir, tab["eyes"])
    folds = split_of(splits)

    fr = dev_only(P.forecast_rows(tab["visits"], tab["eyes"], pcfg), folds)
    pr = dev_only(P.poplr_rows(tab["visits"], tab["eyes"], pcfg), folds)
    lm = dev_only(tab["onset_landmarks"], folds)
    feats = O.features(lm, tab["visits"], tab["visit_labels"], tab["eyes"])
    onset_res, _ = O.cross_validate(feats, ocfg, methods)

    report = {
        "scope": f"{SPLIT_DATASET} development folds only (locked test set and external data "
        "unused)",
        "splits_sha256": splits["sha256"],
        "versions": {p: version(p) for p in VERSIONED},
        "progression": {
            "config": pcfg.model_dump(),
            "forecast": P.evaluate_forecasts(fr, pcfg),
            "poplr": P.evaluate_poplr(pr, pcfg),
        },
        "onset": {
            "config": ocfg.model_dump(),
            "features": O.FEATURES,
            "rows": len(feats),
            "eyes": int(feats["eye_id"].nunique()),
            "patients": int(feats["patient_id"].nunique()),
            "methods": onset_res,
        },
        "seconds": round(time.perf_counter() - t0, 1),
    }
    path = results_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
