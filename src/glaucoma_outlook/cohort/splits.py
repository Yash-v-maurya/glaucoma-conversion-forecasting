"""Frozen, patient-grouped splits for UWHVF.

Every patient (both eyes) lands in exactly one place: the locked internal **test** set (also the
source of demo eyes, E6) or one of `n_folds` development folds. Strata (any confirmed onset x
long history) are shuffled with a fixed seed and dealt round-robin, so folds are balanced.
Rotterdam is never split: it is external test data only.

The file stores a SHA-256 of its assignment; `load_splits` refuses an edited file or a visits
table whose patients differ from the ones the split was made for.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from glaucoma_outlook.data.acquire import DataError

SPLIT_DATASET = "uwhvf"
EXTERNAL = ("rotterdam",)
VERSION = 1


def _sha(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def splits_path(data_dir: Path) -> Path:
    return Path(data_dir) / "splits" / f"{SPLIT_DATASET}_v{VERSION}.json"


def make_splits(
    eyes: pd.DataFrame, *, n_folds: int = 5, test_frac: float = 0.15, seed: int = 20261117
) -> dict:
    """Assign every `SPLIT_DATASET` patient in the eyes table to 'test' or a fold."""
    e = eyes[eyes["dataset"] == SPLIT_DATASET]
    if e.empty:
        raise DataError(f"no {SPLIT_DATASET} eyes to split")
    pat = e.groupby("patient_id").agg(
        onset=("onset_visit", lambda s: bool(s.notna().any())), long=("n_tests", "max")
    )
    pat["stratum"] = pat["onset"].astype(int) * 2 + (pat["long"] >= 5).astype(int)
    rng = np.random.default_rng(seed)
    test, folds = [], [[] for _ in range(n_folds)]
    for _, grp in pat.groupby("stratum"):
        ids = sorted(grp.index)
        rng.shuffle(ids)
        n_test = round(len(ids) * test_frac)
        test += ids[:n_test]
        for k, pid in enumerate(ids[n_test:]):
            folds[k % n_folds].append(pid)
    assignment = {"test": sorted(test), "folds": [sorted(f) for f in folds]}
    patients = sorted(pat.index)
    return {
        "version": VERSION,
        "dataset": SPLIT_DATASET,
        "external_only": list(EXTERNAL),
        "seed": seed,
        "n_folds": n_folds,
        "test_frac": test_frac,
        "n_patients": len(patients),
        "patients_sha256": _sha(patients),
        "assignment": assignment,
        "sha256": _sha(assignment),
    }


def check(splits: dict, eyes: pd.DataFrame | None = None) -> None:
    """Raise DataError if the file was edited, patients overlap, or patients don't match `eyes`."""
    a = splits["assignment"]
    if _sha(a) != splits["sha256"]:
        raise DataError("split file was modified (hash mismatch)")
    groups = [a["test"], *a["folds"]]
    all_ids = [p for g in groups for p in g]
    if len(all_ids) != len(set(all_ids)):
        raise DataError("a patient appears in more than one split")
    if eyes is not None:
        current = sorted(eyes.loc[eyes["dataset"] == splits["dataset"], "patient_id"].unique())
        if _sha(current) != splits["patients_sha256"] or sorted(all_ids) != current:
            raise DataError("patients in the data differ from the frozen split; rebuild needed")


def freeze(eyes: pd.DataFrame, data_dir: Path, *, force: bool = False, **kw) -> tuple[dict, str]:
    """Write the split file once. Re-running is a no-op if the result is identical.

    Returns (splits, status) with status 'created' | 'unchanged' | 'replaced'.
    """
    new = make_splits(eyes, **kw)
    path = splits_path(data_dir)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("sha256") == new["sha256"]:
            return old, "unchanged"
        if not force:
            raise DataError(f"{path} exists with a different assignment; use --force to replace")
        status = "replaced"
    else:
        status = "created"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new, indent=1), encoding="utf-8")
    return new, status


def load_splits(data_dir: Path, eyes: pd.DataFrame | None = None) -> dict:
    path = splits_path(data_dir)
    if not path.exists():
        raise DataError(f"{path} not found; run `outlook cohort build` first")
    splits = json.loads(path.read_text(encoding="utf-8"))
    check(splits, eyes)
    return splits


def split_of(splits: dict) -> dict[str, str]:
    """patient_id -> 'test' | 'fold0'..'foldK-1'."""
    a = splits["assignment"]
    out = dict.fromkeys(a["test"], "test")
    for k, f in enumerate(a["folds"]):
        out |= dict.fromkeys(f, f"fold{k}")
    return out
