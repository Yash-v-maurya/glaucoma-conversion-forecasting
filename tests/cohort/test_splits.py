import json
from collections import Counter

import pandas as pd
import pytest

from glaucoma_outlook.cohort.splits import (
    _sha,
    check,
    freeze,
    load_splits,
    make_splits,
    split_of,
    splits_path,
)
from glaucoma_outlook.data.acquire import DataError


def eyes_table(n_patients: int = 200) -> pd.DataFrame:
    rows = []
    for p in range(n_patients):
        for eye in ("R", "L"):
            rows.append(
                {
                    "dataset": "uwhvf",
                    "patient_id": f"uwhvf:{p}",
                    "eye_id": f"uwhvf:{p}:{eye}",
                    "onset_visit": 2 if (p % 4 == 0 and eye == "R") else None,
                    "n_tests": 3 + p % 5,
                }
            )
    rows.append({"dataset": "rotterdam", "patient_id": "rotterdam:1", "eye_id": "rotterdam:1:R",
                 "onset_visit": None, "n_tests": 30})  # fmt: skip
    df = pd.DataFrame(rows)
    df["onset_visit"] = df["onset_visit"].astype("Int64")
    return df


def groups(s):
    a = s["assignment"]
    return [a["test"], *a["folds"]]


def test_zero_patient_overlap_and_full_cover():
    e = eyes_table()
    s = make_splits(e)
    flat = [p for g in groups(s) for p in g]
    assert len(flat) == len(set(flat)) == 200
    assert set(flat) == set(e.loc[e["dataset"] == "uwhvf", "patient_id"])


def test_external_dataset_never_split():
    s = make_splits(eyes_table())
    assert not any(p.startswith("rotterdam") for g in groups(s) for p in g)
    assert s["external_only"] == ["rotterdam"]


def test_deterministic_and_sized():
    a, b = make_splits(eyes_table()), make_splits(eyes_table())
    assert a == b
    assert 25 <= len(a["assignment"]["test"]) <= 35  # ~15 % of 200
    assert make_splits(eyes_table(), seed=1)["sha256"] != a["sha256"]


def test_strata_balanced_across_folds():
    e = eyes_table()
    s = make_splits(e)
    onset_pats = set(e.loc[e["onset_visit"].notna(), "patient_id"])
    per_fold = [sum(p in onset_pats for p in f) for f in s["assignment"]["folds"]]
    assert max(per_fold) - min(per_fold) <= 2


def test_split_of_maps_every_patient():
    s = make_splits(eyes_table())
    m = split_of(s)
    assert len(m) == 200
    assert Counter(m.values())["test"] == len(s["assignment"]["test"])


def test_check_detects_tampering_and_overlap():
    e = eyes_table()
    s = make_splits(e)
    check(s, e)
    bad = json.loads(json.dumps(s))
    bad["assignment"]["test"].append(bad["assignment"]["folds"][0][0])
    with pytest.raises(DataError, match="hash"):
        check(bad, e)
    bad["sha256"] = _sha(bad["assignment"])
    with pytest.raises(DataError, match="more than one"):
        check(bad, e)


def test_check_detects_changed_patients():
    s = make_splits(eyes_table())
    with pytest.raises(DataError, match="differ"):
        check(s, eyes_table(199))


def test_freeze_is_idempotent_and_guarded(tmp_path):
    e = eyes_table()
    _, st = freeze(e, tmp_path)
    assert st == "created" and splits_path(tmp_path).exists()
    assert freeze(e, tmp_path)[1] == "unchanged"
    with pytest.raises(DataError, match="--force"):
        freeze(e, tmp_path, seed=1)
    assert freeze(e, tmp_path, seed=1, force=True)[1] == "replaced"
    assert load_splits(tmp_path, e)["seed"] == 1


def test_load_missing_and_empty(tmp_path):
    with pytest.raises(DataError, match="cohort build"):
        load_splits(tmp_path)
    with pytest.raises(DataError, match="no uwhvf"):
        make_splits(eyes_table().query("dataset == 'rotterdam'"))
