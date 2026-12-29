"""Real downloads from the internet. Opt-in: `uv run pytest -m network`."""

import csv

import pytest

from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset

pytestmark = pytest.mark.network


def test_uwhvf_fetches_and_matches_published_counts(tmp_path):
    ds = get_dataset("uwhvf")
    assert all(s.status == "ok" for s in F.fetch(ds, tmp_path))
    with open(F.dataset_dir(tmp_path, "uwhvf") / "VF_Data.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 28_943  # tests (dataset README)
    assert len({r["PatID"] for r in rows}) == 3_871  # patients
    assert len({(r["PatID"], r["Eye"]) for r in rows}) == 7_428  # eyes


def test_rotterdam_fetches_and_matches_published_cohort(tmp_path):
    res = F.fetch(get_dataset("rotterdam"), tmp_path, accept_licence=True)
    assert F.summarize(res) == "ok"
    root = F.dataset_dir(tmp_path, "rotterdam")
    with open(root / "Patients.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 139  # patients (Bryan et al. 2013)
    with open(root / "VisualFields.csv", newline="") as fh:
        fields = list(csv.DictReader(fh))
    assert len(fields) == 4_863
    assert {f["SITE"] for f in fields} == {"OD", "OS"}  # both eyes
    with open(root / "VFPoints.csv", newline="") as fh:
        assert sum(1 for _ in fh) - 1 == 4_863 * 54  # 24-2: 54 points per test


def test_harmonise_real_data_counts_and_layout(tmp_path):
    import numpy as np
    import pandas as pd

    from glaucoma_outlook.data.grid import COORDS, TESTED_IDX
    from glaucoma_outlook.data.harmonise import harmonise, load_visits
    from glaucoma_outlook.data.schema import TD_COLS

    F.fetch(get_dataset("uwhvf"), tmp_path)
    F.fetch(get_dataset("rotterdam"), tmp_path, accept_licence=True)
    coords = pd.read_csv(F.dataset_dir(tmp_path, "uwhvf") / "Coord_242.csv")
    assert list(zip(coords.X, coords.Y, strict=True)) == list(COORDS)  # grid constant == source

    rep = harmonise(tmp_path)
    assert (rep["uwhvf"]["tests"], rep["uwhvf"]["patients"], rep["uwhvf"]["eyes"]) == (
        28_943,
        3_871,
        7_428,
    )
    assert (rep["rotterdam"]["tests"], rep["rotterdam"]["patients"], rep["rotterdam"]["eyes"]) == (
        4_863,
        139,
        278,
    )
    assert rep["rotterdam"]["sex"] == {"M": 80, "F": 59}  # Bryan et al. 2013

    v = load_visits(tmp_path)
    cols = [TD_COLS[i] for i in TESTED_IDX]
    for ds in ("uwhvf", "rotterdam"):  # mirroring check: left and right mean maps agree
        sub = v[v.dataset == ds]
        r = np.corrcoef(sub[sub.eye == "R"][cols].mean(), sub[sub.eye == "L"][cols].mean())[0, 1]
        assert r > 0.8, (ds, r)


def test_grape_fetches(tmp_path):
    assert F.summarize(F.fetch(get_dataset("grape"), tmp_path)) == "ok"


def test_harvard_gdp_metadata_fetches_without_the_9gb_zip(tmp_path):
    res = F.fetch(get_dataset("harvard_gdp"), tmp_path, accept_licence=True)
    assert "dataset.zip" not in {s.name for s in res}
    assert F.summarize(res) == "ok"
