import json

import numpy as np
import pandas as pd
import pytest

from glaucoma_outlook.data import harmonise as H
from glaucoma_outlook.data.acquire import DataError, dataset_dir
from glaucoma_outlook.data.grid import BLIND_IDX, TESTED_IDX
from glaucoma_outlook.data.schema import SENS_COLS, TD_COLS

from .factories import write_rotterdam, write_uwhvf


@pytest.fixture
def raw(tmp_path):
    write_uwhvf(dataset_dir(tmp_path, "uwhvf"))
    facts = write_rotterdam(dataset_dir(tmp_path, "rotterdam"))
    return tmp_path, facts


def test_uwhvf_rules(raw):
    data_dir, _ = raw
    df, rep = H.read_uwhvf(dataset_dir(data_dir, "uwhvf"))
    assert len(df) == 7 and df["eye_id"].nunique() == 3
    assert set(df["eye"]) == {"R", "L"}
    assert set(df["sex"]) == {"unknown"}  # missing and "O" both -> unknown, never imputed
    assert rep["age_under_5_set_missing"] == 1 and df["age_years"].isna().sum() == 1
    first = df[df.eye_id == "uwhvf:1:R"].sort_values("visit")
    assert first["time_years"].tolist() == [0.0, 1.0, 2.0]  # rows were shuffled on disk
    assert df[SENS_COLS[BLIND_IDX[0]]].isna().all()  # raw blind-spot sensitivity dropped


def test_rotterdam_rules(raw):
    data_dir, facts = raw
    df, rep = H.read_rotterdam(dataset_dir(data_dir, "rotterdam"))
    assert len(df) == 4 and set(df["eye_id"]) == {"rotterdam:7:R", "rotterdam:7:L"}
    left = df[df.eye == "L"]
    assert (left[TD_COLS[facts["marker_idx"]]] == -30).all()  # mirrored to canonical layout
    assert rep["threshold_minus1_set_0dB"] == 1
    assert df[SENS_COLS[TESTED_IDX[0]]].min() == 0
    assert rep["iop_minus1_set_missing"] == 1 and df["iop"].isna().sum() == 1
    od = df[df.eye == "R"].sort_values("visit")
    assert od["age_years"].iloc[0] == pytest.approx(20000 / 365.25)
    assert od["time_years"].tolist() == pytest.approx([0.0, 365 / 365.25])
    assert set(df["sex"]) == {"F"} and set(df["strategy"]) == {"Full Threshold"}


def test_harmonise_writes_parquet_and_report(raw):
    data_dir, _ = raw
    rep = H.harmonise(data_dir, check_raw=False)
    assert rep["uwhvf"]["tests"] == 7 and rep["rotterdam"]["eyes"] == 2
    visits = H.load_visits(data_dir)
    assert len(visits) == 11 and set(visits["dataset"]) == {"uwhvf", "rotterdam"}
    saved = json.loads((H.interim_dir(data_dir) / "harmonise_report.json").read_text())
    assert saved == rep
    np.testing.assert_allclose(visits["mtd"], visits[[TD_COLS[i] for i in TESTED_IDX]].mean(axis=1))


def test_harmonise_refuses_unverified_raw_data(raw):
    data_dir, _ = raw
    with pytest.raises(DataError, match="outlook data fetch"):
        H.harmonise(data_dir, ["uwhvf"])  # synthetic file != pinned hash


def test_unknown_dataset_and_missing_output(tmp_path):
    with pytest.raises(DataError, match="no harmoniser"):
        H.harmonise(tmp_path, ["grape"], check_raw=False)
    with pytest.raises(DataError, match="outlook data harmonise"):
        H.load_visits(tmp_path)


def test_rotterdam_off_grid_point_is_an_error(raw):
    data_dir, _ = raw
    p = dataset_dir(data_dir, "rotterdam") / "VFPoints.csv"
    pts = pd.read_csv(p)
    pts.loc[0, "X"] = 99
    pts.to_csv(p, index=False)
    with pytest.raises(KeyError, match="not a 24-2 location"):
        H.read_rotterdam(dataset_dir(data_dir, "rotterdam"))
