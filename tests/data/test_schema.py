import numpy as np
import pandera.errors as pe
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from glaucoma_outlook.data.grid import BLIND_IDX, TESTED_IDX
from glaucoma_outlook.data.schema import SENS_COLS, TD_COLS, Visit, validate_visits

from .factories import valid_visits


def test_valid_table_passes():
    validate_visits(valid_visits())


def _fails(df, match):
    with pytest.raises(pe.SchemaErrors, match=match):
        validate_visits(df)


def test_blind_spot_must_be_nan():
    df = valid_visits()
    df.loc[0, TD_COLS[BLIND_IDX[0]]] = -1.0
    _fails(df, "blind spots")


def test_tested_point_must_be_present():
    df = valid_visits()
    df.loc[0, TD_COLS[TESTED_IDX[0]]] = np.nan
    _fails(df, "52 tested points")


def test_duplicate_visit_rejected():
    df = valid_visits()
    df.loc[1, "visit"] = 0
    _fails(df, "duplicate")


def test_time_must_start_at_zero_and_increase():
    df = valid_visits()
    df.loc[0, "time_years"] = 0.5
    _fails(df, "time starts at 0")
    df = valid_visits()
    df.loc[2, "time_years"] = 1.0  # equal to visit 1
    _fails(df, "strictly increases")


def test_bad_categories_and_ranges():
    for col, val, msg in [
        ("sex", "O", "isin"),
        ("eye", "X", "isin"),
        (SENS_COLS[0], 80.0, "in_range"),
        ("age_years", 2.0, "in_range"),
    ]:
        df = valid_visits()
        df.loc[0, col] = val
        _fails(df, msg)


def test_mtd_must_match_points():
    df = valid_visits()
    df.loc[0, "mtd"] += 1
    _fails(df, "mtd must equal")


def test_eye_id_consistency():
    df = valid_visits()
    df.loc[0, "eye_id"] = "toy:0:L"
    _fails(df, "eye_id")


def test_extra_column_rejected():
    df = valid_visits()
    df["oops"] = 1
    _fails(df, "oops")


def test_visit_model_roundtrip_from_row():
    row = valid_visits().iloc[0]
    v = Visit.from_row(row)
    assert v.td[BLIND_IDX[0]] is None and v.sex == "unknown"
    assert v.mtd == pytest.approx(row["mtd"])


def test_visit_model_rejections():
    good = Visit.from_row(valid_visits().iloc[0]).model_dump()
    for change in [
        {"td": good["td"][:-1]},
        {"eye": "left"},
        {"sex": "X"},
        {"td": [0.0] * 54},
        {"age_years": 1.0},
    ]:
        with pytest.raises(ValidationError):
            Visit(**(good | change))


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-40, 30), min_size=52, max_size=52))
def test_visit_mtd_is_mean_of_tested_points(values):
    td = [None] * 54
    for i, val in zip(TESTED_IDX, values, strict=True):
        td[i] = val
    sens = [None if x is None else 20.0 for x in td]
    v = Visit(time_years=0, eye="R", td=td, sens=sens)
    assert v.mtd == pytest.approx(float(np.mean(values)))
