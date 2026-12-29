"""M9 CSV upload: valid layouts, every format error, identifier columns, never raises."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from glaucoma_outlook.api.upload import eye_to_csv, identifying, parse_csv, template
from glaucoma_outlook.data.grid import BLIND_IDX
from glaucoma_outlook.engine import EyeHistory
from glaucoma_outlook.engine.outlook import native_order, prepare
from tests.engine.helpers import field_series, history


def to_csv(h: dict, points: int = 54, extra: dict | None = None, header=None) -> str:
    """CSV text from an EyeHistory dict (one row per test)."""
    blind = {k for k, i in enumerate(native_order(h["eye"])) if i in BLIND_IDX}
    keep = [k for k in range(54) if points == 54 or k not in blind]
    cols = header or ["years", "eye", "age", "sex", *(f"td_{i}" for i in range(1, points + 1))]
    cols += list(extra or {})
    lines = [",".join(cols)]
    for v in h["visits"]:
        td = ["" if v["td"][k] is None else f"{v['td'][k]:.2f}" for k in keep]
        row = [f"{v['years']}", h["eye"], "" if v["age"] is None else f"{v['age']}", h["sex"], *td]
        lines.append(",".join(row + [str(x) for x in (extra or {}).values()]))
    return "\n".join(lines) + "\n"


@pytest.fixture
def eye():
    y, td = field_series(3, n=5)
    return history(y, td, eye="L", sex="F")


def same(parsed: EyeHistory, h: dict) -> None:
    a, _ = prepare(parsed)
    b, _ = prepare(EyeHistory.model_validate(h))
    np.testing.assert_allclose(a.full, b.full, atol=0.006)  # 2 decimals in the CSV
    np.testing.assert_allclose(a.t, b.t)


@pytest.mark.parametrize("points", [54, 52])
def test_valid_upload_round_trips(eye, points):
    p = parse_csv(to_csv(eye, points).encode("utf-8-sig"))  # spreadsheet BOM is fine
    assert p.errors == [] and p.eye.eye == "L" and p.eye.sex == "F" and p.eye.pattern == "24-2"
    same(p.eye, eye)


def test_aliases_spacing_and_ignored_columns(eye):
    text = to_csv(eye, extra={"IOP": 18})
    text = text.replace("years,eye,age,sex", " Time_Years , Laterality,Age,Gender", 1)
    text = text.replace(",L,", ",OS,")
    p = parse_csv(text)
    assert p.errors == [] and p.eye.eye == "L"
    assert p.warnings == ["Ignored column(s): iop."]


@pytest.mark.parametrize(
    "column", ["name", "Patient Name", "MRN", "DOB", "date_of_birth", "patient_id", "PatID",
               "exam_date", "Email", "subject", "eye_id"],
)  # fmt: skip
def test_identifier_columns_are_refused_without_echo(eye, column):
    p = parse_csv(to_csv(eye, extra={column: "Jane-Doe-1957"}))
    assert p.eye is None and len(p.errors) == 1 and "identifying" in p.errors[0]
    assert "Jane" not in p.errors[0] and "1957" not in p.errors[0]


def test_identifier_rule():
    assert not any(identifying(c) for c in ("years", "age", "eye", "sex", "iop", "md", "td_1"))
    assert all(identifying(c) for c in ("first_name", "hospital_number", "visitdate", "uid"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: "", "empty"),
        (lambda t: t.splitlines()[0] + "\n", "no rows"),
        (lambda t: t.replace("years,eye,age,", "visit,eye,visit_age,", 1), "No `years` column"),
        (lambda t: t.replace(",eye,", ",side_x,", 1), "No `eye` column"),
        (lambda t: t.replace("td_", "sens_"), "Only sensitivity"),
        (lambda t: t.replace("td_", "x_"), "No TD columns"),
        (lambda t: t.replace(",L,", ",Q,"), "not recognised"),
        (lambda t: t.replace(",L,", ",R,", 1), "one eye per file"),
        (lambda t: t.replace(",L,", ",,"), "eye column is blank"),
        (lambda t: t.replace("years,eye", "years,years", 1), "same name"),
        (lambda t: t.replace("\n0.0,", "\n,", 1), "`years` is blank in row(s) [1]"),
        (lambda t: t.replace("\n0.0,", "\nsoon,", 1), "row 1, column years"),
        (lambda t: t + '"unclosed\n', "Could not read"),
    ],
)
def test_format_errors(eye, change, message):
    p = parse_csv(change(to_csv(eye)))
    assert p.eye is None and any(message in e for e in p.errors), p.errors


def test_several_values_are_counted_not_repeated(eye):
    p = parse_csv(to_csv(eye).replace(",L,", ",Jane Doe,", 1))
    assert "2 different values" in p.errors[0] and "Jane" not in p.errors[0]


def test_too_many_td_columns(eye):
    p = parse_csv(to_csv(eye, extra={"td_55": 0}))
    assert p.eye is None and "beyond td_54" in p.errors[0]


def test_unknown_sex_warns_and_scope_is_left_to_the_engine(eye):
    h = eye | {"sex": "X"}
    p = parse_csv(to_csv(h))
    assert p.eye.sex == "unknown" and "not recognised" in p.warnings[0]
    blank_td = to_csv(eye).splitlines()
    blank_td[2] = blank_td[2].replace(blank_td[2].split(",")[5], "", 1)
    p = parse_csv("\n".join(blank_td))
    assert p.eye is not None  # a blank TD is a scope question: the engine refuses it
    assert "missing in test(s) [2]" in prepare(p.eye)[1][0]


@pytest.mark.parametrize("sep", [";", "\t"])
def test_semicolon_and_tab_files_with_decimal_commas(eye, sep):
    text = to_csv(eye).replace(",", sep)
    p = parse_csv(text.replace(".", ","))  # European export: -3,25
    assert p.errors == [] and p.eye.eye == "L"
    same(p.eye, eye)


def test_years_taken_from_age_when_missing(eye):
    lines = to_csv(eye).splitlines()
    lines = [",".join(x.split(",")[1:]) for x in lines]  # drop the years column
    p = parse_csv("\n".join(lines))
    assert p.errors == [] and "taken from `age`" in p.warnings[0]
    ages = [v["age"] for v in eye["visits"]]
    np.testing.assert_allclose([v.years for v in p.eye.visits], np.subtract(ages, ages[0]))


def test_eye_to_csv_round_trips(eye):
    h = EyeHistory.model_validate(eye)
    p = parse_csv(eye_to_csv(h))
    assert p.errors == [] and p.warnings == []
    a, b = prepare(p.eye)[0], prepare(h)[0]
    np.testing.assert_allclose(a.full, b.full, atol=1e-9)
    np.testing.assert_allclose(a.t, b.t)
    assert p.eye.sex == h.sex


def test_template_parses_as_header_only():
    assert parse_csv(template()).errors == [
        "The file has a header but no rows: add one row per test."
    ]  # fmt: skip


@settings(max_examples=150, deadline=None)
@given(st.one_of(st.binary(max_size=400), st.text(max_size=400)))
def test_never_raises(blob):
    p = parse_csv(blob)
    assert (p.eye is None) == bool(p.errors)
