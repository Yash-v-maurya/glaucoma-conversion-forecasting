"""M10 wording and the PDF report."""

import re

import numpy as np
import pytest

from glaucoma_outlook.engine.outlook import prepare
from glaucoma_outlook.engine.schema import EyeHistory
from glaucoma_outlook.ui import pdf as P
from glaucoma_outlook.ui import views as V
from tests.engine.helpers import field_series, history, toy_engine
from tests.engine.test_outlook import flat

FORBIDDEN = re.compile(r"healthy|guarantee|normal eye|\bdiagnos(?!is\.)", re.I)


@pytest.fixture(scope="module")
def results():
    eng = toy_engine()
    out = []
    for s in range(40):
        h = EyeHistory.model_validate(history(*field_series(s)))
        out.append((h, eng.predict(h)))
    out.append((None, eng.predict(history(*flat(2)))))  # refused
    return out


def test_wording_rules(results):
    pathways = set()
    for _, r in results:
        pathways.add(r.pathway)
        words = "\n".join(V.patient_text(r))
        words += "\n".join(df.to_string() for df in V.clinician_tables(r).values())
        assert not FORBIDDEN.search(words), words
        if r.pathway == "at_risk":
            assert "%" not in words and "not percentages" in words
    assert pathways == {"at_risk", "needs_confirmation", "field_loss", None}


def test_refused_text_lists_reasons(results):
    r = results[-1][1]
    assert V.patient_text(r)[1].startswith("At least 3") and V.clinician_tables(r) == {}


def test_trajectory_frame(results):
    h, r = next((h, r) for h, r in results if r.pathway == "field_loss")
    p, _ = prepare(h)
    f = V.trajectory_frame(p, r)
    measured = f[f["kind"] == "measured"]
    assert len(measured) == len(p.t) and measured["years"].iloc[-1] == 0
    np.testing.assert_allclose(measured["mtd"], p.mtd)
    fc = f[f["kind"] == "forecast"]
    assert fc["years"].tolist() == [0, 1, 2, 3, 4, 5]
    assert (fc["low_90"].dropna() <= fc["low_80"].dropna()).all()
    assert not any("." in c for c in f.columns)
    assert V.chart(f).to_dict()["layer"]


def test_headline_for_every_pathway(results):
    seen = {}
    for _, r in results:
        seen.setdefault(r.pathway, V.headline(r))
    assert seen[None] == []
    assert [x[0] for x in seen["at_risk"]] == ["Risk within 2 yr", "Risk within 3 yr", "Next test"]
    assert seen["at_risk"][0][1] in {"Low", "Raised", "High"}
    assert seen["needs_confirmation"][0][:2] == ("Next step", "Repeat test")
    labels = [x[0] for x in seen["field_loss"]]
    assert labels == ["Stage", "Mean TD now", "Speed", "In 5 years", "Next test"]
    for items in seen.values():  # short values: they must fit a metric tile
        assert all(len(v) <= 14 and "%" not in v for _, v, _ in items)


@pytest.mark.parametrize("side", ["R", "L"])
def test_field_frame_layout(side):
    h = EyeHistory.model_validate(history(*field_series(3), eye=side))
    p, _ = prepare(h)
    f = V.field_frame(p, side)
    assert len(f) == 52 and f["td"].notna().all()
    # the blind spot (x = +15 canonical) is missing on the temporal side as printed
    sign = 1 if side == "R" else -1
    row = f[f["y"].isin([3, -3])]
    assert sign * 15 not in set(row["x"]) and -sign * 15 in set(row["x"])
    assert V.field_chart(f).to_dict()["layer"]


def test_eye_caption_and_tests_frame():
    h = EyeHistory.model_validate(history(*field_series(3, n=5), eye="L"))
    assert V.eye_caption(h).startswith("5 tests over") and V.eye_caption(h).endswith("left eye")
    p, _ = prepare(h)
    t = V.tests_frame(p)
    assert list(t.columns) == ["test", "years", "age", "mean TD (dB)"] and len(t) == 5


def test_pdf_report_for_every_kind(results):
    seen = set()
    for h, r in results:
        if r.pathway in seen:
            continue
        seen.add(r.pathway)
        summary = None if h is None else V.summary_table(prepare(h)[0], h.eye)
        b = P.report(r, summary, "Demo")
        assert b.startswith(b"%PDF") and len(b) > 1500


def test_plain_escapes_markdown_but_keeps_code():
    assert V.plain("![x](http://a/b.png)") == r"\!\[x\](http\://a/b.png)"
    assert V.plain("<img src=x> **b** :red[c]") == r"\<img src=x\> \*\*b\*\* \:red\[c\]"
    assert V.plain("No `years` column (R / L).") == "No `years` column (R / L)."


def test_latin1_transliteration():
    text = f"{chr(0x2212)} 6 dB {chr(0x2264)} {chr(0x2026)} {chr(0x3B1)}"
    assert P.latin1(text) == "- 6 dB <= ... ?"
