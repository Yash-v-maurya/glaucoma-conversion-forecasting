import json

import numpy as np
import pandas as pd
import pytest

from glaucoma_outlook.cohort.cohorts import (
    CohortConfig,
    build,
    exclude_tests,
    label,
    landmark_rows,
    stage,
)

from .helpers import visits

CFG1 = CohortConfig(min_context=1)  # horizons 2 and 3 yr


def rows(t, flags, cfg=CFG1):
    out = landmark_rows("e", np.array(t, float), np.array(flags, bool), cfg)
    return {r["anchor_visit"]: (r["y_2y"], r["m_2y"], r["y_3y"], r["m_3y"]) for r in out}


# ------------------------------------------------------------------ landmark labels
def test_no_onset_censored_is_not_negative():
    r = rows([0, 1, 2, 3, 4], [0, 0, 0, 0, 0])
    assert r[0] == (0, 1, 0, 1)
    assert r[2] == (0, 1, 0, 0)  # 3-yr target 5 is beyond follow-up: unknown, not negative
    assert 3 not in r and 4 not in r  # no horizon is observable


def test_converter_with_gap_is_interval_censored():
    # last onset-free test at t=2, onset at t=5
    r = rows([0, 1, 2, 5, 6], [0, 0, 0, 1, 1])
    assert r[0] == (0, 1, 0, 0)  # clean at 2 is known; at 3 it is unknown (legacy said 0)
    assert 1 not in r  # targets 3 and 4 both fall inside the gap
    assert r[2] == (0, 0, 1, 1)  # onset at 5 <= 2 + 3
    assert set(r) == {0, 2}  # no anchors at or after onset


def test_flagged_anchor_is_skipped_and_context_enforced():
    assert 1 not in rows([0, 1, 2, 3, 4], [0, 1, 0, 0, 0])
    r = rows([0, 1, 2, 3, 4, 5], [0] * 6, CohortConfig())  # min_context 3
    assert min(r) == 2


def test_unconfirmed_last_test_is_not_onset_free():
    r = rows([0, 1, 2, 3, 4], [0, 0, 0, 0, 1])
    assert r[0] == (0, 1, 0, 1)
    assert r[1] == (0, 1, 0, 0)  # known onset-free only through t=3


def test_stage_cutoffs():
    assert stage([0, -6, -6.1, -12, -20]).tolist() == [
        "early",
        "moderate",
        "moderate",
        "advanced",
        "advanced",
    ]


# ------------------------------------------------------------------ exclusions
def test_implausible_tests_dropped_and_eye_renumbered():
    v = visits({"1:R": [(0, 12.0), (1, False), (2, 12.0), (3, False)], "2:L": [(0, False)]})
    kept, rep = exclude_tests(v)
    eye = kept[kept["eye_id"] == "toy:1:R"]
    assert eye["visit"].tolist() == [0, 1]
    assert eye["time_years"].tolist() == [0.0, 2.0]  # rebased to the first kept test
    assert rep == {"toy": {"implausible_mtd_tests": 2, "eyes_lost": 0}}


def test_eye_with_only_implausible_tests_is_counted_as_lost():
    _, rep = exclude_tests(visits({"1:R": [(0, 12.0)], "2:R": [(0, False)]}))
    assert rep["toy"]["eyes_lost"] == 1


# ------------------------------------------------------------------ eye table and cohorts
@pytest.fixture
def labelled():
    v = visits(
        {
            "1:R": [(t, False) for t in range(6)],  # at-risk, never converts
            "1:L": [
                (0, False),
                (1, False),
                (2, False),
                (3, True),
                (4, True),
                (5, True),
                (6, False),
            ],
            "2:R": [(0, True), (1, True), (2, True)],  # glaucoma from the start
            "3:R": [*[(t, False) for t in range(6)], (6, True)],  # awaiting confirmation
        }
    )
    return label(v, CohortConfig())


def test_eye_table(labelled):
    vl, eyes, _ = labelled
    e = eyes.set_index("eye_id")
    assert e.loc["toy:1:R", "pathway_at_last"] == "at_risk"
    assert e.loc["toy:1:L", ["onset_visit", "entry_visit", "pathway_at_last"]].tolist() == [
        3,
        4,
        "glaucoma",
    ]
    assert bool(e.loc["toy:1:L", "in_progression_cohort"])  # tests 4, 5, 6 after entry
    assert bool(e.loc["toy:1:L", "onset_converter"])
    assert e.loc["toy:2:R", "onset_visit"] == 0
    assert not e.loc["toy:2:R", "in_onset_cohort"]  # no clean anchor
    assert not e.loc["toy:2:R", "in_progression_cohort"]  # entry 1, only 2 tests from there
    assert bool(e.loc["toy:3:R", "needs_confirmation"])
    assert vl["field_loss"].sum() == 3 + 3 + 1


def test_landmarks_carry_patient_and_dataset(labelled):
    _, _, lm = labelled
    assert set(lm["eye_id"]) == {"toy:1:R", "toy:1:L", "toy:3:R"}
    assert (lm["patient_id"] == lm["eye_id"].str.rsplit(":", n=1).str[0]).all()
    assert (lm["dataset"] == "toy").all()
    # 1:L: anchor 2 only (min_context 3, onset at 3); converts at 3 <= 2 + 2
    one_l = lm[lm["eye_id"] == "toy:1:L"]
    assert one_l[["anchor_visit", "y_2y", "m_2y", "y_3y", "m_3y"]].values.tolist() == [
        [2, 1, 1, 1, 1]
    ]


def test_build_writes_outputs(tmp_path):
    v = visits({"1:R": [(t, t >= 3) for t in range(6)], "2:R": [(t, False) for t in range(5)]})
    report = build(v, tmp_path)
    out = tmp_path / "processed"
    for f in ("visits", "visit_labels", "eyes", "onset_landmarks"):
        assert len(pd.read_parquet(out / f"{f}.parquet")) > 0
    saved = json.loads((out / "cohort_report.json").read_text())
    assert saved == json.loads(json.dumps(report))
    c = report["cohorts"]["toy"]
    assert c["eyes_confirmed_onset"] == 1 and c["onset_cohort"]["converters"] == 1
    s = report["criterion_sensitivity"]["toy"]
    assert s["lenient"] >= s["moderate"] >= s["strict"]
