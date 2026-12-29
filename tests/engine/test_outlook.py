"""M8 engine: typed output, refusals, layout, rules and the "more loss -> never better" property."""

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from glaucoma_outlook.data.grid import BLIND_IDX, COORDS, TESTED_IDX
from glaucoma_outlook.engine import EyeHistory, OutlookResult
from glaucoma_outlook.engine import outlook as O
from glaucoma_outlook.engine.schema import PATHWAY_ORDER, TIER_ORDER
from glaucoma_outlook.models.progression_models import LinearMixedModel
from tests.engine.helpers import ARC, field_series, history, toy_engine

STAGE_ORDER = {"early": 0, "moderate": 1, "advanced": 2}
SPEED_ORDER = {"slow": 0, "moderate": 1, "fast": 2}


@pytest.fixture(scope="module")
def engine():
    return toy_engine()


def flat(n=4, base=0.0, step=1.0):
    years = np.arange(n) * step
    td = np.full((n, 54), base)
    td[:, list(BLIND_IDX)] = np.nan
    return years, td


def with_loss(n=6, depth=12.0):
    """Confirmed loss from the first test: a deep superior arc."""
    years, td = flat(n, -1.0)
    td[:, ARC] = -depth
    return years, td


# ------------------------------------------------------------------------------ input
def test_malformed_input_raises():
    y, td = flat()
    h = history(y, td)
    with pytest.raises(ValidationError):
        EyeHistory.model_validate(h | {"name": "Jane Doe"})  # identifiers are not accepted
    h["visits"][0]["td"] = h["visits"][0]["td"][:52]
    with pytest.raises(ValidationError):
        EyeHistory.model_validate(h)
    with pytest.raises(ValidationError):
        EyeHistory.model_validate({"eye": "X", "visits": []})


def refused(engine, h) -> list[str]:
    r = engine.predict(h)
    assert r.status == "refused" and r.pathway is None and r.follow_up is None
    return r.reasons


def test_each_refusal(engine):
    y, td = flat()
    assert "24-2" in refused(engine, history(y, td) | {"pattern": "30-2"})[0]
    assert "At least 3" in refused(engine, history(y[:2], td[:2]))[0]
    assert "increase" in refused(engine, history(y[::-1], td))[0]
    bad = td.copy()
    bad[1, TESTED_IDX[0]] = np.nan
    assert "missing in test(s) [2]" in refused(engine, history(y, bad))[0]
    bad = td.copy()
    bad[:, BLIND_IDX[0]] = 0.0
    assert "blind-spot" in refused(engine, history(y, bad))[0]
    assert "between" in refused(engine, history(y, td - 45))[0]
    assert "implausible" in refused(engine, history(y, td + 12))[0]
    assert "18-90" in refused(engine, history(y, td, age=12.0))[0]
    assert "18-90" in refused(engine, history(y, td, age=95.0))[0]
    two = refused(engine, history(y[:2], td[:2]) | {"pattern": "10-2"})
    assert len(two) == 2  # every reason is listed, not just the first


def test_left_eyes_are_mirrored():
    order = O.native_order("L")
    assert sorted(order) == list(range(54))
    blind_printed = [k for k, i in enumerate(order) if i in BLIND_IDX]
    # a left-eye printout has its blind spot left of fixation, at x = -15 as printed
    assert [(-COORDS[order[k]][0], COORDS[order[k]][1]) for k in blind_printed] == [
        (-15, 3), (-15, -3)
    ]  # fmt: skip
    y, td = with_loss()
    pr, _ = O.prepare(EyeHistory.model_validate(history(y, td, eye="R")))
    pl, _ = O.prepare(EyeHistory.model_validate(history(y, td, eye="L")))
    np.testing.assert_array_equal(pr.full, pl.full)


def test_ages_follow_the_test_times():
    y, td = flat(4)
    h = history(y, td, age=None)
    h["visits"][1]["age"] = 61.0
    p, _ = O.prepare(EyeHistory.model_validate(h))
    np.testing.assert_allclose(p.ages, [60, 61, 62, 63])
    p, _ = O.prepare(EyeHistory.model_validate(history(y, td, age=None)))
    assert not p.age_given and np.isnan(p.ages).all()


# ------------------------------------------------------------------------------ pathways
def test_at_risk_output(engine):
    y, td = flat(5, -1.0)
    r = engine.predict(history(y, td, age=None))
    assert isinstance(r, OutlookResult) and r.status == "ok" and r.pathway == "at_risk"
    assert [t.horizon_years for t in r.at_risk.tiers] == [2.0, 3.0]
    assert all(t.flag == (t.tier != "low") for t in r.at_risk.tiers)
    assert r.progression is None and "not chances" in r.at_risk.note
    assert O.W_AGE in r.warnings
    assert r.follow_up.months == O.AT_RISK_FOLLOW_UP[max(
        (t.tier for t in r.at_risk.tiers), key=TIER_ORDER.__getitem__)]  # fmt: skip
    young = engine.predict(history(y, td, age=30.0))
    assert O.W_YOUNG_ONSET in young.warnings


def test_needs_confirmation(engine):
    y, td = flat(5, -1.0)
    td[-1, ARC] = -12.0  # new loss in the latest test only
    r = engine.predict(history(y, td))
    assert r.pathway == "needs_confirmation" and r.at_risk is None and r.progression is None
    assert r.follow_up.months == O.CONFIRM_MONTHS and "confirm" in r.follow_up.reason


def test_progression_output(engine):
    y, td = with_loss(6)
    td -= np.linspace(0, 3, 6)[:, None]  # worsening ~0.6 dB/yr
    r = engine.predict(history(y, td))
    p = r.progression
    assert r.pathway == "field_loss" and r.at_risk is None
    assert [pt.years_ahead for pt in p.trajectory] == list(O.HORIZONS)
    for pt in p.trajectory:
        lows = [b.low for b in pt.bands]
        assert lows == sorted(lows, reverse=True) and all(b.low < pt.mtd < b.high for b in pt.bands)
    mtd = [pt.mtd for pt in p.trajectory]
    assert mtd == sorted(mtd, reverse=True)  # the line falls
    assert p.measured_rate == pytest.approx(-0.6)
    assert p.speed == "moderate" and r.follow_up.months == O.FOLLOW_UP[p.stage]["moderate"]
    assert [s.threshold_db for s in p.years_to_stage] == [-6.0, -12.0]
    assert O.W_SCHEDULE not in r.warnings


def test_few_tests_and_fast_warnings(engine):
    y, td = with_loss(4)
    r = engine.predict(history(y, td))
    assert r.progression.speed == "not yet measurable" and O.W_FEW in r.warnings
    y, td = with_loss(6)
    td -= np.linspace(0, 10, 6)[:, None]  # 2 dB/yr
    r = engine.predict(history(y, td, age=40.0))
    assert r.progression.speed == "fast" and O.W_FAST in r.warnings and O.W_YOUNG_BAND in r.warnings
    assert r.follow_up.months == O.FOLLOW_UP[r.progression.stage]["fast"]


def test_schedule_warning_fires_for_a_pathological_mixed_model(engine):
    odd = O.Engine(engine.rsf, engine.median, engine.onset,
                   LinearMixedModel.from_dict({"beta": [0, 0], "G": [[100, -9.9], [-9.9, 1]],
                                               "s2": 1.0}),
                   engine.bands, engine.guard_max, "odd")  # fmt: skip
    y, td = with_loss(3)
    assert O.W_SCHEDULE in odd.predict(history(y * 0.1, td)).warnings


# ------------------------------------------------------------------------------ pieces
def test_tier_speed_and_stage_time_rules():
    assert [O.tier_of(s, 0.1, 0.3) for s in (0.05, 0.1, 0.29, 0.3)] == [
        "low", "raised", "raised", "high"
    ]  # fmt: skip
    assert [O.speed_of(r) for r in (None, -1.0, -0.5, -0.49)] == [
        "not yet measurable", "fast", "moderate", "slow"
    ]  # fmt: skip
    assert O.years_to(-4.0, -1.0, -6.0).years == 2.0
    assert O.years_to(-7.0, -1.0, -6.0).reached
    assert O.years_to(-4.0, 0.1, -6.0).years is None
    assert O.years_to(-4.0, -0.1, -6.0).years is None  # 20 yr: beyond MAX_YEARS
    assert O.measured_rate(np.arange(4.0), np.zeros(4)) is None
    assert O.measured_rate(np.arange(5) * 0.4, np.zeros(5)) is None  # 1.6 yr
    assert O.measured_rate(np.arange(5.0), -np.arange(5.0)) == pytest.approx(-1)


def test_follow_up_table_is_monotone():
    stages, speeds = ["early", "moderate", "advanced"], ["slow", "moderate", "fast"]
    for s1, s2 in itertools.pairwise(stages):
        for sp in [*speeds, "not yet measurable"]:
            assert O.FOLLOW_UP[s2][sp] <= O.FOLLOW_UP[s1][sp]
    for st_ in stages:
        row = [O.FOLLOW_UP[st_][sp] for sp in speeds]
        assert row == sorted(row, reverse=True)
    ar = O.AT_RISK_FOLLOW_UP
    assert ar["high"] <= ar["raised"] <= ar["low"]


def test_regions_known_answer():
    y, td = flat(6, 0.0)
    td[:, O.REGIONS["central 10 degrees"]] -= np.arange(6)[:, None] * 1.0  # -1 dB/yr centrally
    p, _ = O.prepare(EyeHistory.model_validate(history(y, td)))
    reg = {r.name: r for r in O.regions(p)}
    assert len(O.REGIONS["central 10 degrees"]) == 12
    assert reg["central 10 degrees"].status == "worsening"
    assert reg["central 10 degrees"].rate == pytest.approx(-1.0)
    assert reg["central 10 degrees"].mean_td == -5.0
    assert reg["superior hemifield"].rate == pytest.approx(-6 / 26, abs=1e-3)  # 6 of its 26 points
    p, _ = O.prepare(EyeHistory.model_validate(history(y[:4], td[:4])))
    assert {r.status for r in O.regions(p)} == {"too few tests"}


def test_guard_never_lowers_the_score(engine):
    raised = 0
    for s in range(60):
        y, td = field_series(s, cluster=False)
        p, _ = O.prepare(EyeHistory.model_validate(history(y, td)))
        raw, guarded = engine.onset_scores(p, O.field_loss(p.full), "unknown", "R")
        assert all(guarded[k] >= raw[k] for k in raw)
        raised += any(guarded[k] > raw[k] for k in raw)
    assert raised > 0  # the toy forest is not monotone, so the guard has work to do


# ------------------------------------------------------------------------------ monotonicity
def _inf(x):
    return np.inf if x is None else x


def assert_not_better(a: OutlookResult, b: OutlookResult, *, uniform: bool) -> None:
    """`b` has more loss than `a`: its outlook must not be better."""
    assert a.status == b.status == "ok"
    assert PATHWAY_ORDER[b.pathway] >= PATHWAY_ORDER[a.pathway]
    if a.pathway != b.pathway:
        return
    if a.pathway == "at_risk":
        for x, y in zip(a.at_risk.tiers, b.at_risk.tiers, strict=True):
            assert TIER_ORDER[y.tier] >= TIER_ORDER[x.tier] and y.flag >= x.flag
    if a.pathway == "field_loss":
        pa, pb = a.progression, b.progression
        assert STAGE_ORDER[pb.stage] >= STAGE_ORDER[pa.stage]
        if uniform:
            assert pb.speed == pa.speed  # a uniform shift leaves the measured rate unchanged
        elif pa.speed in SPEED_ORDER:
            assert SPEED_ORDER[pb.speed] >= SPEED_ORDER[pa.speed]
        if O.W_SCHEDULE not in a.warnings + b.warnings:
            for x, y in zip(pa.trajectory, pb.trajectory, strict=True):
                assert y.mtd <= x.mtd
            for x, y in zip(pa.years_to_stage, pb.years_to_stage, strict=True):
                assert _inf(y.years) <= _inf(x.years) and y.reached >= x.reached
    assert b.follow_up.months <= a.follow_up.months


@settings(max_examples=80, deadline=None)
@given(seed=st.integers(0, 100_000), steps=st.integers(1, 8), eye=st.sampled_from("RL"))
def test_uniform_worsening_never_gives_a_better_outlook(engine, seed, steps, eye):
    y, td = field_series(seed)
    a = engine.predict(history(y, td, eye=eye))
    b = engine.predict(history(y, td - O.STEP * steps, eye=eye))
    assert_not_better(a, b, uniform=True)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 100_000), drop=st.floats(0.1, 6.0), frac=st.floats(0.05, 1.0))
def test_worse_latest_test_never_gives_a_better_progression_outlook(engine, seed, drop, frac):
    y, td = field_series(seed, cluster=True)
    a = engine.predict(history(y, td))
    rng = np.random.default_rng(seed)
    pts = [i for i in TESTED_IDX if rng.random() < frac] or [TESTED_IDX[0]]
    worse = td.copy()
    worse[-1, pts] -= drop
    b = engine.predict(history(y, worse))
    if a.pathway == "field_loss":  # the forest is not guaranteed for this kind of change
        assert_not_better(a, b, uniform=False)
    else:
        assert PATHWAY_ORDER[b.pathway] >= PATHWAY_ORDER[a.pathway]


def test_the_property_tests_reach_every_pathway(engine):
    seen = {engine.predict(history(*field_series(s))).pathway for s in range(60)}
    assert seen == set(PATHWAY_ORDER)


@pytest.mark.parametrize(("seed", "steps"), [(109, 1), (239, 2), (299, 1)])
def test_guard_fixes_known_forest_reversals(engine, seed, steps, monkeypatch):
    """Eyes where the bare toy forest gives a better tier to a worse field (found by search)."""
    y, td = field_series(seed)
    better, worse = history(y, td), history(y, td - O.STEP * steps)
    assert_not_better(engine.predict(better), engine.predict(worse), uniform=True)
    bare = O.Engine.onset_scores
    monkeypatch.setattr(O.Engine, "onset_scores", lambda s, *a: (bare(s, *a)[0],) * 2)
    with pytest.raises(AssertionError):
        assert_not_better(engine.predict(better), engine.predict(worse), uniform=True)
