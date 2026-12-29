import numpy as np
import pandas as pd
import pytest

from glaucoma_outlook.baselines import progression as P
from tests.cohort.helpers import visits as make_visits

CFG = P.ProgressionConfig()


def eyes_for(v: pd.DataFrame, entry: dict[str, int], in_cohort: bool = True) -> pd.DataFrame:
    e = v.groupby("eye_id", as_index=False).first()[["dataset", "patient_id", "eye_id"]]
    e["entry_visit"] = e["eye_id"].map(entry).astype("Int64")
    e["in_progression_cohort"] = in_cohort
    return e


def declining(times, rate=-1.0, key="1:R"):
    """Flat fields whose mean TD falls exactly `rate` dB/yr."""
    v = make_visits({key: [(t, rate * t) for t in times]})
    return v


def test_linear_decline_known_answers():
    v = declining(range(8))
    rows = P.forecast_rows(v, eyes_for(v, {"toy:1:R": 1}), CFG)
    # anchors 2..6 (>= 3 tests, on the glaucoma pathway), targets <= 5 yr ahead: 5+4+3+2+1
    assert len(rows) == 15 and rows["anchor_visit"].min() == 2
    assert (rows["target_visit"] > rows["anchor_visit"]).all()
    assert rows["linear_trend"].to_numpy() == pytest.approx(rows["truth"].to_numpy())
    assert (rows["last_value"] - rows["truth"]).to_numpy() == pytest.approx(rows["horizon"])
    # mean of the last 3 tests lags one year behind the anchor
    assert (rows["context_mean"] - rows["truth"]).to_numpy() == pytest.approx(rows["horizon"] + 1)


def test_anchors_start_at_entry_and_horizon_is_capped():
    v = declining([0, 0.5, 1, 1.5, 2, 3, 8, 9])
    rows = P.forecast_rows(v, eyes_for(v, {"toy:1:R": 4}), CFG)
    assert rows["anchor_visit"].min() == 4
    assert rows["horizon"].max() <= CFG.max_horizon
    assert not ((rows["anchor_visit"] == 4) & (rows["target_visit"] == 6)).any()  # 6 yr ahead


def test_non_cohort_eyes_are_ignored():
    v = declining(range(6))
    assert P.forecast_rows(v, eyes_for(v, {"toy:1:R": 1}, in_cohort=False), CFG).empty


def test_evaluate_forecasts_known_metrics():
    v = declining(range(8))
    rows = P.forecast_rows(v, eyes_for(v, {"toy:1:R": 1}), CFG)
    rows["fold"] = "fold0"
    res = P.evaluate_forecasts(rows, CFG)["methods"]
    assert res["linear_trend"]["mae"] == 0 and res["linear_trend"]["bias"] == 0
    lv = res["last_value"]
    assert lv["mae"] == pytest.approx(rows["horizon"].mean(), abs=1e-4)
    assert lv["by_horizon"]["0-1y"]["mae"] == pytest.approx(1.0)
    assert lv["by_horizon"]["3-5y"]["n"] == 2 + 1  # 4-yr pairs (anchors 2, 3) + 5-yr (anchor 2)
    assert lv["folds"]["mae"]["sd"] is None  # one fold only


def test_poplr_rows_use_separate_future_tests():
    fast = declining(range(10), rate=-1.5, key="1:R")
    stable = declining(range(10), rate=0.0, key="2:R")
    short = declining(range(6), rate=-1.5, key="3:R")  # too little future after 5 tests
    v = pd.concat([fast, stable, short], ignore_index=True)
    rng = np.random.default_rng(0)
    v[P.SENS_TESTED] += rng.normal(0, 0.5, (len(v), len(P.SENS_TESTED)))
    eyes = eyes_for(v, {"toy:1:R": 1, "toy:2:R": 1, "toy:3:R": 1})
    rows = P.poplr_rows(v, eyes, CFG).set_index("eye_id")
    assert list(rows.index) == ["toy:1:R", "toy:2:R"]
    assert (rows["n_context"] == 5).all() and (rows["future_tests"] == 5).all()
    assert rows.loc["toy:1:R", "fast"] and not rows.loc["toy:2:R", "fast"]
    assert rows.loc["toy:1:R", "future_slope"] == pytest.approx(-1.5)
    assert rows.loc["toy:1:R", "poplr_p"] < 0.05 < rows.loc["toy:2:R", "poplr_p"]
    res = P.evaluate_poplr(rows.reset_index(), CFG)
    assert res["eyes"] == 2 and res["scores"]["poplr"]["auroc"] == 1.0
    assert res["poplr_p_below_0.05"]["sensitivity"] == 1.0


def test_evaluate_poplr_empty():
    assert P.evaluate_poplr(pd.DataFrame(columns=P.POPLR_COLS), CFG) == {"eyes": 0}
