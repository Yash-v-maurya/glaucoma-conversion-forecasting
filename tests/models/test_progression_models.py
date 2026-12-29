import numpy as np
import pandas as pd
import pytest

from glaucoma_outlook.baselines import progression as BP
from glaucoma_outlook.models import progression_models as PM
from glaucoma_outlook.models.nets import TrainConfig
from glaucoma_outlook.models.sequences import EyeSeries, eye_series
from tests.cohort.helpers import visits as make_visits


def toy(n_eyes: int = 12, seed: int = 0):
    """Eyes falling at 0 or -1.5 dB/yr; the context reveals which, so a model can learn it."""
    spec = {f"{i}:R": [(t, (-1.5 if i % 2 else 0.0) * t) for t in range(8)] for i in range(n_eyes)}
    v = make_visits(spec)
    e = v.groupby("eye_id", as_index=False).first()[["dataset", "patient_id", "eye_id", "eye",
                                                    "sex"]]  # fmt: skip
    e["entry_visit"], e["in_progression_cohort"] = 1, True
    rows = BP.forecast_rows(v, e, BP.ProgressionConfig())
    series = eye_series(v)
    return rows, PM.static_features(rows, series, e), series


def test_static_features_use_the_context_only():
    rows, static, _ = toy(2)
    r = static[(static["eye_id"] == "toy:1:R") & (static["anchor_visit"] == 3)].iloc[0]
    assert (r["n_tests"], r["years_followed"], r["mtd"]) == (4, 3, -4.5)
    assert r["mtd_slope"] == pytest.approx(-1.5) and r["mtd_mean3"] == pytest.approx(-3.0)
    assert len(static) == len(rows)


def test_rate_gru_overfits_a_tiny_set():
    rows, static, series = toy(6)
    cfg = PM.RateGRUConfig(train=TrainConfig(dropout=0.0, max_epochs=400, lr=5e-3))
    model, std, _ = PM.fit_rate_gru(rows, static, series, cfg, early_stop=False)
    pred, scale = PM.predict_rate_gru(model, std, rows, static, series, cfg)
    assert np.abs(pred - rows["truth"]).mean() < 0.3  # last value alone is off by ~3 dB
    assert (scale > 0).all()


def test_rate_gru_starts_from_the_last_value_and_is_reproducible():
    rows, static, series = toy(12)
    cfg = PM.RateGRUConfig(train=TrainConfig(max_epochs=3, val_frac=0.25))
    a = PM.predict_rate_gru(*PM.fit_rate_gru(rows, static, series, cfg)[:2], rows, static,
                            series, cfg)[0]  # fmt: skip
    b = PM.predict_rate_gru(*PM.fit_rate_gru(rows, static, series, cfg)[:2], rows, static,
                            series, cfg)[0]  # fmt: skip
    assert np.array_equal(a, b)


def simulated_eyes(n: int = 300, seed: int = 0) -> dict[str, EyeSeries]:
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        t = np.cumsum(rng.uniform(0.4, 1.2, 8)) - 0.4
        t -= t[0]
        b0, b1 = -5 + rng.normal(0, 3), -0.5 + rng.normal(0, 0.4)
        y = b0 + b1 * t + rng.normal(0, 1.0, len(t))
        out[f"e{i}"] = EyeSeries(t, y, np.zeros((len(t), 52)), np.full(len(t), 60.0))
    return out


def test_lmm_recovers_the_population_and_shrinks_short_histories():
    s = simulated_eyes()
    lmm = PM.LinearMixedModel().fit(s, list(s))
    assert lmm.beta == pytest.approx([-5, -0.5], abs=0.4)
    assert np.sqrt(np.diag(lmm.G)) == pytest.approx([3, 0.4], rel=0.3)
    assert lmm.s2 == pytest.approx(1.0, rel=0.2)
    # two noisy points falling 5 dB/yr: OLS believes it, the LMM pulls the slope back
    t, y = np.array([0.0, 0.4]), np.array([-5.0, -7.0])
    slope = lmm.eye_line(t, y)[1]
    assert -5.0 < slope < -0.5
    # a long history wins over the prior
    t = np.linspace(0, 10, 40)
    assert lmm.eye_line(t, -2 - 1.0 * t)[1] == pytest.approx(-1.0, abs=0.1)


def test_lmm_predict_aligns_rows():
    s = simulated_eyes(60)
    lmm = PM.LinearMixedModel().fit(s, list(s))
    rows = pd.DataFrame({"eye_id": ["e1", "e0", "e1"], "anchor_visit": [3, 3, 4],
                         "target_visit": [5, 6, 7]})  # fmt: skip
    pred = lmm.predict(rows, s)
    b0, b1 = lmm.eye_line(s["e0"].t[:4], s["e0"].mtd[:4])
    assert pred[1] == pytest.approx(b0 + b1 * s["e0"].t[6])
    b0, b1 = lmm.eye_line(s["e1"].t[:5], s["e1"].mtd[:5])
    assert pred[2] == pytest.approx(b0 + b1 * s["e1"].t[7])


def test_lmm_predictive_sd_grows_with_horizon_and_shrinks_with_history():
    s = simulated_eyes(200)
    lmm = PM.LinearMixedModel().fit(s, list(s))
    rows = pd.DataFrame({"eye_id": ["e0"] * 3 + ["e0"], "anchor_visit": [2, 2, 2, 5],
                         "target_visit": [3, 5, 7, 7]})  # fmt: skip
    full = lmm.predict_full(rows, s)
    assert (full["sd"] > np.sqrt(lmm.s2)).all()
    assert full["sd"].iloc[0] < full["sd"].iloc[1] < full["sd"].iloc[2]
    assert full["sd"].iloc[3] < full["sd"].iloc[2]  # same target, longer history
    assert full["pred"].to_numpy() == pytest.approx(lmm.predict(rows, s))
    assert full["slope"].iloc[0] == pytest.approx(lmm.eye_line(s["e0"].t[:3], s["e0"].mtd[:3])[1])
