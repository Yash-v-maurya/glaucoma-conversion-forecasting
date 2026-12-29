import numpy as np
import pytest

from glaucoma_outlook.calibration import probability as PR


def miscalibrated(n: int = 20_000, seed: int = 0):
    """Raw scores whose true risk is sigmoid(2 * logit(raw)): under-confident, slope 2."""
    rng = np.random.default_rng(seed)
    raw = 1 / (1 + np.exp(-rng.normal(-1.5, 0.8, n)))
    y = rng.random(n) < 1 / (1 + np.exp(-2 * PR.logit(raw)))
    return raw, y.astype(int)


def test_platt_recovers_a_known_miscalibration():
    raw, y = miscalibrated()
    _, slope_raw = PR.intercept_slope(raw, y)
    assert slope_raw == pytest.approx(2.0, abs=0.15)
    cal = PR.Calibrator("platt").fit(raw, y)
    assert cal.a == pytest.approx(2.0, abs=0.15)
    raw2, y2 = miscalibrated(seed=1)
    s = PR.summary(cal(raw2), y2)
    assert s["cal_slope"] == pytest.approx(1.0, abs=0.1) and s["ece"] < 0.01
    assert s["calibration_ok"]
    assert not PR.summary(raw2, y2)["calibration_ok"]


def test_isotonic_is_monotone_and_bounded():
    raw, y = miscalibrated(2000)
    cal = PR.Calibrator("isotonic").fit(raw, y)
    grid = np.linspace(-0.5, 1.5, 200)  # beyond the training range: clipped
    out = cal(grid)
    assert (np.diff(out) >= 0).all() and out.min() >= 0 and out.max() <= 1


@pytest.mark.parametrize("method", PR.METHODS)
def test_round_trip_through_json(method):
    raw, y = miscalibrated(2000)
    cal = PR.Calibrator(method).fit(raw, y)
    again = PR.Calibrator.from_dict(cal.to_dict())
    assert np.allclose(cal(raw), again(raw))


def test_none_is_identity_and_unknown_is_refused():
    p = np.array([0.1, 0.7])
    assert PR.Calibrator("none").fit(p, [0, 1])(p).tolist() == p.tolist()
    with pytest.raises(ValueError):
        PR.Calibrator("magic")


def test_ece_known_answer():
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0, 0, 1, 0])
    # two bins: |0.1 - 0| and |0.9 - 0.5|, each holding half the rows
    assert PR.ece(p, y, n_bins=2) == pytest.approx(0.5 * 0.1 + 0.5 * 0.4)
    rel = PR.reliability(p, y, n_bins=2)
    assert [r["n"] for r in rel] == [2, 2] and rel[1]["observed"] == 0.5


def test_summary_with_one_class_does_not_crash():
    s = PR.summary(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0]))
    assert s["cal_slope"] is None and not s["calibration_ok"] and s["prevalence"] == 0
