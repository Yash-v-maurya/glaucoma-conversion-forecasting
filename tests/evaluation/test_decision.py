"""Decision curve analysis: known answers."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from glaucoma_outlook.evaluation import decision as DC

Y = np.array([1, 1, 0, 0])
P = np.array([0.9, 0.4, 0.3, 0.1])


def test_net_benefit_known_answers():
    assert DC.net_benefit(Y, P >= 0.35, 0.35) == pytest.approx(0.5)
    assert DC.net_benefit(Y, P >= 0.2, 0.2) == pytest.approx(0.5 - 0.25 * 0.25)
    assert DC.treat_all(Y, 0.2) == pytest.approx(0.5 - 0.5 * 0.25)
    assert DC.net_benefit(Y, np.zeros(4, bool), 0.3) == 0.0
    assert np.isnan(DC.net_benefit([], [], 0.1))


def test_perfect_and_constant_predictors():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.15
    perfect = DC.curve(y, y.astype(float))
    assert perfect == pytest.approx([y.mean()] * len(DC.THRESHOLDS))
    const = DC.curve(y, np.full(500, 0.1))
    for t, v in zip(DC.THRESHOLDS, const, strict=True):
        assert v == pytest.approx(DC.treat_all(y, t) if t <= 0.1 else 0.0)
    assert DC.useful_ranges(const, [DC.treat_all(y, t) for t in DC.THRESHOLDS]) == []


def test_useful_ranges_segments():
    th = (0.1, 0.2, 0.3, 0.4, 0.5)
    nb = [0.10, 0.05, 0.02, 0.03, -0.01]
    ref = [0.12, 0.01, -0.1, -0.2, -0.3]
    assert DC.useful_ranges(nb, ref, th) == [[0.2, 0.4]]
    assert DC.useful_ranges([0.2, 0.0, 0.1], [0.0, 0.0, 0.0], (0.1, 0.2, 0.3)) == [
        [0.1, 0.1], [0.3, 0.3]
    ]  # fmt: skip


@given(st.lists(st.booleans(), min_size=5, max_size=60), st.floats(0.01, 0.6))
def test_nb_never_exceeds_prevalence(ys, pt):
    y = np.array(ys)
    rng = np.random.default_rng(len(ys))
    p = rng.random(len(y))
    assert DC.net_benefit(y, p >= pt, pt) <= y.mean() + 1e-12


def test_decision_curves_report():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.random(n) < 0.2
    good = np.clip(0.2 + 0.5 * (y - 0.2) + rng.normal(0, 0.1, n), 0, 1)
    rep = DC.decision_curves(y, {"good": good}, np.arange(n) // 2, {"flag": good >= 0.15},
                             n_boot=50)  # fmt: skip
    assert set(rep["net_benefit"]) == {"treat_all", "good", "flag"}
    assert len(rep["net_benefit"]["good"]) == len(DC.THRESHOLDS)
    assert set(rep["at"]) == {"0.05", "0.1", "0.2"}
    g = rep["at"]["0.2"]["good"]
    assert (
        g["net_benefit"]["ci95"][0] <= g["net_benefit"]["estimate"] <= g["net_benefit"]["ci95"][1]
    )
    assert g["vs_best_default"]["estimate"] > 0
    assert rep["useful_ranges"]["good"]
