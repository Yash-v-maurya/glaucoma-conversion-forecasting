import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from glaucoma_outlook.baselines.trend import ols, pointwise_pvalues, poplr

T5 = np.arange(5.0)


def field_series(slope_db_yr: float, t: np.ndarray = T5, k: int = 52) -> np.ndarray:
    return 30.0 + slope_db_yr * t[:, None] + np.zeros((1, k))


def test_ols_known_answer():
    slope, icpt = ols(np.array([0.0, 1, 2, 3]), np.array([1.0, 3, 5, 7]))
    assert slope == pytest.approx(2.0) and icpt == pytest.approx(1.0)
    s2, _ = ols(T5, np.c_[T5, -2 * T5])
    assert s2 == pytest.approx([1.0, -2.0])


def test_ols_needs_two_times():
    with pytest.raises(ValueError):
        ols(np.array([1.0]), np.array([2.0]))


def test_pointwise_matches_scipy():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 6, 7))
    y = rng.normal(28, 2, (7, 5)) - 0.8 * t[:, None]
    b, p = pointwise_pvalues(t[None, :], y)
    for j in range(5):
        r = stats.linregress(t, y[:, j])
        assert b[0, j] == pytest.approx(r.slope)
        assert p[0, j] == pytest.approx(stats.t.cdf(r.slope / r.stderr, df=5))


def test_constant_point_has_p_half():
    _, p = pointwise_pvalues(T5[None, :], np.full((5, 1), 25.0))
    assert p[0, 0] == pytest.approx(0.5)


def test_poplr_perfect_decline_is_the_most_extreme_ordering():
    r = poplr(T5, field_series(-1.0))
    assert r.exact and r.n_perm == math.factorial(5)
    assert r.p == pytest.approx(1 / 120)
    assert r.slopes == pytest.approx(np.full(52, -1.0))


@pytest.mark.parametrize("slope", [+1.0, 0.0])
def test_poplr_no_decline_gives_p_one(slope):
    assert poplr(T5, field_series(slope)).p == pytest.approx(1.0)


def test_poplr_sampling_when_too_many_orderings_is_seeded():
    t = np.arange(9.0)
    rng = np.random.default_rng(0)
    y = field_series(-0.3, t) + rng.normal(0, 1, (9, 52))
    a, b = poplr(t, y, max_perm=500, seed=3), poplr(t, y, max_perm=500, seed=3)
    assert not a.exact and a.n_perm == 500 and a.p == b.p
    assert a.p < 0.05  # 52 points all falling 0.3 dB/yr over 8 yr is detected


def test_poplr_rejects_bad_input():
    with pytest.raises(ValueError):
        poplr(T5[:2], field_series(-1.0)[:2])
    y = field_series(-1.0)
    y[0, 0] = np.nan
    with pytest.raises(ValueError):
        poplr(T5, y)


@settings(max_examples=25, deadline=None)
@given(st.integers(3, 6), st.integers(0, 10_000))
def test_poplr_p_is_a_valid_permutation_p_value(n, seed):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.3, 1.5, n))
    r = poplr(t, rng.normal(25, 3, (n, 52)))
    assert 1 / r.n_perm - 1e-12 <= r.p <= 1.0
