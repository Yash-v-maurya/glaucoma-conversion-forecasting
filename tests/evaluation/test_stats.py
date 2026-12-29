import numpy as np
import pytest
from scipy import stats

from glaucoma_outlook.evaluation.stats import holm, nadeau_bengio


def test_nadeau_bengio_known_answer():
    d = np.array([0.02, 0.03, 0.01, 0.04, 0.0])
    r = nadeau_bengio(d, n_train=800, n_test=200)
    se = np.sqrt((1 / 5 + 200 / 800) * d.var(ddof=1))
    assert r["t"] == pytest.approx(d.mean() / se, abs=1e-3)
    assert r["p"] == pytest.approx(2 * stats.t.sf(d.mean() / se, 4))
    assert r["df"] == 4


def test_correction_is_more_conservative_than_a_plain_t_test():
    d = np.array([0.02, 0.03, 0.01, 0.04, 0.015])
    plain = stats.ttest_1samp(d, 0).pvalue
    assert nadeau_bengio(d, 800, 200)["p"] > plain


def test_constant_differences():
    assert nadeau_bengio(np.zeros(5), 4, 1)["p"] == 1.0
    assert nadeau_bengio(np.full(5, 0.1), 4, 1)["p"] == 0.0
    with pytest.raises(ValueError):
        nadeau_bengio(np.array([0.1]), 4, 1)


def test_holm_known_answer():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    # sorted: a .01*4=.04, c .03*3=.09, b .04*2=.08 -> monotone .09, d .5*1 -> .5
    assert adj == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})
    assert holm({"x": 0.6, "y": 0.7}) == {"x": 1.0, "y": 1.0}
