import numpy as np
import pytest

from glaucoma_outlook.models.sequences import N_STEP, EyeSeries, Standardiser, encode, eye_series
from tests.cohort.helpers import visits as make_visits


@pytest.fixture
def series():
    return eye_series(make_visits({"1:R": [(0, 0.0), (0.5, -1.0), (2, -2.0), (3, -3.0)]}))


def test_encode_known_answer(series):
    x, lengths = encode(series, np.array(["toy:1:R"]), np.array([2]), max_len=5)
    assert x.shape == (1, 5, N_STEP) and lengths.tolist() == [3]
    assert x[0, :3, -3].tolist() == pytest.approx([0.0, -0.1, -0.2])  # mtd / 10
    assert x[0, :3, -2].tolist() == pytest.approx([0.0, 0.5, 1.5])  # years since previous
    assert x[0, :3, -1].tolist() == pytest.approx([-2.0, -1.5, 0.0])  # years before anchor
    assert x[0, 1, 0] == pytest.approx(-0.1)  # td / 10
    assert not x[0, 3:].any()  # right padding


def test_encode_truncates_to_the_latest_tests(series):
    x, lengths = encode(series, np.array(["toy:1:R"]), np.array([3]), max_len=2)
    assert lengths.tolist() == [2]
    assert x[0, :, -3].tolist() == pytest.approx([-0.2, -0.3])
    assert x[0, 0, -2] == 0  # the first kept test has no previous test inside the window


def test_encode_never_sees_tests_after_the_anchor(series):
    before, _ = encode(series, np.array(["toy:1:R"]), np.array([1]))
    s = series["toy:1:R"]
    td, mtd = s.td.copy(), s.mtd.copy()
    td[2:], mtd[2:] = -30, -30
    series["toy:1:R"] = EyeSeries(s.t, mtd, td, s.age)
    after, _ = encode(series, np.array(["toy:1:R"]), np.array([1]))
    assert np.array_equal(before, after)


def test_standardiser_fills_missing_with_the_mean():
    s = Standardiser().fit(np.array([[1.0, 5.0], [3.0, 5.0], [np.nan, 5.0]]))
    z = s(np.array([[2.0, 5.0], [np.nan, 7.0]]))
    assert z.tolist() == [[0.0, 0.0], [0.0, 2.0]]  # constant column keeps SD 1
