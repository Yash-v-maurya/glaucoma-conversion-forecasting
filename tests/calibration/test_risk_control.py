import numpy as np
import pytest

from glaucoma_outlook.calibration import risk_control as RC


def test_threshold_known_answers():
    pos = np.linspace(0.1, 1.0, 10)
    # n = 10, alpha 0.1: budget (11 * 0.1 - 1) / 10 = 0.01 -> no miss allowed
    r = RC.crc_threshold(np.r_[pos, [0.05, 0.02]], np.r_[np.ones(10), [0, 0]], 0.10)
    assert r["tau"] == pytest.approx(0.1) and r["n_pos_cal"] == 10
    # n = 29: budget (3 - 1) / 29 -> two misses allowed -> tau = 3rd smallest positive score
    pos = np.arange(1, 30) / 30
    assert RC.crc_threshold(pos, np.ones(29), 0.10)["tau"] == pytest.approx(3 / 30)


def test_too_few_converters_means_flag_everyone():
    r = RC.crc_threshold(np.array([0.9, 0.8, 0.1]), np.array([1, 1, 0]), 0.10)
    assert r["tau"] == 0.0 and r["flag_all"]
    assert RC.crc_threshold(np.array([0.2]), np.array([0]), 0.1)["flag_all"]


def test_expected_fnr_is_controlled():
    rng = np.random.default_rng(0)
    fnrs = []
    for _ in range(300):
        n = 400
        y = rng.random(2 * n) < 0.15
        s = rng.normal(np.where(y, 1.0, 0.0), 1.0)
        tau = RC.crc_threshold(s[:n], y[:n], 0.10)["tau"]
        fnrs.append(RC.evaluate(s[n:], y[n:], tau)["fnr"])
    assert np.mean(fnrs) <= 0.10 + 0.01
    assert np.mean(fnrs) > 0.06  # and not wildly conservative


def test_evaluate_counts():
    r = RC.evaluate(np.array([0.9, 0.2, 0.6, 0.1]), np.array([1, 1, 0, 0]), 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1)
    assert r["fnr"] == 0.5 and r["flag_rate"] == 0.5
