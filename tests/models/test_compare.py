import numpy as np
import pytest

from glaucoma_outlook.models import compare as C

RNG = np.random.default_rng(0)
N = 400
GROUPS = np.repeat(np.arange(N // 2), 2)
Y = RNG.integers(0, 2, N)


def test_identical_predictions_tie_exactly():
    s = RNG.random(N)
    g = C.auroc_gain(Y, s, s, GROUPS, n_boot=100)
    assert g == {"estimate": 0.0, "ci95": [0.0, 0.0]} and not C.better(g)


def test_clearly_better_model_wins():
    good = Y + RNG.normal(0, 0.5, N)
    noise = RNG.random(N)
    assert C.better(C.auroc_gain(Y, good, noise, GROUPS, n_boot=200))
    assert not C.better(C.auroc_gain(Y, noise, good, GROUPS, n_boot=200))
    p_good = np.clip(Y * 0.8 + 0.1, 0, 1)
    assert C.better(C.brier_gain(Y, p_good, np.full(N, 0.5), GROUPS, n_boot=200))


def test_mae_gain_known_estimate():
    truth = np.zeros(N)
    g = C.mae_gain(truth, np.full(N, 1.0), np.full(N, 3.0), GROUPS, n_boot=50)
    assert g["estimate"] == 2.0 and g["ci95"] == [2.0, 2.0]


def test_bootstrap_resamples_whole_groups():
    seen = []
    C.cluster_bootstrap(np.array(["a", "a", "b"]), lambda i: seen.append(sorted(i)) or 0.0,
                        n_boot=30)  # fmt: skip
    for idx in seen[:-1]:  # the last call is the full-data estimate
        counts = np.bincount(idx, minlength=3)
        assert counts[0] == counts[1]  # rows 0 and 1 (group "a") always travel together
    assert seen[-1] == [0, 1, 2]


def test_auroc_undefined_resamples_are_skipped():
    y = np.array([1, 0, 0, 0])
    g = C.auroc_gain(y, np.array([0.9, 0.1, 0.2, 0.3]), np.array([0.5, 0.6, 0.1, 0.2]),
                     np.arange(4), n_boot=200)  # fmt: skip
    assert g["estimate"] == pytest.approx(1 - 2 / 3, abs=1e-4)  # model 1.0, baseline 2/3


def test_single_class_gives_no_interval():
    g = C.auroc_gain(np.zeros(6), RNG.random(6), RNG.random(6), np.arange(6), n_boot=20)
    assert g == {"estimate": None, "ci95": None} and not C.better(g)


def test_auroc_and_mae_intervals_contain_the_estimate():
    s = Y + RNG.normal(0, 1, N)
    a = C.auroc_ci(Y, s, GROUPS, n_boot=200)
    assert a["ci95"][0] <= a["estimate"] <= a["ci95"][1]
    m = C.mae_ci(np.full(N, -2.0), GROUPS, n_boot=20)
    assert m == {"estimate": 2.0, "ci95": [2.0, 2.0]}
