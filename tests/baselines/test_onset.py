import numpy as np
import pandas as pd
import pytest

from glaucoma_outlook.baselines import onset as O
from glaucoma_outlook.cohort.cohorts import CohortConfig, exclude_tests, label
from tests.cohort.helpers import visits as make_visits

C, L = False, True  # clean test, test with a clear field-loss cluster


@pytest.fixture(scope="module")
def hand_eyes():
    spec = {
        "1:R": [(0, C), (1, C), (2, C), (3, C), (4, L), (5, L)],  # converter, onset at t=4
        "2:R": [(0, C), (1, C), (2, C), (3, C), (4, C), (5, C), (6, C)],  # stays onset-free
        "3:L": [(0, C), (1, C), (2, C), (3, L), (4, C), (5, C), (6, C)],  # one unconfirmed loss
    }
    v, _ = exclude_tests(make_visits(spec))
    vl, eyes, lm = label(v, CohortConfig())
    return O.features(lm, v, vl, eyes)


def test_features_known_answers(hand_eyes):
    f = hand_eyes.set_index(["eye_id", "anchor_visit"])
    conv = f.loc[("toy:1:R", 2)]
    assert (conv["n_tests"], conv["years_followed"], conv["mtd_slope"]) == (3, 2, 0)
    assert conv["event"] and conv["time"] == 2 and conv["y_2y"] == 1
    assert f.loc[("toy:1:R", 3), "time"] == 1
    free = f.loc[("toy:2:R", 2)]
    assert not free["event"] and free["time"] == 4  # censored at the last test (t = 6)
    assert ("toy:3:L", 3) not in f.index  # anchors must be clean
    assert f.loc[("toy:3:L", 4), "n_prior_loss_tests"] == 1
    assert f.loc[("toy:3:L", 4), "eye_L"] == 1 and f.loc[("toy:1:R", 2), "eye_L"] == 0
    assert f.loc[("toy:1:R", 2), "sex_unknown"] == 1


def test_survival_target_agrees_with_labels(hand_eyes):
    for h in (2.0, 3.0):
        y, m = hand_eyes[f"y_{h:g}y"], hand_eyes[f"m_{h:g}y"]
        pos, neg = (m == 1) & (y == 1), (m == 1) & (y == 0)
        assert (hand_eyes.loc[pos, "event"] & (hand_eyes.loc[pos, "time"] <= h)).all()
        assert (hand_eyes.loc[neg, "time"] >= h).all()


def synthetic(n_patients: int = 300, seed: int = 0) -> pd.DataFrame:
    """Rows whose onset hazard rises as mtd falls; random censoring; 5 patient folds."""
    rng = np.random.default_rng(seed)
    n = 2 * n_patients
    df = pd.DataFrame(rng.normal(0, 1, (n, len(O.FEATURES))), columns=O.FEATURES)
    df["mtd"] = rng.normal(0, 2, n)
    t_event = rng.exponential(1 / (0.1 * np.exp(-0.8 * df["mtd"])))
    t_cens = rng.uniform(1, 6, n)
    df["time"], df["event"] = np.minimum(t_event, t_cens), t_event <= t_cens
    for h in (2.0, 3.0):
        y = df["event"] & (df["time"] <= h)
        df[f"y_{h:g}y"], df[f"m_{h:g}y"] = y.astype(int), (y | (df["time"] >= h)).astype(int)
    pid = np.repeat(np.arange(n_patients), 2)
    df["patient_id"] = [f"p{p}" for p in pid]
    df["eye_id"] = df["patient_id"] + ":" + np.tile(["R", "L"], n_patients)
    df["dataset"], df["anchor_visit"] = "uwhvf", 2
    df["fold"] = [f"fold{p % 5}" for p in pid]
    return df


@pytest.fixture(scope="module")
def cv():
    df = synthetic()
    res, oof = O.cross_validate(df, O.OnsetConfig(rsf_trees=60))
    return df, res, oof


def test_every_method_learns_the_signal(cv):
    _, res, _ = cv
    for m in O.METHODS:
        if m == "mtd_slope":  # pure noise in this synthetic set
            assert 0.35 < res[m]["2y"]["auroc"] < 0.65
            continue
        for h in ("2y", "3y"):
            assert res[m][h]["auroc"] > 0.75, (m, h)


def test_censored_rows_are_never_scored(cv):
    df, res, _ = cv
    for h in ("2y", "3y"):
        assert res["logistic"][h]["n"] == int(df[f"m_{h}"].sum()) < len(df)
        assert res["logistic"][h]["positives"] == int(df[f"y_{h}"].sum())


def test_probabilities_and_survival_monotone(cv):
    _, res, oof = cv
    for m in O.CLASSIFIERS + O.SURVIVAL:
        assert oof[f"{m}_2y"].min() >= 0 and oof[f"{m}_3y"].max() <= 1
        assert "brier" in res[m]["2y"] and res[m]["2y"]["folds"]["auroc"]["sd"] is not None
    for m in O.SURVIVAL:
        assert (oof[f"{m}_3y"] >= oof[f"{m}_2y"] - 1e-12).all()
    assert "brier" not in res["anchor_mtd"]["2y"]


def test_patient_overlap_between_folds_is_refused():
    df = synthetic(20)
    df.loc[0, "fold"] = "fold1"  # patient p0 now sits in fold0 and fold1
    with pytest.raises(AssertionError):
        O.cross_validate(df, O.OnsetConfig(), ("logistic",))


def test_single_class_horizon_falls_back_to_base_rate():
    df = synthetic(20)
    df["y_2y"] = 0
    pred = O.fit_predict("logistic", df.iloc[:30], df.iloc[30:], O.OnsetConfig())
    assert (pred[2.0] == 0).all()


def test_unknown_method():
    df = synthetic(10)
    with pytest.raises(ValueError):
        O.fit_predict("magic", df, df, O.OnsetConfig())


def test_surv_at_before_first_event_is_one():
    class Fn:
        x, y, a, b = np.array([1.0, 2.0]), np.array([0.9, 0.5]), 1.0, 0.0

    assert O._surv_at([Fn()], 0.5).tolist() == [1.0]
    assert O._surv_at([Fn()], 1.5).tolist() == [0.9]
    assert O._surv_at([Fn()], 9.0).tolist() == [0.5]
