import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from glaucoma_outlook.models import onset_gru as OG
from glaucoma_outlook.models.nets import TrainConfig
from tests.models.helpers import onset_rows

CFG = OG.OnsetGRUConfig()


def test_interval_targets_known_answers():
    time = np.array([0.3, 2.0, 2.0, 5.0, 1.2])
    event = np.array([True, True, False, True, False])
    surv, onset = OG.interval_targets(time, event, CFG)
    assert onset[0].tolist() == [1, 0, 0, 0, 0, 0] and not surv[0].any()
    assert onset[1].tolist() == [0, 0, 0, 1, 0, 0] and surv[1].tolist() == [1, 1, 1, 0, 0, 0]
    assert surv[2].tolist() == [1, 1, 1, 1, 0, 0] and not onset[2].any()
    assert surv[3].all() and not onset[3].any()  # onset after 3 yr = survived the window
    assert surv[4].tolist() == [1, 1, 0, 0, 0, 0]  # censored mid-interval: partial one dropped


@given(st.floats(0.01, 6.0), st.booleans(), st.sampled_from([2.0, 3.0]))
def test_targets_agree_with_landmark_labels(t, event, h):
    """y_H = 1 <=> onset inside the first H / interval intervals; a known 0 survives them all."""
    surv, onset = OG.interval_targets(np.array([t]), np.array([event]), CFG)
    k = round(h / CFG.interval)
    if event and t <= h:
        assert onset[0, :k].sum() == 1
    elif t >= h:
        assert surv[0, :k].all() and not onset[0, :k].any()


def test_risk_is_monotone_in_horizon():
    logit = torch.randn(50, CFG.n_intervals)
    r = OG.risk(logit, (1.0, 2.0, 3.0), CFG)
    assert (r[3.0] >= r[2.0]).all() and (r[2.0] >= r[1.0]).all()
    assert ((r[1.0] >= 0) & (r[3.0] <= 1)).all()


def test_overfits_a_tiny_batch():
    df, series = onset_rows(16)
    cfg = OG.OnsetGRUConfig(train=TrainConfig(dropout=0.0, max_epochs=300, lr=1e-2))
    model, std, hist = OG.fit(df, series, cfg, early_stop=False)
    assert hist[-1][1] < 0.1 * hist[0][1]
    risk = OG.predict(model, std, df, series, cfg, (2.0,))[2.0]
    assert risk[df["event"]].min() > 0.9 and risk[~df["event"]].max() < 0.1


def test_seeded_run_reproduces():
    df, series = onset_rows(24, seed=1)
    cfg = OG.OnsetGRUConfig(train=TrainConfig(max_epochs=5, val_frac=0.25))
    a = OG.predict(*OG.fit(df, series, cfg)[:2], df, series, cfg, (2.0,))[2.0]
    b = OG.predict(*OG.fit(df, series, cfg)[:2], df, series, cfg, (2.0,))[2.0]
    other = OG.OnsetGRUConfig(train=TrainConfig(max_epochs=5, val_frac=0.25, seed=7))
    c = OG.predict(*OG.fit(df, series, other)[:2], df, series, other, (2.0,))[2.0]
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_validation_split_is_by_patient():
    df, _ = onset_rows(20)
    df = df.loc[df.index.repeat(2)].reset_index(drop=True)  # two rows per patient
    val = OG.val_split(df, 0.25, seed=0)
    assert val.sum() == 10
    assert not set(df.loc[val, "patient_id"]) & set(df.loc[~val, "patient_id"])
    assert not OG.val_split(df.iloc[:1], 0.5, 0).any()


@pytest.mark.parametrize("early_stop", [True, False])
def test_history_has_validation_only_with_early_stopping(early_stop):
    df, series = onset_rows(20)
    cfg = OG.OnsetGRUConfig(train=TrainConfig(max_epochs=2))
    _, _, hist = OG.fit(df, series, cfg, early_stop=early_stop)
    assert (hist[0][2] is not None) is early_stop
