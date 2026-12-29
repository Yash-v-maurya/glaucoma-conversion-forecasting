"""Nested-CV tuning on the synthetic chain."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.cli import app
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.models import run as M5
from glaucoma_outlook.tuning import run as T
from glaucoma_outlook.tuning import search as S
from tests.models.test_run import FAST, data_dir  # noqa: F401  (module fixture)

TUNE = T.TuningConfig(
    baselines=FAST.baselines,
    onset=FAST.onset,
    rate=FAST.rate,
    rsf_grid=({"rsf_min_leaf": 15, "rsf_max_features": "sqrt"}, {"rsf_min_leaf": 5}),
    gru_grid=({"hidden": 32, "weight_decay": 1e-4}, {"hidden": 8}),
    rsf_search_trees=10,
    n_boot=30,
)


@pytest.fixture(scope="module")
def tuned(data_dir):  # noqa: F811
    M5.run(data_dir, FAST)
    return data_dir, T.run(data_dir, TUNE)


def test_grids_start_with_the_shipped_defaults():
    assert T.RSF_GRID[0] == {
        "rsf_min_leaf": BO.OnsetConfig().rsf_min_leaf,
        "rsf_max_features": BO.OnsetConfig().rsf_max_features,
    }
    tr = T.TuningConfig().onset.train
    assert T.GRU_GRID[0] == {"hidden": tr.hidden, "weight_decay": tr.weight_decay}
    assert len(T.RSF_GRID) == len({json.dumps(g, sort_keys=True) for g in T.RSF_GRID}) == 8
    assert len(T.GRU_GRID) == len({json.dumps(g, sort_keys=True) for g in T.GRU_GRID}) == 6


def test_pick_prefers_the_first_on_ties_and_skips_nan():
    assert S._pick([0.7, 0.7, 0.6], higher_better=True) == 0
    assert S._pick([np.nan, 0.6, 0.65], higher_better=True) == 2
    assert S._pick([1.0, 0.5, 0.5], higher_better=False) == 1


def test_report_structure_and_decision(tuned):
    d, rep = tuned
    for name, n in (("rsf", 2), ("gru", 2), ("rate_gru", 2)):
        assert len(rep[name]["grid"]) == n
        assert len(rep[name]["per_outer_fold"]) == 5
        assert all(f["chosen"] in rep[name]["grid"] for f in rep[name]["per_outer_fold"])
    assert set(rep["onset"]) == {"2y", "3y"}
    assert rep["decision"]["progression"] in {"lmm (unchanged)", "rate_gru (tuned)"}
    on = pd.read_parquet(d / "results" / "oof_tuned_onset.parquet")
    assert on[["rsf_tuned_2y", "gru_tuned_3y"]].notna().all().all()
    pr = pd.read_parquet(d / "results" / "oof_tuned_progression.parquet")
    assert pr["rate_gru_tuned"].notna().all()


def test_default_choice_reproduces_m5(tuned):
    """Where an outer fold kept the default setting, the tuned predictions are M5's."""
    d, rep = tuned
    on = pd.read_parquet(d / "results" / "oof_tuned_onset.parquet")
    for name, cols in (("rsf", ("rsf_tuned_2y", "rsf_2y")), ("gru", ("gru_tuned_2y", "gru_2y"))):
        kept = [
            f["fold"] for f in rep[name]["per_outer_fold"] if f["chosen"] == rep[name]["grid"][0]
        ]
        rows = on["fold"].isin(kept)
        np.testing.assert_allclose(on.loc[rows, cols[0]], on.loc[rows, cols[1]], atol=1e-6)
    pr = pd.read_parquet(d / "results" / "oof_tuned_progression.parquet")
    kept = [f["fold"] for f in rep["rate_gru"]["per_outer_fold"]
            if f["chosen"] == rep["rate_gru"]["grid"][0]]  # fmt: skip
    m5 = pd.read_parquet(d / "results" / "oof_progression.parquet")
    rows = m5["fold"].isin(kept).to_numpy()
    np.testing.assert_allclose(pr.loc[rows, "rate_gru_tuned"], pr.loc[rows, "rate_gru"], atol=1e-5)


def test_rsf_inner_search_never_sees_the_outer_fold(data_dir, monkeypatch):  # noqa: F811
    from glaucoma_outlook.baselines.run import _load, dev_only
    from glaucoma_outlook.cohort.splits import load_splits, split_of

    tab = _load(data_dir)
    folds = split_of(load_splits(data_dir, tab["eyes"]))
    feats = BO.features(dev_only(tab["onset_landmarks"], folds), tab["visits"],
                        tab["visit_labels"], tab["eyes"])  # fmt: skip
    seen = []
    real = BO.fit_predict

    def spy(method, train, test, cfg):
        seen.append((frozenset(train["fold"]), frozenset(test["fold"])))
        assert not set(train["patient_id"]) & set(test["patient_id"])
        return real(method, train, test, cfg)

    monkeypatch.setattr(S.BO, "fit_predict", spy)
    S.rsf_nested(feats, FAST.baselines, TUNE.rsf_grid, 10)
    n_folds = feats["fold"].nunique()
    inner = [s for s in seen if len(s[1]) == 2]
    assert len(inner) == len(TUNE.rsf_grid) * n_folds * (n_folds - 1) // 2
    assert all(len(tr) == n_folds - 2 and not tr & te for tr, te in inner)
    outer = [s for s in seen if len(s[1]) == 1]
    assert len(outer) == n_folds and all(len(tr) == n_folds - 1 for tr, _ in outer)


def test_needs_model_results(tmp_path):
    with pytest.raises(DataError, match="models run"):
        T.run(tmp_path, TUNE)


def test_cli_prints(tuned, monkeypatch):
    d, rep = tuned
    monkeypatch.setattr(T, "run", lambda _d: rep)
    out = CliRunner().invoke(app, ["tune", "run", "--data-dir", str(d)])
    assert out.exit_code == 0, out.output
    assert "decision" in out.output
