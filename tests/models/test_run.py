"""End to end on a synthetic UWHVF-named cohort: cohort build, splits, `outlook models run`."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.cli import app
from glaucoma_outlook.cohort.cohorts import build
from glaucoma_outlook.cohort.splits import freeze
from glaucoma_outlook.models import run as R
from glaucoma_outlook.models.nets import TrainConfig
from tests.baselines.test_run import PATTERNS
from tests.cohort.helpers import visits as make_visits
from tests.models.helpers import noisy

FAST = R.ModelsConfig(
    onset=R.OG.OnsetGRUConfig(train=TrainConfig(max_epochs=3)),
    rate=R.PM.RateGRUConfig(train=TrainConfig(max_epochs=3)),
    baselines=BO.OnsetConfig(rsf_trees=20),
    n_boot=50,
)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    spec = {
        f"{p}:{eye}": [(t, loss) for t, loss in enumerate(PATTERNS[(p + (eye == "L")) % 4])]
        for p in range(80)
        for eye in ("R", "L")
    }
    d = tmp_path_factory.mktemp("synthetic")
    build(noisy(make_visits(spec, dataset="uwhvf"), sd=0.3), d)
    freeze(pd.read_parquet(d / "processed" / "eyes.parquet"), d)
    return d


def test_run_compares_and_selects(data_dir):
    rep = R.run(data_dir, FAST)
    on = rep["onset"]["horizons"]
    assert set(on) == {"2y", "3y"}
    for r in on.values():
        assert set(r["methods"]) == {*R.ONSET_BASELINES, "gru"}
        assert r["selected"] in {"gru", r["best_baseline"]}
        assert r["best_baseline"] in R.ONSET_BASELINES
    p = rep["progression"]
    assert {"rate_gru", "lmm", "last_value"} <= set(p["methods"])
    assert p["selected"] in {*p["methods"]}
    assert set(p["vs_best_baseline"]) == {"rate_gru", "lmm"}
    oof = pd.read_parquet(R.results_dir(data_dir) / "oof_onset.parquet")
    assert {"gru_2y", "rsf_3y", "fold"} <= set(oof.columns) and "test" not in set(oof["fold"])
    pr = pd.read_parquet(R.results_dir(data_dir) / "oof_progression.parquet")
    assert pr[["rate_gru", "rate_gru_scale", "lmm"]].notna().all().all()


def test_cli_prints_decisions(data_dir, monkeypatch):
    real_run = R.run
    monkeypatch.setattr(R, "run", lambda d: real_run(d, FAST))
    res = CliRunner().invoke(app, ["models", "run", "--data-dir", str(data_dir)])
    assert res.exit_code == 0, res.output
    assert "selected" in res.output and "MTD forecast" in res.output
    rep = json.loads((R.results_dir(data_dir) / "model_results.json").read_text("utf-8"))
    assert "decision_rule" in rep


def test_cli_without_cohort_gives_clear_error(tmp_path):
    res = CliRunner().invoke(app, ["models", "run", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1 and "cohort build" in res.output


WIN, TIE = {"estimate": 0.2, "ci95": [0.1, 0.3]}, {"estimate": 0.05, "ci95": [-0.1, 0.2]}


@pytest.mark.parametrize(
    ("vs_base", "pair", "expected"),
    [
        ({"lmm": TIE, "rate_gru": TIE}, TIE, "last_value"),  # nothing beats the baseline
        ({"lmm": WIN, "rate_gru": TIE}, TIE, "lmm"),
        ({"lmm": TIE, "rate_gru": WIN}, TIE, "rate_gru"),
        ({"lmm": WIN, "rate_gru": WIN}, TIE, "lmm"),  # tie between models -> simpler
        ({"lmm": WIN, "rate_gru": WIN}, WIN, "rate_gru"),  # complex one clearly better
    ],
)
def test_choose_prefers_the_simplest_clear_winner(vs_base, pair, expected):
    sel, pairwise = R.choose("last_value", ("lmm", "rate_gru"), vs_base, lambda m, ref: pair)
    assert sel == expected
    assert bool(pairwise) == (vs_base["lmm"] is WIN and vs_base["rate_gru"] is WIN)
