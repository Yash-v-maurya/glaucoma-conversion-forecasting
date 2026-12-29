"""M5 on the real data. Opt-in: `uv run pytest -m network`."""

import pytest

from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    import pandas as pd

    from glaucoma_outlook.cohort.cohorts import build
    from glaucoma_outlook.cohort.splits import freeze
    from glaucoma_outlook.data.harmonise import harmonise, load_visits
    from glaucoma_outlook.models.run import run

    d = tmp_path_factory.mktemp("real")
    F.fetch(get_dataset("uwhvf"), d)
    F.fetch(get_dataset("rotterdam"), d, accept_licence=True)
    harmonise(d)
    build(load_visits(d), d)
    freeze(pd.read_parquet(d / "processed" / "eyes.parquet"), d)
    return run(d)


def test_onset_gru_is_in_the_baseline_range_and_judged(report):
    for h, r in report["onset"]["horizons"].items():
        gru = r["methods"]["gru"]
        assert 0.75 < gru["auroc"] < 0.95, h
        assert gru["brier"] < gru["prevalence"]
        gain = r["gru_vs_best_baseline"]["auroc_gain"]
        assert (r["selected"] == "gru") == (gain["ci95"][0] > 0)


def test_progression_models_beat_naive_extrapolation(report):
    p = report["progression"]
    m = p["methods"]
    for name in ("lmm", "rate_gru"):
        assert m[name]["mae"] < m["linear_trend"]["mae"]
        assert m[name]["rmse"] < 5  # no runaway forecasts
    assert p["selected"] in {"lmm", "rate_gru", p["best_baseline"]}
