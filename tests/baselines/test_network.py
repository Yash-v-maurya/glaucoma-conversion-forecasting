"""M4 on the real data. Opt-in: `uv run pytest -m network`."""

import pytest

from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    import pandas as pd

    from glaucoma_outlook.baselines.run import run
    from glaucoma_outlook.cohort.cohorts import build
    from glaucoma_outlook.cohort.splits import freeze
    from glaucoma_outlook.data.harmonise import harmonise, load_visits

    d = tmp_path_factory.mktemp("real")
    F.fetch(get_dataset("uwhvf"), d)
    F.fetch(get_dataset("rotterdam"), d, accept_licence=True)
    harmonise(d)
    build(load_visits(d), d)
    freeze(pd.read_parquet(d / "processed" / "eyes.parquet"), d)
    return run(d)


def test_scope_is_uwhvf_dev_folds(report):
    on = report["onset"]
    assert on["eyes"] < 792 and on["rows"] < 2008  # the locked test set is held back
    assert report["splits_sha256"].startswith("fa2b825bf476")


def test_progression_baselines_are_plausible(report):
    fc = report["progression"]["forecast"]["methods"]
    assert 1.0 < fc["last_value"]["mae"] < 3.5
    assert fc["last_value"]["mae"] <= fc["linear_trend"]["mae"]  # short histories extrapolate badly
    assert report["progression"]["poplr"]["eyes"] > 100


def test_onset_baselines_are_plausible(report):
    m = report["onset"]["methods"]
    for name in ("logistic", "gbm", "cox", "rsf"):
        for h in ("2y", "3y"):
            assert 0.7 < m[name][h]["auroc"] < 0.95, (name, h)
            assert m[name][h]["brier"] < m[name][h]["prevalence"]  # beats a constant 0
