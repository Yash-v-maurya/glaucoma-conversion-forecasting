"""M6 on the real data (full chain from download). Opt-in: `uv run pytest -m network`."""

import pytest

from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    import pandas as pd

    from glaucoma_outlook.calibration.run import run as calibrate
    from glaucoma_outlook.cohort.cohorts import build
    from glaucoma_outlook.cohort.splits import freeze
    from glaucoma_outlook.data.harmonise import harmonise, load_visits
    from glaucoma_outlook.models.run import run as models

    d = tmp_path_factory.mktemp("real")
    F.fetch(get_dataset("uwhvf"), d)
    F.fetch(get_dataset("rotterdam"), d, accept_licence=True)
    harmonise(d)
    build(load_visits(d), d)
    freeze(pd.read_parquet(d / "processed" / "eyes.parquet"), d)
    models(d)
    return calibrate(d)


def test_onset_is_calibrated_and_flag_meets_its_target(report):
    for h, r in report["onset"].items():
        best = r["methods_held_out"][r["selected_method"]]
        assert best["ece"] <= 0.03, h
        assert best["brier"] <= r["methods_held_out"]["none"]["brier"] + 1e-4
        f = r["flag_held_out"]
        assert f["fnr"] <= 0.12 and f["flag_rate"] < 0.9  # not the degenerate flag-all (E4)


def test_mondrian_bands_fix_global_under_coverage(report):
    p = report["progression"]
    assert p["mondrian"]["check_stage_x_speed_x_horizon"]["ok"]
    assert not p["global"]["check_stage_x_speed"]["ok"]  # E3 is real without Mondrian
    for lv in ("0.5", "0.8", "0.9", "0.95"):
        assert abs(p["mondrian"]["coverage"]["g2"]["all"][lv] - float(lv)) <= 0.02
