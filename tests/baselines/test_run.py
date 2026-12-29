"""End to end on a synthetic UWHVF-named cohort: build, splits, `outlook baselines run`."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.baselines import run as R
from glaucoma_outlook.cli import app
from glaucoma_outlook.cohort.cohorts import build
from glaucoma_outlook.cohort.splits import freeze, split_of
from glaucoma_outlook.data.acquire import DataError
from tests.cohort.helpers import visits as make_visits

C, L = False, True
PATTERNS = [
    [C] * 7,  # stays onset-free
    [C, C, C, C, L, L, L, L],  # converter
    [L] * 10,  # glaucoma from the start: progression + PoPLR rows
    [C, C, C, L, C, C, C, C],  # one unconfirmed loss
]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    spec = {
        f"{p}:{eye}": [(t, loss) for t, loss in enumerate(PATTERNS[(p + (eye == "L")) % 4])]
        for p in range(80)
        for eye in ("R", "L")
    }
    d = tmp_path_factory.mktemp("synthetic")
    build(make_visits(spec, dataset="uwhvf"), d)
    eyes = pd.read_parquet(d / "processed" / "eyes.parquet")
    splits, _ = freeze(eyes, d)
    return d, splits


def test_cli_writes_results_from_dev_folds_only(built):
    d, splits = built
    res = CliRunner().invoke(app, ["baselines", "run", "--data-dir", str(d)])
    assert res.exit_code == 0, res.output
    assert "Onset risk" in res.output and "MTD forecast" in res.output
    rep = json.loads(R.results_path(d).read_text(encoding="utf-8"))
    assert rep["splits_sha256"] == splits["sha256"]
    assert set(rep["onset"]["methods"]) == {"anchor_mtd", "mtd_slope", "logistic", "gbm", "cox",
                                            "rsf"}  # fmt: skip
    assert set(rep["progression"]["forecast"]["methods"]) == {"last_value", "context_mean",
                                                              "linear_trend"}  # fmt: skip
    test_patients = len(splits["assignment"]["test"])
    dev_patients = 80 - test_patients
    assert rep["onset"]["patients"] <= dev_patients < 80
    lm = pd.read_parquet(d / "processed" / "onset_landmarks.parquet")
    dev = lm[lm["patient_id"].map(split_of(splits)) != "test"]
    assert rep["onset"]["rows"] == len(dev) < len(lm)
    assert rep["progression"]["poplr"]["eyes"] > 0


def test_dev_only_refuses_unknown_patients():
    df = pd.DataFrame({"dataset": ["uwhvf"], "patient_id": ["uwhvf:999"]})
    with pytest.raises(DataError):
        R.dev_only(df, {})


def test_cli_without_cohort_gives_clear_error(tmp_path):
    res = CliRunner().invoke(app, ["baselines", "run", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1 and "cohort build" in res.output
