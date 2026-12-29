"""M7 on the real data: one command (`outlook reproduce`) from a fresh download regenerates
every reported number. Opt-in: `uv run pytest -m network` (several minutes)."""

import json

import pytest
from typer.testing import CliRunner

from glaucoma_outlook.cli import app
from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset

pytestmark = pytest.mark.network

# Headline numbers from the 27 Nov 2026 run (BRAIN.md / CONTEXT.md). If an intended change
# moves them, update both here and in the logs.
EXPECTED = {
    ("uwhvf_test", "2y"): 0.7622, ("uwhvf_test", "3y"): 0.7444,
    ("rotterdam", "2y"): 0.8274, ("rotterdam", "3y"): 0.8225,
}  # fmt: skip
EXPECTED_MAE = {"uwhvf_test": 1.8513, "rotterdam": 1.4871}


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    d = tmp_path_factory.mktemp("real")
    F.fetch(get_dataset("uwhvf"), d)
    F.fetch(get_dataset("rotterdam"), d, accept_licence=True)
    res = CliRunner().invoke(app, ["reproduce", "--data-dir", str(d)])
    assert res.exit_code == 0, res.output
    return json.loads((d / "results" / "evaluation_results.json").read_text(encoding="utf-8"))


def test_one_command_reproduces_the_headline_numbers(report):
    assert report["splits_sha256"].startswith("fa2b825bf476")
    for (c, h), auc in EXPECTED.items():
        assert report["held_back"][c]["onset"][h]["auroc"]["estimate"] == pytest.approx(
            auc, abs=1e-3
        )
    for c, mae in EXPECTED_MAE.items():
        assert report["held_back"][c]["progression"]["mae"]["estimate"] == pytest.approx(
            mae, abs=1e-3
        )
    assert {r["selected"] for r in report["internal_cv"]["onset"].values()} == {"rsf"}
    assert report["internal_cv"]["progression"]["selected"] == "lmm"
