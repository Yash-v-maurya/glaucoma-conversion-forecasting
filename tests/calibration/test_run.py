"""M6 runner on hand-made M5 outputs (no training needed)."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.calibration import probability as PR
from glaucoma_outlook.calibration import run as R
from glaucoma_outlook.cli import app
from glaucoma_outlook.data.acquire import DataError


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    n = 3000
    pid = rng.integers(0, 600, n)
    lm = pd.DataFrame({"dataset": "uwhvf", "patient_id": [f"uwhvf:{p}" for p in pid],
                       "eye_id": [f"uwhvf:{p}:R" for p in pid],
                       "anchor_visit": np.arange(n)})  # fmt: skip
    oof = lm.assign(fold=[f"fold{p % 5}" for p in pid])
    for h in ("2y", "3y"):
        raw = 1 / (1 + np.exp(-rng.normal(-2, 1, n)))
        y = (rng.random(n) < raw).astype(int)
        m = (rng.random(n) < 0.85).astype(int)
        lm[f"y_{h}"], lm[f"m_{h}"] = y * m, m
        oof[f"rsf_{h}"] = raw
    proc, res = tmp_path / "processed", tmp_path / "results"
    proc.mkdir()
    res.mkdir()
    lm.to_parquet(proc / "onset_landmarks.parquet", index=False)
    oof.to_parquet(res / "oof_onset.parquet", index=False)
    k = 4000
    pid = rng.integers(0, 500, k)
    sd = rng.uniform(0.8, 2.0, k)
    pr = pd.DataFrame({
        "eye_id": [f"uwhvf:{p}:R" for p in pid], "patient_id": [f"uwhvf:{p}" for p in pid],
        "fold": [f"fold{p % 5}" for p in pid], "lmm": 0.0, "lmm_sd": sd,
        "anchor_visit": 2, "target_visit": 3,
        "truth": rng.normal(0, sd), "lmm_slope": rng.normal(-0.3, 0.5, k),
        "last_value": rng.uniform(-20, 0, k), "horizon": rng.uniform(0.2, 5, k),
    })  # fmt: skip
    pr.to_parquet(res / "oof_progression.parquet", index=False)
    models = {"splits_sha256": "abc", "onset": {"horizons": {"2y": {"selected": "rsf"},
              "3y": {"selected": "rsf"}}}, "progression": {"selected": "lmm"}}  # fmt: skip
    (res / "model_results.json").write_text(json.dumps(models), encoding="utf-8")
    return tmp_path


def test_run_reports_held_out_guarantees(data_dir):
    rep = R.run(data_dir)
    for h in ("2y", "3y"):
        r = rep["onset"][h]
        assert r["selected_method"] in PR.METHODS
        assert r["methods_held_out"]["none"]["calibration_ok"]  # raw scores are calibrated here
        assert (
            abs(r["flag_held_out"]["fnr"] - 0.10) < 0.05
            and len(r["flag_held_out"]["fnr_per_fold"]) == 5
        )
    m = rep["progression"]["mondrian"]
    assert m["coverage"]["g2"]["all"]["0.9"] == pytest.approx(0.9, abs=0.02)
    assert m["check_speed"]["judged_groups"] >= 1
    art = json.loads((data_dir / "results" / "calibration_artifacts.json").read_text("utf-8"))
    cal = PR.Calibrator.from_dict(art["onset"]["2y"]["calibrator"])
    assert 0 <= cal(np.array([0.3]))[0] <= 1
    assert art["onset"]["3y"]["flag"]["tau"] > 0
    assert "all" in art["progression"]["bands"]["quantiles"]
    ho = pd.read_parquet(data_dir / "results" / "heldout_onset.parquet")
    assert ho["p_2y"].notna().sum() == int(pd.read_parquet(
        data_dir / "processed" / "onset_landmarks.parquet")["m_2y"].sum())  # fmt: skip
    hp = pd.read_parquet(data_dir / "results" / "heldout_progression.parquet")
    assert (hp["half_0.9"] > hp["half_0.5"]).all()


def test_rate_gru_and_baseline_scales():
    oof = pd.DataFrame({"rate_gru": [1.0], "rate_gru_scale": [2.0], "last_value": [3.0]})
    assert R._pred_sd(oof, "rate_gru")[1][0] == pytest.approx(2 * np.sqrt(2))
    assert R._pred_sd(oof, "last_value")[1][0] == 1.0


def test_judge_ignores_small_groups_and_the_total():
    table = {"all": {"n": 9999, "0.9": 0.5}, "big": {"n": 300, "0.9": 0.85},
             "small": {"n": 20, "0.9": 0.1}}  # fmt: skip
    j = R.judge(table, (0.9,))
    assert j["judged_groups"] == 1 and [f["group"] for f in j["failures"]] == ["big"]


def test_missing_inputs_and_stale_oof(tmp_path, data_dir):
    with pytest.raises(DataError, match="models run"):
        R.run(tmp_path / "empty")
    p = data_dir / "results" / "oof_progression.parquet"
    pd.read_parquet(p).drop(columns=["lmm_slope"]).to_parquet(p)
    with pytest.raises(DataError, match="predates M6"):
        R.run(data_dir)


def test_cli(data_dir, tmp_path):
    res = CliRunner().invoke(app, ["calibrate", "run", "--data-dir", str(data_dir)])
    assert res.exit_code == 0, res.output
    assert "flag 2y" in res.output and "mondrian" in res.output
    bad = CliRunner().invoke(app, ["calibrate", "run", "--data-dir", str(tmp_path / "x")])
    assert bad.exit_code == 1
