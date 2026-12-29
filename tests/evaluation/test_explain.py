"""SHAP of the shipped RSF: exact conversion, additivity, report."""

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.cli import app
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.evaluation import explain as X
from tests.evaluation.test_run import built  # noqa: F401  (module fixture)

CFG = X.ExplainConfig(baselines=BO.OnsetConfig(rsf_trees=20), n_background=30)


@given(st.floats(-50, 120, allow_nan=False), st.floats(-1e-3, 1e-3))
def test_float32_floor_agrees_with_sklearn_rule(thr, eps):
    t = np.array([thr])
    floor = X.float32_floor(t)[0]
    for x in np.array([thr, thr + eps, np.nextafter(np.float32(thr), np.float32(9e9))],
                      dtype=np.float32):  # fmt: skip
        sklearn_left = float(x) <= thr
        assert (float(x) <= floor) == sklearn_left
        assert (x <= np.float32(floor)) == sklearn_left
    assert floor <= thr


def _toy():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(rng.normal(size=(n, len(BO.FEATURES))), columns=BO.FEATURES)
    df["mtd"] = rng.normal(-2, 2, n)
    df["time"] = np.exp(1.5 + 0.4 * df["mtd"] + rng.normal(0, 0.3, n))
    df["event"] = rng.random(n) < 0.7
    return df


def test_risk_trees_reproduce_the_forest_and_shap_adds_up():
    df = _toy()
    rsf, med = BO.fit_rsf(df, CFG.baselines)
    x = BO.design(df, med)
    sv = X.shap_values(rsf, x, x[:40], (1.0, 3.0), 1e-6)
    for h, (base, vals, risk) in sv.items():
        fns = rsf.predict_survival_function(x)
        np.testing.assert_allclose(risk, 1 - BO._surv_at(fns, h), atol=1e-12)
        np.testing.assert_allclose(base + vals.sum(axis=1), risk, atol=1e-6)
        j = BO.FEATURES.index("mtd")
        assert np.argmax(np.abs(vals).mean(axis=0)) == j  # the only real signal
        rho = np.corrcoef(x[:, j], vals[:, j])[0, 1]
        assert rho < -0.5  # lower mean TD -> earlier onset -> higher risk


def test_fit_rsf_is_the_model_fit_predict_uses():
    df = _toy()
    rsf, med = BO.fit_rsf(df, CFG.baselines)
    want = BO.fit_predict("rsf", df, df, CFG.baselines)
    got = 1 - BO._surv_at(rsf.predict_survival_function(BO.design(df, med)), 2.0)
    np.testing.assert_allclose(got, want[2.0])


def test_run_explains_the_shipped_scores(built):  # noqa: F811
    d, _ = built
    rep = X.run(d, CFG.model_copy(update={"baselines": BO.OnsetConfig(rsf_trees=20)}))
    assert {"dev", "uwhvf_test", "rotterdam"} <= set(rep["cohorts"])
    for c in rep["cohorts"].values():
        for s in c.values():
            assert len(s["features"]) == len(BO.FEATURES)
            m = [f["mean_abs_shap"] for f in s["features"]]
            assert m == sorted(m, reverse=True)
    tab = pd.read_parquet(d / "results" / "shap_values.parquet")
    ev = pd.read_parquet(d / "results" / "eval_onset.parquet")
    j = tab.merge(ev[["eye_id", "anchor_visit", "raw_2y"]], on=["eye_id", "anchor_visit"])
    np.testing.assert_allclose(j["risk_2y"], j["raw_2y"], atol=1e-9)  # same forest as M7
    s = json.loads((d / "results" / "shap_results.json").read_text("utf-8"))
    assert "after the held-back cohorts" in s["note"]


def test_refuses_without_artefacts_or_other_model(built, tmp_path):  # noqa: F811
    import shutil

    with pytest.raises(DataError, match="not found"):
        X.run(tmp_path, CFG)
    d, _ = built
    e = tmp_path / "copy"
    shutil.copytree(d, e)
    p = e / "results" / "calibration_artifacts.json"
    art = json.loads(p.read_text("utf-8"))
    for a in art["onset"].values():
        a["model"] = "gru"
    p.write_text(json.dumps(art), encoding="utf-8")
    with pytest.raises(DataError, match="explains the RSF"):
        X.run(e, CFG)


def test_cli(built, monkeypatch):  # noqa: F811
    d, _ = built
    monkeypatch.setattr(X, "run", lambda _d: {"cohorts": {"dev": {"2y": {"features": [
        {"label": "Mean TD", "mean_abs_shap": 0.02}]}}}, "seconds": 1})  # fmt: skip
    out = CliRunner().invoke(app, ["evaluate", "explain", "--data-dir", str(d)])
    assert out.exit_code == 0, out.output
    assert "Mean TD" in out.output
