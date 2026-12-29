"""M8 build/load on the synthetic M3-M6 chain: same models as M7, hashed files, CLI."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.baselines import progression as BP
from glaucoma_outlook.baselines.run import _load
from glaucoma_outlook.calibration import run as K
from glaucoma_outlook.cli import app
from glaucoma_outlook.cohort.cohorts import build as build_cohorts
from glaucoma_outlook.cohort.splits import freeze, load_splits, split_of
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.data.schema import TD_COLS
from glaucoma_outlook.engine import EyeHistory, load
from glaucoma_outlook.engine import build as EB
from glaucoma_outlook.engine import outlook as O
from glaucoma_outlook.evaluation import final as FN
from glaucoma_outlook.models import run as M5
from glaucoma_outlook.models.sequences import eye_series
from tests.cohort.helpers import visits as make_visits
from tests.engine.helpers import history
from tests.evaluation.test_run import FAST, spec
from tests.models.helpers import noisy

CFG = EB.BuildConfig(onset=BO.OnsetConfig(rsf_trees=20))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("engine")
    v = pd.concat([make_visits(spec(100), dataset="uwhvf"),
                   make_visits(spec(20), dataset="rotterdam")], ignore_index=True)  # fmt: skip
    build_cohorts(noisy(v, sd=0.3), d)
    freeze(pd.read_parquet(d / "processed" / "eyes.parquet"), d)
    M5.run(d, FAST)
    K.run(d)
    # The flat synthetic fields make M5 pick a baseline forecaster; the real data picked the LMM
    # (and the engine ships only RSF + LMM), so the test sets the real choice.
    p = d / "results" / "calibration_artifacts.json"
    art = json.loads(p.read_text(encoding="utf-8"))
    art["progression"]["model"] = "lmm"
    art["onset"] = {k: v | {"model": "rsf"} for k, v in art["onset"].items()}
    p.write_text(json.dumps(art), encoding="utf-8")
    return d, EB.build(d, CFG)


def eye_of(visits: pd.DataFrame, eye_id: str, upto: int, sex="unknown") -> dict:
    g = visits[visits["eye_id"] == eye_id].sort_values("visit").iloc[: upto + 1]
    h = history(g["time_years"].to_numpy(), g[TD_COLS].to_numpy(float), eye=eye_id[-1], sex=sex)
    for v, a in zip(h["visits"], g["age_years"], strict=True):
        v["age"] = None if pd.isna(a) else float(a)
    return h


def test_files_and_manifest(built):
    d, m = built
    out = EB.engine_dir(d)
    assert {p.name for p in out.iterdir()} == {*EB.FILES, "manifest.json", EB.DEMO_FILE}
    assert m["splits_sha256"] == load_splits(d)["sha256"]
    assert set(m["files"]) == set(EB.FILES)
    assert {"scikit-learn", "scikit-survival"} <= set(m["packages"])
    spec_ = json.loads((out / "engine.json").read_text(encoding="utf-8"))
    for key, t in spec_["onset"].items():
        assert t["high"] >= t["tau"] and key in ("2y", "3y")
        assert sum(x["rows"] for x in t["development"].values()) > 0
    assert spec_["training"]["rsf_trees"] == 20


def test_engine_reproduces_the_m7_models(built):
    d, _ = built
    eng = load(d)
    tab = _load(d)
    folds = split_of(load_splits(d))
    feats = BO.features(tab["onset_landmarks"], tab["visits"], tab["visit_labels"], tab["eyes"])
    feats["cohort"] = FN.cohort_of(feats, folds)
    art = json.loads((d / "results" / "calibration_artifacts.json").read_text("utf-8"))
    dev, tgt = feats[feats["cohort"] == "dev"], feats[feats["cohort"] != "dev"]
    ref = FN.onset_final(dev, tgt, art["onset"], None, CFG.onset)
    sexes = tab["eyes"].set_index("eye_id")["sex"]
    for _, r in ref.sample(min(15, len(ref)), random_state=0).iterrows():
        h = EyeHistory.model_validate(eye_of(tab["visits"], r["eye_id"], int(r["anchor_visit"]),
                                             sexes[r["eye_id"]]))  # fmt: skip
        p, why = O.prepare(h)
        assert not why
        raw, _ = eng.onset_scores(p, O.field_loss(p.full), h.sex, h.eye)
        assert raw["2y"] == pytest.approx(r["raw_2y"], abs=1e-12)
        assert raw["3y"] == pytest.approx(r["raw_3y"], abs=1e-12)
        assert eng.predict(h).pathway == "at_risk"

    rows = BP.forecast_rows(tab["visits"], tab["eyes"], BP.ProgressionConfig())
    rows["cohort"] = FN.cohort_of(rows, folds)
    series = eye_series(tab["visits"])
    pf = FN.progression_final(rows, (rows["cohort"] == "dev").to_numpy(), series, tab["eyes"],
                              art["progression"])  # fmt: skip
    for _, r in pf.head(20).iterrows():
        s = series[r["eye_id"]]
        a = int(r["anchor_visit"])
        mean, _ = eng.lmm.eye_posterior(s.t[: a + 1], s.mtd[: a + 1])
        assert mean[0] + mean[1] * s.t[int(r["target_visit"])] == pytest.approx(r["pred"])


def test_guard_limits_mark_where_the_forest_stops_changing(built):
    eng = load(built[0])
    x = np.tile(eng.median, (3, 1))
    for i, extra in enumerate((0.01, 1.0, 50.0)):
        for f, lim in eng.guard_max.items():
            x[i, BO.FEATURES.index(f)] = lim + extra
    s = [fn.y for fn in eng.rsf.predict_survival_function(x)]
    np.testing.assert_allclose(s[0], s[1])
    np.testing.assert_allclose(s[0], s[2])


def test_load_checks_hashes_and_versions(built, tmp_path):
    d, _ = built
    src = EB.engine_dir(d)
    dst = tmp_path / "copy"
    dst.mkdir()
    for p in src.iterdir():
        (dst / p.name).write_bytes(p.read_bytes())
    assert load(dst).version.startswith("engine_v1 ")
    spec_ = json.loads((dst / "engine.json").read_text(encoding="utf-8"))
    spec_["onset"]["2y"]["tau"] = 0.0
    (dst / "engine.json").write_text(json.dumps(spec_), encoding="utf-8")
    with pytest.raises(DataError, match="does not match"):
        load(dst)
    (dst / "engine.json").write_bytes((src / "engine.json").read_bytes())
    man = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    man["packages"]["scikit-learn"] = "0.0.1"
    (dst / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(DataError, match="rebuild"):
        load(dst)
    with pytest.raises(DataError, match="engine build"):
        load(tmp_path / "nothing")


def test_build_refuses_other_models_and_missing_inputs(built, tmp_path):
    d, _ = built
    p = d / "results" / "calibration_artifacts.json"
    original = p.read_text(encoding="utf-8")
    try:
        art = json.loads(original)
        art["progression"]["model"] = "rate_gru"
        p.write_text(json.dumps(art), encoding="utf-8")
        with pytest.raises(DataError, match="ships the RSF and the LMM"):
            EB.build(d, CFG)
    finally:
        p.write_text(original, encoding="utf-8")
    with pytest.raises(DataError, match="reproduce"):
        EB.build(tmp_path, CFG)


def test_cli_build_and_predict(built, tmp_path, monkeypatch):
    d, _ = built
    real = EB.build
    monkeypatch.setattr(EB, "build", lambda x: real(x, CFG))
    res = CliRunner().invoke(app, ["engine", "build", "--data-dir", str(d)])
    assert res.exit_code == 0, res.output
    tab = _load(d)
    eye_id = tab["eyes"].query("dataset == 'uwhvf'")["eye_id"].iloc[0]
    f = tmp_path / "eye.json"
    f.write_text(json.dumps(eye_of(tab["visits"], eye_id, 4)), encoding="utf-8")
    res = CliRunner().invoke(app, ["engine", "predict", str(f), "--data-dir", str(d)])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["status"] == "ok" and "not a diagnosis" in out["disclaimer"]
    f.write_text(json.dumps({"eye": "R", "visits": [], "name": "x"}), encoding="utf-8")
    res = CliRunner().invoke(app, ["engine", "predict", str(f), "--data-dir", str(d)])
    assert res.exit_code == 2 and "invalid eye file" in res.output
    res = CliRunner().invoke(app, ["engine", "predict", str(f), "--data-dir", str(tmp_path)])
    assert res.exit_code == 1
    res = CliRunner().invoke(app, ["engine", "build", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1


def test_demo_eyes_come_only_from_the_locked_test_set(built):
    import hashlib

    d, _ = built
    demos = EB.load_demos(d)
    assert demos and len({x["label"] for x in demos}) == len(demos)
    folds = split_of(load_splits(d))
    test_ids = {hashlib.sha256(p.encode()).hexdigest() for p, f in folds.items() if f == "test"}
    eng = load(d)
    for x in demos:
        assert x["patient_sha256"] in test_ids and x["source"] == "UWHVF locked test set"
        assert "uwhvf" not in json.dumps(x["eye"])  # no dataset ids in the eye itself
        assert eng.predict(x["eye"]).pathway == x["kind"].split(" (")[0].replace(" ", "_")
    # neutral labels in DEMO_KINDS order: the label never gives the result away
    assert [x["label"] for x in demos] == [f"Eye {c}" for c in "ABCDEFG"[: len(demos)]]
    assert not any(w in x["label"] for x in demos for w in ("risk", "loss", "confirm"))
    assert EB.load_demos(d / "nowhere") == []


def test_cli_predict_demo(built):
    d, _ = built
    n = len(EB.load_demos(d))
    res = CliRunner().invoke(app, ["engine", "predict", "--demo", "1", "--data-dir", str(d)])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)  # the label goes to stderr, so stdout stays pure JSON
    assert out["status"] == "ok" and res.stderr.startswith("Eye A (")
    for args in (["--demo", str(n + 1)], ["--demo", "0"], []):
        res = CliRunner().invoke(app, ["engine", "predict", *args, "--data-dir", str(d)])
        assert res.exit_code == 2
