"""M7 end to end on a synthetic UWHVF + Rotterdam cohort, checked against a golden file.

Regenerate the golden file after an intended change (PowerShell):
    $env:UPDATE_GOLDEN = "1"; uv run pytest tests/evaluation/test_run.py
    Remove-Item Env:UPDATE_GOLDEN
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.calibration import run as K
from glaucoma_outlook.cli import app
from glaucoma_outlook.cohort.cohorts import build
from glaucoma_outlook.cohort.splits import freeze
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.evaluation import final as FN
from glaucoma_outlook.evaluation import run as E
from glaucoma_outlook.models import run as M5
from glaucoma_outlook.models.nets import TrainConfig
from tests.baselines.test_run import PATTERNS
from tests.cohort.helpers import visits as make_visits
from tests.models.helpers import noisy

GOLDEN = Path(__file__).parents[1] / "golden" / "evaluation_synthetic.json"
FAST = M5.ModelsConfig(
    onset=M5.OG.OnsetGRUConfig(train=TrainConfig(max_epochs=3)),
    rate=M5.PM.RateGRUConfig(train=TrainConfig(max_epochs=3)),
    baselines=BO.OnsetConfig(rsf_trees=20),
    n_boot=50,
)
EVAL = E.EvaluationConfig(
    n_boot=50,
    baselines=BO.OnsetConfig(rsf_trees=20),
    onset_gru=FAST.onset,
    rate_gru=FAST.rate,
)
VOLATILE = {"seconds"}


def spec(n: int):
    return {
        f"{p}:{eye}": [(t, loss) for t, loss in enumerate(PATTERNS[(p + (eye == "L")) % 4])]
        for p in range(n)
        for eye in ("R", "L")
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    v = pd.concat([make_visits(spec(100), dataset="uwhvf"),
                   make_visits(spec(20), dataset="rotterdam")], ignore_index=True)  # fmt: skip
    build(noisy(v, sd=0.3), d)
    freeze(pd.read_parquet(d / "processed" / "eyes.parquet"), d)
    M5.run(d, FAST)
    K.run(d)
    return d, E.run(d, EVAL)


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def close(a, b, path="") -> list[str]:
    """Differences between two JSON trees (numbers within 2e-3)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        return out + [m for k in set(a) & set(b) for m in close(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [
            m
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for m in close(x, y, f"{path}[{i}]")
        ]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int | float):
        return [] if a == b else [f"{path}: {a!r} != {b!r}"]
    if isinstance(b, int | float) and abs(a - b) <= 2e-3:
        return []
    return [f"{path}: {a!r} != {b!r}"]


def test_golden_file(built):
    _, rep = built
    rep = strip(json.loads(json.dumps(rep)))
    if os.environ.get("UPDATE_GOLDEN") == "1" or not GOLDEN.exists():
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
        pytest.skip("golden file written; rerun to compare")
    diffs = close(rep, json.loads(GOLDEN.read_text(encoding="utf-8")))
    assert not diffs, "\n".join(diffs[:20])


def test_structure_and_scope(built):
    d, rep = built
    assert set(rep["held_back"]) == {"uwhvf_test", "rotterdam"}
    assert "grape" in rep["not_evaluated"]
    for c in ("internal_cv", "uwhvf_test", "rotterdam"):
        assert {"onset", "progression"} <= set(rep["fairness"][c])
    tests = rep["internal_cv"]["statistics"]["tests"]
    assert tests and all({"p", "p_holm", "significant"} <= set(t) for t in tests.values())
    assert all(t["p_holm"] >= t["p"] for t in tests.values())
    ev = pd.read_parquet(d / "results" / "eval_onset.parquet")
    assert set(ev["cohort"]) <= set(FN.COHORTS) and "dev" not in set(ev["cohort"])
    md = (d / "results" / "evaluation_tables.md").read_text(encoding="utf-8")
    assert "Held-back cohort: rotterdam" in md and "not a diagnosis" in md


def test_deep_learning_comparison(built):
    d, rep = built
    deep = rep["deep_learning_comparison"]
    assert "after the held-back cohorts" in deep["note"]
    for c in ("uwhvf_test", "rotterdam"):
        for k, x in deep[c]["onset"].items():
            sel = rep["held_back"][c]["onset"][k]
            assert x["model"] == "gru" and x["rows"] == sel["rows"]
            gain = sel["auroc"]["estimate"] - x["auroc"]["estimate"]
            assert abs(x["selected_auroc_gain"]["estimate"] - gain) < 2e-3
        x, sel = deep[c]["progression"], rep["held_back"][c]["progression"]
        assert x["model"] == "rate_gru" and x["rows"] == sel["rows"]
        assert abs(x["selected_mae_gain_db"]["estimate"]
                   - (x["mae"]["estimate"] - sel["mae"]["estimate"])) < 2e-3  # fmt: skip
    ev = pd.read_parquet(d / "results" / "eval_onset.parquet")
    assert ev[["gru_2y", "gru_3y"]].stack().between(0, 1).all()
    assert "rate_gru" in pd.read_parquet(d / "results" / "eval_progression.parquet")
    md = (d / "results" / "evaluation_tables.md").read_text(encoding="utf-8")
    assert "Deep-learning comparison" in md


def test_decision_curves(built):
    from glaucoma_outlook.evaluation import decision as DC

    d, rep = built
    dc = rep["decision_curves"]
    assert "after the held-back cohorts" in dc["note"]
    assert {"internal_cv", "uwhvf_test", "rotterdam"} <= set(dc)
    ev = pd.read_parquet(d / "results" / "eval_onset.parquet")
    for c in ("uwhvf_test", "rotterdam"):
        for k, x in dc[c].items():
            assert x["rows"] == rep["held_back"][c]["onset"][k]["rows"]
            assert {"treat_all", "rsf_calibrated", "logistic", "gru", "flag"} == set(
                x["net_benefit"]
            )
            h = float(k[:-1])
            t = ev[(ev["cohort"] == c) & (ev[f"m_{k}"] == 1)]
            want = DC.curve(t[f"y_{k}"].to_numpy(), t[f"p_{k}"].to_numpy())
            np.testing.assert_allclose(x["net_benefit"]["rsf_calibrated"], want, atol=1e-5)
            assert h in (2.0, 3.0)
    for k, x in dc["internal_cv"].items():
        r = rep["internal_cv"]["onset"][k]
        assert x["rows"] == r[r["selected"]]["n"]
    md = (d / "results" / "evaluation_tables.md").read_text(encoding="utf-8")
    assert "Decision curves" in md


def test_deep_comparison_leaves_shipped_numbers_unchanged(built, tmp_path):
    import shutil

    d, rep = built
    e = tmp_path / "copy"
    shutil.copytree(d, e)
    off = E.run(e, EVAL.model_copy(update={"deep_comparison": False}))
    assert "deep_learning_comparison" not in off
    assert not close(strip(off["held_back"]), strip(rep["held_back"]))
    assert not close(strip(off["fairness"]), strip(rep["fairness"]))


def test_cohort_of():
    df = pd.DataFrame({"dataset": ["uwhvf", "uwhvf", "rotterdam"],
                       "patient_id": ["uwhvf:1", "uwhvf:2", "rotterdam:1"]})  # fmt: skip
    assert FN.cohort_of(df, {"uwhvf:1": "test", "uwhvf:2": "fold3"}).tolist() == [
        "uwhvf_test", "dev", "rotterdam"
    ]  # fmt: skip


def test_refuses_results_from_another_split(built, tmp_path):
    d, _ = built
    p = d / "results" / "model_results.json"
    original = p.read_text(encoding="utf-8")
    try:
        p.write_text(json.dumps(json.loads(original) | {"splits_sha256": "x"}), encoding="utf-8")
        with pytest.raises(DataError, match="different split"):
            E.run(d, EVAL)
    finally:
        p.write_text(original, encoding="utf-8")
    with pytest.raises(DataError, match="reproduce"):
        E.run(tmp_path, EVAL)


def test_cli_evaluate_and_reproduce_errors(built, tmp_path, monkeypatch):
    d, _ = built
    real = E.run
    monkeypatch.setattr(E, "run", lambda x: real(x, EVAL))
    res = CliRunner().invoke(app, ["evaluate", "run", "--data-dir", str(d)])
    assert res.exit_code == 0, res.output
    assert "Nadeau-Bengio" in res.output and "fairness rotterdam" in res.output
    res = CliRunner().invoke(app, ["evaluate", "run", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1
    res = CliRunner().invoke(app, ["reproduce", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1 and "harmonise" in res.output


@pytest.mark.parametrize("model", ["rate_gru", "last_value"])
def test_final_progression_supports_every_shippable_model(built, model, monkeypatch):
    from glaucoma_outlook.baselines import progression as BP
    from glaucoma_outlook.baselines.run import _load
    from glaucoma_outlook.cohort.splits import load_splits, split_of
    from glaucoma_outlook.models.sequences import eye_series

    d, _ = built
    tab = _load(d)
    folds = split_of(load_splits(d))
    rows = BP.forecast_rows(tab["visits"], tab["eyes"], BP.ProgressionConfig())
    rows["cohort"] = FN.cohort_of(rows, folds)
    series = eye_series(tab["visits"])
    art = json.loads((d / "results" / "calibration_artifacts.json").read_text("utf-8"))
    art = art["progression"] | {"model": model}
    rate_cfg = FN.PM.RateGRUConfig
    monkeypatch.setattr(FN.PM, "RateGRUConfig",
                        lambda: rate_cfg(train=TrainConfig(max_epochs=2)))  # fmt: skip
    out = FN.progression_final(rows, (rows["cohort"] == "dev").to_numpy(), series, tab["eyes"], art)
    assert len(out) == (rows["cohort"] != "dev").sum() and (out["sd"] > 0).all()
    if model == "last_value":
        assert (out["pred"] == out["last_value"]).all()
    assert (out["half_0.9"] > out["half_0.5"]).all()


def test_final_onset_supports_the_gru(built, monkeypatch):
    from glaucoma_outlook.baselines.run import _load
    from glaucoma_outlook.cohort.splits import load_splits, split_of
    from glaucoma_outlook.models.sequences import eye_series

    d, _ = built
    tab = _load(d)
    feats = BO.features(tab["onset_landmarks"], tab["visits"], tab["visit_labels"], tab["eyes"])
    feats["cohort"] = FN.cohort_of(feats, split_of(load_splits(d)))
    art = json.loads((d / "results" / "calibration_artifacts.json").read_text("utf-8"))["onset"]
    art = {k: v | {"model": "gru"} for k, v in art.items()}
    gru_cfg = FN.OG.OnsetGRUConfig
    monkeypatch.setattr(FN.OG, "OnsetGRUConfig",
                        lambda: gru_cfg(train=TrainConfig(max_epochs=2)))  # fmt: skip
    dev, tgt = feats[feats["cohort"] == "dev"], feats[feats["cohort"] != "dev"]
    out = FN.onset_final(dev, tgt, art, eye_series(tab["visits"]), BO.OnsetConfig(rsf_trees=10))
    assert out["raw_2y"].between(0, 1).all() and (out["raw_3y"] >= out["raw_2y"] - 1e-9).all()
    assert {"logistic_2y", "anchor_mtd_3y", "flag_2y"} <= set(out.columns)
