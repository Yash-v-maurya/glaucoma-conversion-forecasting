"""M8 on the real data: the engine reproduces every held-back M7 prediction and keeps the
monotonicity property on real eyes. Opt-in: `uv run pytest -m network` (several minutes)."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from glaucoma_outlook.cli import app
from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset
from glaucoma_outlook.engine import EyeHistory, load
from glaucoma_outlook.engine import build as EB
from glaucoma_outlook.engine import outlook as O
from tests.engine.test_build import eye_of
from tests.engine.test_outlook import assert_not_better

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    d = tmp_path_factory.mktemp("real")
    F.fetch(get_dataset("uwhvf"), d)
    F.fetch(get_dataset("rotterdam"), d, accept_licence=True)
    res = CliRunner().invoke(app, ["reproduce", "--data-dir", str(d), "--skip-tuning"])
    assert res.exit_code == 0, res.output
    EB.build(d)
    return d, load(d)


def test_engine_reproduces_held_back_onset_scores(real):
    d, eng = real
    visits = pd.read_parquet(d / "processed" / "visits.parquet")
    sex = pd.read_parquet(d / "processed" / "eyes.parquet").set_index("eye_id")["sex"]
    ev = pd.read_parquet(d / "results" / "eval_onset.parquet")
    worst, refused = 0.0, 0
    for _, r in ev.iterrows():
        h = EyeHistory.model_validate(
            eye_of(visits, r["eye_id"], int(r["anchor_visit"]), sex[r["eye_id"]])
        )
        p, why = O.prepare(h)
        if why:  # only under-18s fall outside the engine's scope
            assert all("18-90" in w for w in why) and r["age"] < 18
            refused += 1
            continue
        raw, _ = eng.onset_scores(p, O.field_loss(p.full), h.sex, h.eye)
        worst = max(worst, abs(raw["2y"] - r["raw_2y"]), abs(raw["3y"] - r["raw_3y"]))
    assert worst < 1e-9 and len(ev) > 800 and refused <= 5


def test_engine_reproduces_held_back_trend_lines(real):
    d, eng = real
    from glaucoma_outlook.models.sequences import eye_series

    ep = pd.read_parquet(d / "results" / "eval_progression.parquet")
    series = eye_series(pd.read_parquet(d / "processed" / "visits.parquet"), set(ep["eye_id"]))
    diff = []
    for (e, a), g in ep.groupby(["eye_id", "anchor_visit"]):
        s = series[e]
        mean, _ = eng.lmm.eye_posterior(s.t[: a + 1], s.mtd[: a + 1])
        diff.append(np.abs(mean[0] + mean[1] * s.t[g["target_visit"]] - g["pred"]).max())
    assert max(diff) < 1e-9


def test_uniform_worsening_on_real_eyes(real):
    d, eng = real
    visits = pd.read_parquet(d / "processed" / "visits.parquet")
    eyes = pd.read_parquet(d / "processed" / "eyes.parquet")
    test_eyes = eyes[eyes["dataset"] == "rotterdam"].sample(60, random_state=0)
    seen = set()
    for _, e in test_eyes.iterrows():
        n = int(visits["eye_id"].eq(e["eye_id"]).sum())
        for upto in sorted({2, n // 2, n - 1}):
            h = eye_of(visits, e["eye_id"], upto, e["sex"])
            a = eng.predict(h)
            if a.status != "ok":
                continue
            seen.add(a.pathway)
            for steps in (1, 4):
                worse = h | {
                    "visits": [
                        v | {"td": [None if x is None else x - O.STEP * steps for x in v["td"]]}
                        for v in h["visits"]
                    ]
                }
                assert_not_better(a, eng.predict(worse), uniform=True)  # fmt: skip
    assert seen == {"at_risk", "needs_confirmation", "field_loss"}
