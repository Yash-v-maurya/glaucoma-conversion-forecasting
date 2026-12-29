"""Build and load the outlook engine (`data/models/engine_v1/`).

The build fits the selected models exactly as M7 did: the random survival forest on every UWHVF
development onset row, and the mixed model on every development progression eye. It then
stores them with the M6 flag thresholds and Mondrian bands. The locked test set and Rotterdam
are never used.

Tier cutoffs per horizon:
* low: score below the M6 flag threshold τ (not flagged);
* raised: from τ up to the 90th percentile of development out-of-fold scores;
* high: from that percentile up.
The development observed rate per tier is stored for the model card only. The engine never
shows it as a chance.

`load` checks every file's SHA-256 against the manifest before unpickling the forest. It also
refuses a forest pickled under other scikit-learn / scikit-survival versions.

Demo eyes (`demo_eyes.json`, for the UI) come **only from the locked UWHVF test set** (E6), one
per pathway and tier or stage, labelled without any dataset id: "Eye A" ... "Eye G" in the order
of DEMO_KINDS (A-C at risk low / raised / high, D needs confirmation, E-G field loss early /
moderate / advanced), so the UI does not give the result away before an eye is chosen.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from sksurv.util import Surv

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.baselines import progression as BP
from glaucoma_outlook.baselines.run import _load
from glaucoma_outlook.calibration.conformal import MondrianBands
from glaucoma_outlook.cohort.cohorts import hcol, processed_dir
from glaucoma_outlook.cohort.criterion import PRESETS
from glaucoma_outlook.cohort.splits import SPLIT_DATASET, load_splits, split_of
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.data.schema import TD_COLS
from glaucoma_outlook.engine.outlook import AFFINE, Engine, native_order, tier_of
from glaucoma_outlook.evaluation.final import cohort_of
from glaucoma_outlook.models.progression_models import LinearMixedModel
from glaucoma_outlook.models.sequences import eye_series

NAME = "engine_v1"
PICKLED = ("scikit-learn", "scikit-survival")
FILES = ("engine.json", "rsf.joblib")
DEMO_FILE = "demo_eyes.json"
DEMO_KINDS = (
    ("at_risk", "low"), ("at_risk", "raised"), ("at_risk", "high"), ("needs_confirmation", None),
    ("field_loss", "early"), ("field_loss", "moderate"), ("field_loss", "advanced"),
)  # fmt: skip


class BuildConfig(BaseModel, frozen=True):
    onset: BO.OnsetConfig = BO.OnsetConfig()
    progression: BP.ProgressionConfig = BP.ProgressionConfig()
    high_quantile: float = 0.9


def engine_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "models" / NAME


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path, hint: str) -> dict:
    if not path.exists():
        raise DataError(f"missing {path.name}; {hint}")
    return json.loads(path.read_text(encoding="utf-8"))


def guard_limits(rsf) -> dict[str, float]:
    """Largest split threshold per AFFINE feature over all trees (features never split are left
    out): above it, raising that feature no longer changes any tree."""
    out: dict[str, float] = {}
    for f in AFFINE:
        k = BO.FEATURES.index(f)
        thr = [t.tree_.threshold[t.tree_.feature == k] for t in rsf.estimators_]
        thr = np.concatenate(thr)
        if thr.size:
            out[f] = float(thr.max())
    return out


def tier_table(dev: pd.DataFrame, oof: pd.DataFrame, artefacts: dict, q: float) -> dict:
    """Cutoffs per horizon from out-of-fold forest scores, and the development rate per tier."""
    cols = ["eye_id", "anchor_visit", *(f"rsf_{k}" for k in artefacts)]
    d = dev.merge(oof[cols], on=["eye_id", "anchor_visit"], validate="1:1")
    if len(d) != len(dev):
        raise DataError("out-of-fold scores do not cover every development row")
    out = {}
    for key, art in artefacts.items():
        h = float(key.rstrip("y"))
        s = d[f"rsf_{key}"].to_numpy()
        tau = float(art["flag"]["tau"])
        high = max(tau, float(np.quantile(s, q)))
        known = d[hcol("m", h)].to_numpy() == 1
        y = d[hcol("y", h)].to_numpy()
        tiers = np.array([tier_of(v, tau, high) for v in s])
        obs = {
            t: {"rows": int((known & (tiers == t)).sum()),
                "converters": int((known & (tiers == t) & (y == 1)).sum())}
            for t in ("low", "raised", "high")
        }  # fmt: skip
        out[key] = {"tau": tau, "high": high, "high_quantile": q, "development": obs}
    return out


def build(data_dir: Path, cfg: BuildConfig | None = None) -> dict:
    """Fit and save the engine; returns the manifest."""
    cfg = cfg or BuildConfig()
    t0 = time.perf_counter()
    res = Path(data_dir) / "results"
    art = _read_json(res / "calibration_artifacts.json", "run `outlook reproduce` first")
    tab = _load(data_dir)
    splits = load_splits(data_dir, tab["eyes"])
    if art["splits_sha256"] != splits["sha256"]:
        raise DataError("calibration artefacts were made with a different split file")
    models = {a["model"] for a in art["onset"].values()} | {art["progression"]["model"]}
    if models != {"rsf", "lmm"}:
        raise DataError(f"the engine ships the RSF and the LMM; M6 artefacts name {models}")
    if not (res / "oof_onset.parquet").exists():
        raise DataError("missing oof_onset.parquet; run `outlook models run` first")
    folds = split_of(splits)
    report = processed_dir(data_dir) / "cohort_report.json"
    criterion = _read_json(report, "run `outlook cohort build`")["config"]["criterion"]

    feats = BO.features(tab["onset_landmarks"], tab["visits"], tab["visit_labels"], tab["eyes"])
    dev = feats[cohort_of(feats, folds) == "dev"].reset_index(drop=True)
    x = dev[BO.FEATURES].to_numpy(float)
    median = np.nanmedian(x, axis=0)
    rsf = BO.make_rsf(cfg.onset).fit(
        np.where(np.isnan(x), median, x),
        Surv.from_arrays(event=dev["event"].to_numpy(bool), time=dev["time"].to_numpy()),
    )
    tiers = tier_table(dev, pd.read_parquet(res / "oof_onset.parquet"), art["onset"],
                       cfg.high_quantile)  # fmt: skip

    rows = BP.forecast_rows(tab["visits"], tab["eyes"], cfg.progression)
    dev_eyes = sorted(rows.loc[cohort_of(rows, folds) == "dev", "eye_id"].unique())
    lmm = LinearMixedModel().fit(eye_series(tab["visits"], set(dev_eyes)), dev_eyes)

    out = engine_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(rsf, out / "rsf.joblib", compress=3)
    spec = {
        "name": NAME,
        "criterion": criterion,
        "features": BO.FEATURES,
        "median": median.tolist(),
        "onset": tiers,
        "guard_max": guard_limits(rsf),
        "lmm": lmm.to_dict(),
        "bands": art["progression"]["bands"],
        "training": {
            "onset_rows": len(dev), "onset_eyes": int(dev["eye_id"].nunique()),
            "progression_eyes": len(dev_eyes), "rsf_trees": cfg.onset.rsf_trees,
        },
    }  # fmt: skip
    (out / "engine.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    manifest = {
        "name": NAME,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "splits_sha256": splits["sha256"],
        "packages": {p: version(p) for p in ("glaucoma-outlook", *PICKLED)},
        "files": {f: _sha(out / f) for f in FILES},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    demos = demo_eyes(tab["visits"], tab["eyes"], folds, load(out))
    (out / DEMO_FILE).write_text(json.dumps(demos, indent=1), encoding="utf-8")
    return manifest


def history_of(g: pd.DataFrame, eye: str, sex: str) -> dict:
    """EyeHistory dict from one eye's harmonised visits (canonical layout -> printed order)."""
    td = g[TD_COLS].to_numpy(float)[:, native_order(eye)]
    t = g["time_years"].to_numpy(float)
    visits = [
        {"years": round(float(t[i]), 3),
         "age": None if pd.isna(a) else round(float(a), 2),
         "td": [None if np.isnan(x) else float(x) for x in td[i]]}
        for i, a in enumerate(g["age_years"])
    ]  # fmt: skip
    return {"eye": eye, "sex": sex, "pattern": "24-2", "visits": visits}


def demo_eyes(visits: pd.DataFrame, eyes: pd.DataFrame, folds: dict, engine: Engine) -> list:
    """One locked-test-set eye per DEMO_KINDS entry (fewer if a kind is absent)."""
    test = eyes[(eyes["dataset"] == SPLIT_DATASET) & (eyes["patient_id"].map(folds) == "test")]
    n_tests = visits.groupby("eye_id").size()
    order = sorted(
        test["eye_id"],  # eyes with >= 6 tests first, then a stable shuffle
        key=lambda e: (n_tests.get(e, 0) < 6, hashlib.sha256(e.encode()).hexdigest()),
    )
    meta = test.set_index("eye_id")
    by_eye = dict(tuple(visits[visits["eye_id"].isin(order)].sort_values("visit")
                        .groupby("eye_id")))  # fmt: skip
    found: dict = {}
    for eye_id in order:
        h = history_of(by_eye[eye_id], meta.loc[eye_id, "eye"], meta.loc[eye_id, "sex"])
        r = engine.predict(h)
        if r.status != "ok":
            continue
        if r.pathway == "at_risk":
            sub = max((t.tier for t in r.at_risk.tiers), key=["low", "raised", "high"].index)
        else:
            sub = r.progression.stage if r.progression else None
        key = (r.pathway, sub)
        if key in DEMO_KINDS and key not in found:
            found[key] = (eye_id, h)
        if len(found) == len(DEMO_KINDS):
            break
    out = []
    for k, key in enumerate(k for k in DEMO_KINDS if k in found):
        what = key[0].replace("_", " ") + (f" ({key[1]})" if key[1] else "")
        # Neutral label for the audience ("Eye A"); `kind` (the engine's own answer at build
        # time) is kept for the presenter, the CLI and the tests, and is not shown in the UI.
        out.append({"label": f"Eye {chr(ord('A') + k)}", "kind": what,
                    "source": "UWHVF locked test set",
                    "patient_sha256": hashlib.sha256(
                        meta.loc[found[key][0], "patient_id"].encode()).hexdigest(),
                    "eye": found[key][1]})  # fmt: skip
    return out


def load_demos(path: Path) -> list[dict]:
    path = Path(path)
    if not (path / "manifest.json").exists():
        path = engine_dir(path)
    f = path / DEMO_FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def load(path: Path) -> Engine:
    """Load an engine directory (or a data directory holding models/engine_v1)."""
    path = Path(path)
    if not (path / "manifest.json").exists():
        path = engine_dir(path)
    manifest = _read_json(path / "manifest.json", "run `outlook engine build` first")
    for f in FILES:
        if not (path / f).exists() or _sha(path / f) != manifest["files"][f]:
            raise DataError(f"{f} does not match the engine manifest; rebuild the engine")
    for p in PICKLED:
        if manifest["packages"][p] != version(p):
            raise DataError(
                f"engine built with {p} {manifest['packages'][p]}, installed {version(p)}; "
                "rebuild with `outlook engine build`"
            )
    spec = json.loads((path / "engine.json").read_text(encoding="utf-8"))
    if spec["features"] != BO.FEATURES:
        raise DataError("engine feature list differs from this code; rebuild the engine")
    return Engine(
        rsf=joblib.load(path / "rsf.joblib"),
        median=np.array(spec["median"]),
        onset={k: {"tau": v["tau"], "high": v["high"]} for k, v in spec["onset"].items()},
        lmm=LinearMixedModel.from_dict(spec["lmm"]),
        bands=MondrianBands.from_dict(spec["bands"]),
        guard_max=spec["guard_max"],
        version=f"{NAME} {manifest['files']['engine.json'][:12]}",
        criterion=PRESETS[spec["criterion"]],
    )
