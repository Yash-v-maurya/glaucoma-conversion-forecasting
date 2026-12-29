"""SHAP explanations of the shipped onset model (`outlook evaluate explain`).

The random survival forest's risk by horizon H is 1 - S(H), and the forest's S is the mean of
its trees' Kaplan-Meier leaf curves. So risk(H) is itself a tree ensemble: each leaf holds
(1 - S_leaf(H)) / n_trees. We hand that ensemble to shap's exact TreeExplainer with an
interventional background of development rows (Lundberg et al. 2020). The explanation is of the
raw forest (before Platt calibration and the monotone guard of the engine); every row is
checked for additivity (base + sum of SHAP values = the forest's risk).

Reported per cohort (development rows in-sample, the locked UWHVF test set, Rotterdam) and
horizon: mean |SHAP| per feature (global importance), mean SHAP per feature (how much each
feature moves the cohort's average risk away from the background average; this decomposes the
lower risk seen in Rotterdam) and the Spearman correlation of feature value with SHAP value
(direction).

Added on 27 Nov 2026, after the held-back cohorts were first scored. It explains the shipped
model and changes nothing.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from scipy.stats import spearmanr

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.baselines.run import _load
from glaucoma_outlook.cohort.splits import load_splits, split_of
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.evaluation import final as FN

LABELS = {
    "age": "Age", "sex_M": "Sex: male", "sex_F": "Sex: female", "sex_unknown": "Sex: unknown",
    "eye_L": "Left eye", "n_tests": "Number of tests", "years_followed": "Years followed",
    "mtd": "Mean TD (latest)", "mtd_mean": "Mean TD (average)", "mtd_slope": "Mean TD slope",
    "td_sd": "TD spread (SD)", "td_min": "Worst TD point", "n_td_le_minus5": "Points <= -5 dB",
    "sup_mean": "Superior hemifield TD", "inf_mean": "Inferior hemifield TD",
    "hemi_diff": "Hemifield difference", "n_prior_loss_tests": "Earlier unconfirmed loss tests",
}  # fmt: skip


class ExplainConfig(BaseModel, frozen=True):
    baselines: BO.OnsetConfig = BO.OnsetConfig()
    n_background: int = 100  # shap's TreeExplainer uses at most 100
    seed: int = 20261117
    tolerance: float = 1e-6  # additivity check


def float32_floor(thr: np.ndarray) -> np.ndarray:
    """Largest float32 <= each threshold. sklearn sends float32 x left iff x <= thr (float64);
    shap compares in float32. With this threshold both rules agree for every float32 x."""
    t32 = thr.astype(np.float32)
    over = t32.astype(np.float64) > thr
    t32[over] = np.nextafter(t32[over], np.float32(-np.inf))
    return t32.astype(np.float64)


def risk_trees(rsf, horizons) -> dict[float, dict]:
    """shap TreeExplainer model dicts whose output is the forest's risk 1 - S(H)."""
    times, n = rsf.unique_times_, len(rsf.estimators_)
    out = {}
    for h in horizons:
        k = int(np.searchsorted(times, h, side="right") - 1)
        trees = []
        for est in rsf.estimators_:
            t = est.tree_
            surv = t.value[:, k, 1] if k >= 0 else np.ones(t.node_count)
            leaf = t.children_left < 0
            trees.append({
                "children_left": np.where(leaf, -1, t.children_left).astype(np.int32),
                "children_right": np.where(leaf, -1, t.children_right).astype(np.int32),
                "children_default": np.where(leaf, -1, t.children_left).astype(np.int32),
                "features": np.where(leaf, -2, t.feature).astype(np.int32),
                "thresholds": float32_floor(t.threshold),
                "values": ((1.0 - surv) / n).astype(np.float64).reshape(-1, 1),
                "node_sample_weight": t.weighted_n_node_samples.astype(np.float64),
            })  # fmt: skip
        # sklearn trees compare features as float32; so must the explainer
        out[h] = {"trees": trees, "base_offset": 0.0, "tree_output": "raw_value",
                  "input_dtype": np.float32, "internal_dtype": np.float64}  # fmt: skip
    return out


def shap_values(rsf, x: np.ndarray, background: np.ndarray, horizons, tol: float) -> dict:
    """{h: (base, values (n, n_features), forest risk (n,))}, additivity checked."""
    import shap

    fns = rsf.predict_survival_function(x)
    out = {}
    for h, model in risk_trees(rsf, horizons).items():
        ex = shap.TreeExplainer(
            model, data=background.astype(np.float32), feature_perturbation="interventional"
        )
        vals = np.asarray(ex.shap_values(x.astype(np.float32), check_additivity=False), float)
        vals = vals.reshape(len(x), -1)
        base = float(np.ravel(ex.expected_value)[0])
        risk = 1.0 - BO._surv_at(fns, h)
        gap = np.abs(base + vals.sum(axis=1) - risk).max() if len(x) else 0.0
        if gap > tol:
            raise AssertionError(f"SHAP additivity off by {gap:.2e} at {h:g} yr")
        out[h] = (base, vals, risk)
    return out


def summarise(vals: np.ndarray, x: np.ndarray, base: float, risk: np.ndarray) -> dict:
    absm, mean = np.abs(vals).mean(axis=0), vals.mean(axis=0)
    order = np.argsort(-absm)
    feats = []
    for j in order:
        rho = (
            spearmanr(x[:, j], vals[:, j]).statistic
            if np.ptp(x[:, j]) > 0 and np.ptp(vals[:, j]) > 0
            else np.nan
        )
        feats.append({
            "feature": BO.FEATURES[j], "label": LABELS[BO.FEATURES[j]],
            "mean_value": round(float(x[:, j].mean()), 4),
            "mean_abs_shap": round(float(absm[j]), 5), "mean_shap": round(float(mean[j]), 5),
            "spearman_value_vs_shap": None if not np.isfinite(rho) else round(float(rho), 3),
        })  # fmt: skip
    return {
        "rows": len(x),
        "background_risk": round(base, 5),
        "mean_risk": round(float(risk.mean()), 5),
        "features": feats,
    }


def run(data_dir: Path, cfg: ExplainConfig | None = None) -> dict:
    cfg = cfg or ExplainConfig()
    t0 = time.perf_counter()
    res = Path(data_dir) / "results"
    art_path = res / "calibration_artifacts.json"
    if not art_path.exists():
        raise DataError(f"{art_path} not found; run the earlier steps (`outlook reproduce`)")
    art = json.loads(art_path.read_text("utf-8"))
    tab = _load(data_dir)
    splits = load_splits(data_dir, tab["eyes"])
    if art["splits_sha256"] != splits["sha256"]:
        raise DataError("results were made with a different split file; rerun `outlook reproduce`")
    shipped = {a["model"] for a in art["onset"].values()}
    if shipped != {"rsf"}:
        raise DataError(f"SHAP here explains the RSF; the shipped onset model is {shipped}")
    folds = split_of(splits)
    hs = cfg.baselines.horizons

    feats = BO.features(tab["onset_landmarks"], tab["visits"], tab["visit_labels"], tab["eyes"])
    feats["cohort"] = FN.cohort_of(feats, folds)
    feats = feats[feats["cohort"].isin(("dev", *FN.COHORTS))].reset_index(drop=True)
    dev = feats[feats["cohort"] == "dev"]
    rsf, med = BO.fit_rsf(dev, cfg.baselines)
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(len(dev), min(cfg.n_background, len(dev)), replace=False)
    background = BO.design(dev.iloc[np.sort(pick)], med)
    x = BO.design(feats, med)
    sv = shap_values(rsf, x, background, hs, cfg.tolerance)

    table = feats[["dataset", "patient_id", "eye_id", "anchor_visit", "cohort"]].copy()
    cohorts: dict = {}
    for h, (base, vals, risk) in sv.items():
        key = f"{h:g}y"
        table[f"risk_{key}"] = risk
        for j, f in enumerate(BO.FEATURES):
            table[f"shap_{f}_{key}"] = vals[:, j]
        for c in ("dev", *FN.COHORTS):
            m = (feats["cohort"] == c).to_numpy()
            if m.any():
                cohorts.setdefault(c, {})[key] = summarise(vals[m], x[m], base, risk[m])

    report = {
        "note": "Added on 27 Nov 2026, after the held-back cohorts were first scored. Exact "
        "interventional TreeSHAP of the shipped random survival forest's risk 1 - S(H) (raw, "
        "before calibration and the engine's monotone guard), fitted on all development rows. "
        "dev rows are explained in-sample.",
        "splits_sha256": splits["sha256"],
        "versions": {p: version(p) for p in ("shap", "scikit-survival", "glaucoma-outlook")},
        "config": cfg.model_dump(mode="json"),
        "background_rows": len(background),
        "additivity_tolerance": cfg.tolerance,
        "cohorts": cohorts,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (res / "shap_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table.to_parquet(res / "shap_values.parquet", index=False)
    return report
