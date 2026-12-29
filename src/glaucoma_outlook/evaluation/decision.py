"""Decision curve analysis (Vickers & Elkin 2006) for the onset risk.

Net benefit at threshold probability pt, for "act (e.g. see the eye sooner) if risk >= pt":
    NB(pt) = TP/n - FP/n * pt / (1 - pt).
References: act on every eye ("treat all": prevalence - (1 - prevalence) * pt / (1 - pt)) and on
none (NB = 0). A model is useful at pt only if its NB beats both. Rows are landmark rows with a
known label at the horizon (censored rows are left out, as everywhere else). Uncertainty comes
from the patient-cluster bootstrap. Fixed rules (the shipped flag) get one NB per threshold too.

Added on 27 Nov 2026, after the held-back cohorts were first scored; it only re-reads existing
predictions and changes nothing shipped.
"""

from __future__ import annotations

import numpy as np

from glaucoma_outlook.models.compare import cluster_bootstrap

THRESHOLDS = tuple(round(0.01 * k, 2) for k in range(1, 41))  # 1 % .. 40 %
REPORT_AT = (0.05, 0.10, 0.20)


def net_benefit(y: np.ndarray, act: np.ndarray, pt: float) -> float:
    y, act = np.asarray(y, bool), np.asarray(act, bool)
    n = len(y)
    if n == 0:
        return float("nan")
    tp, fp = (act & y).sum(), (act & ~y).sum()
    return float(tp / n - fp / n * pt / (1 - pt))


def treat_all(y: np.ndarray, pt: float) -> float:
    return net_benefit(y, np.ones(len(y), bool), pt)


def curve(y: np.ndarray, p: np.ndarray, thresholds=THRESHOLDS) -> list[float]:
    p = np.asarray(p, float)
    return [net_benefit(y, p >= pt, pt) for pt in thresholds]


def useful_ranges(nb: list[float], ref: list[float], thresholds=THRESHOLDS) -> list[list[float]]:
    """Contiguous threshold ranges where the model's NB is above max(treat all, treat none)."""
    out, start, prev = [], None, None
    for t, a, b in zip(thresholds, nb, ref, strict=True):
        if a > max(b, 0.0) + 1e-12:
            start = t if start is None else start
            prev = t
        elif start is not None:
            out.append([start, prev])
            start = None
    if start is not None:
        out.append([start, prev])
    return out


def decision_curves(
    y: np.ndarray,
    models: dict[str, np.ndarray],
    groups: np.ndarray,
    rules: dict[str, np.ndarray] | None = None,
    *,
    thresholds=THRESHOLDS,
    report_at=REPORT_AT,
    n_boot: int = 1000,
) -> dict:
    """Curves for each model (probabilities) and fixed rule (boolean act), plus bootstrap CIs at
    `report_at` of NB and of NB minus the better default (treat all / treat none)."""
    y = np.asarray(y, bool)
    rules = rules or {}
    ref = [treat_all(y, t) for t in thresholds]
    nb = {m: curve(y, p, thresholds) for m, p in models.items()}
    nb |= {r: [net_benefit(y, a, t) for t in thresholds] for r, a in rules.items()}
    at = {}
    for pt in report_at:
        row = {"treat_all": round(treat_all(y, pt), 4)}
        for name in nb:
            act = (
                np.asarray(models[name], float) >= pt if name in models else np.asarray(rules[name])
            )

            def stat(i, act=act, pt=pt):
                return net_benefit(y[i], act[i], pt)

            def gain(i, act=act, pt=pt):
                return net_benefit(y[i], act[i], pt) - max(treat_all(y[i], pt), 0.0)

            row[name] = {
                "net_benefit": cluster_bootstrap(groups, stat, n_boot=n_boot),
                "vs_best_default": cluster_bootstrap(groups, gain, n_boot=n_boot),
            }
        at[f"{pt:g}"] = row
    return {
        "rows": len(y),
        "prevalence": round(float(y.mean()), 4) if len(y) else None,
        "thresholds": list(thresholds),
        "net_benefit": {"treat_all": [round(v, 5) for v in ref]}
        | {k: [round(v, 5) for v in c] for k, c in nb.items()},
        "useful_ranges": {k: useful_ranges(c, ref, thresholds) for k, c in nb.items()},
        "at": at,
    }
