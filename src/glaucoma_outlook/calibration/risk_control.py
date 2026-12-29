"""Conformal risk control (Angelopoulos et al. 2023) for the at-risk "flag" (2 / 3 yr only, E4).

Flag an eye if its score >= tau. On a calibration set with n known converters, take the
largest tau whose empirical miss rate (FNR) is <= ((n + 1) * alpha - 1) / n. Then, for a new
exchangeable eye, E[FNR] <= alpha. The guarantee is marginal (in expectation over all eyes),
not per subgroup: subgroup FNRs are reported, never promised. Ported from the legacy
`conformal_risk.py` ('crc' method).
"""

from __future__ import annotations

import numpy as np

from glaucoma_outlook.baselines import metrics as M


def crc_threshold(score: np.ndarray, y: np.ndarray, alpha: float = 0.10) -> dict:
    """Threshold from labelled calibration rows. tau = 0 means 'flag everyone'."""
    pos = np.sort(np.asarray(score, dtype=float)[np.asarray(y, dtype=bool)])
    n = len(pos)
    budget = ((n + 1) * alpha - 1) / n if n else -1.0
    tau = 0.0
    for cand in pos:  # increasing tau -> increasing empirical FNR
        if np.mean(pos < cand) <= budget:
            tau = float(cand)
        else:
            break
    return {"tau": tau, "alpha": alpha, "n_pos_cal": n, "fnr_budget": round(float(budget), 4),
            "flag_all": tau == 0.0}  # fmt: skip


def evaluate(score: np.ndarray, y: np.ndarray, tau: float) -> dict:
    flag = np.asarray(score, dtype=float) >= tau
    d = M.decision(y, flag)
    fnr = None if d["sensitivity"] is None else round(1 - d["sensitivity"], 4)
    return d | {"fnr": fnr, "flag_rate": round(float(flag.mean()), 4) if len(flag) else None}
