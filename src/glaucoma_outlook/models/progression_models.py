"""Progression models for the MTD forecast rows of `baselines.progression.forecast_rows`.

- **Rate GRU:** pred(dt) = last mtd + c + r * dt from the visit sequence up to the anchor plus
  static features; trained with a Laplace NLL (its median is the MAE-optimal forecast) so the
  scale b(dt) can feed the M6 bands.
- **Linear mixed model:** mtd ~ time with a random intercept and slope per eye, fitted on the
  training eyes. A new eye's line is the empirical-Bayes (BLUP) estimate from its own tests up
  to the anchor: a linear trend shrunk towards the population, so short histories can't run away.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel

from glaucoma_outlook.baselines.trend import ols
from glaucoma_outlook.models.nets import RateNet, TrainConfig, train
from glaucoma_outlook.models.onset_gru import val_split
from glaucoma_outlook.models.sequences import N_STEP, EyeSeries, Standardiser, encode

STATIC = ["age", "sex_M", "sex_F", "sex_unknown", "eye_L", "n_tests", "years_followed",
          "mtd", "mtd_mean3", "mtd_slope"]  # fmt: skip


class RateGRUConfig(BaseModel, frozen=True):
    max_len: int = 10
    train: TrainConfig = TrainConfig()


def static_features(
    rows: pd.DataFrame, series: dict[str, EyeSeries], eyes: pd.DataFrame
) -> pd.DataFrame:
    """STATIC per forecast row, from tests 0..anchor (computed once per eye-anchor)."""
    meta = eyes.set_index("eye_id")
    keys = rows[["eye_id", "anchor_visit"]].drop_duplicates()
    out = []
    for e, a in keys.itertuples(index=False):
        s, m = series[e], meta.loc[e]
        t, y = s.t[: a + 1], s.mtd[: a + 1]
        out.append(
            {
                "eye_id": e, "anchor_visit": a, "age": s.age[a],
                "sex_M": m["sex"] == "M", "sex_F": m["sex"] == "F",
                "sex_unknown": m["sex"] == "unknown", "eye_L": m["eye"] == "L",
                "n_tests": a + 1, "years_followed": t[-1], "mtd": y[-1],
                "mtd_mean3": y[-3:].mean(), "mtd_slope": float(ols(t, y)[0]),
            }
        )  # fmt: skip
    f = pd.DataFrame(out)
    f[STATIC] = f[STATIC].astype(float)
    return rows[["eye_id", "anchor_visit"]].merge(f, on=["eye_id", "anchor_visit"], how="left")


def laplace_nll(model, x, lengths, static, dt, last, y) -> torch.Tensor:
    pred, log_b = model(x, lengths, static, dt, last)
    return ((y - pred).abs() * torch.exp(-log_b) + log_b).mean()


def _tensors(rows, static, series, std, cfg, with_target=True):
    x, lengths = encode(series, rows["eye_id"].to_numpy(), rows["anchor_visit"].to_numpy(),
                        cfg.max_len)  # fmt: skip
    f = lambda c: torch.tensor(rows[c].to_numpy(), dtype=torch.float32)  # noqa: E731
    out = [torch.from_numpy(x), torch.from_numpy(lengths), torch.from_numpy(std(static[STATIC])),
           f("horizon"), f("last_value")]  # fmt: skip
    if with_target:
        out.append(f("truth"))
    return tuple(out)


def fit_rate_gru(rows, static, series, cfg: RateGRUConfig, *, early_stop=True):
    """rows / static: aligned forecast rows and their STATIC table. Returns (model, std, hist)."""
    torch.manual_seed(cfg.train.seed)
    rows, static = rows.reset_index(drop=True), static.reset_index(drop=True)
    is_val = val_split(rows, cfg.train.val_frac, cfg.train.seed) if early_stop else None
    keep = np.ones(len(rows), bool) if is_val is None else ~is_val
    std = Standardiser().fit(static.loc[keep, STATIC].to_numpy(float))
    model = RateNet(N_STEP, len(STATIC), cfg.train)
    tr = _tensors(rows[keep], static[keep], series, std, cfg)
    val = None if is_val is None else _tensors(rows[is_val], static[is_val], series, std, cfg)
    model, hist = train(model, laplace_nll, tr, val, cfg.train)
    return model, std, hist


def predict_rate_gru(model, std, rows, static, series, cfg) -> tuple[np.ndarray, np.ndarray]:
    """(forecast, Laplace scale b) per row."""
    t = _tensors(rows, static, series, std, cfg, with_target=False)
    with torch.no_grad():
        pred, log_b = model(*t)
    return pred.numpy().astype(float), torch.exp(log_b).numpy().astype(float)


# ------------------------------------------------------------------------------ LMM
class LinearMixedModel:
    """mtd_ij = (b0 + u0_i) + (b1 + u1_i) t_ij + e_ij, u ~ N(0, G), e ~ N(0, s2)."""

    def fit(self, series: dict[str, EyeSeries], eye_ids) -> LinearMixedModel:
        from statsmodels.regression.mixed_linear_model import MixedLM

        t = np.concatenate([series[e].t for e in eye_ids])
        y = np.concatenate([series[e].mtd for e in eye_ids])
        g = np.concatenate([[k] * len(series[e].t) for k, e in enumerate(eye_ids)])
        z = np.c_[np.ones_like(t), t]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # convergence chatter; the fit is checked below
            res = MixedLM(y, z, groups=g, exog_re=z).fit(reml=True, method="lbfgs")
        self.beta = np.asarray(res.fe_params, float)
        self.G = np.asarray(res.cov_re, float)
        self.s2 = float(res.scale)
        if not (np.all(np.isfinite(self.G)) and self.s2 > 0):
            raise RuntimeError("mixed model fit failed")
        self.G_inv = np.linalg.pinv(self.G)
        return self

    def to_dict(self) -> dict:
        return {"beta": self.beta.tolist(), "G": self.G.tolist(), "s2": self.s2}

    @classmethod
    def from_dict(cls, d: dict) -> LinearMixedModel:
        m = cls()
        m.beta, m.G, m.s2 = np.asarray(d["beta"], float), np.asarray(d["G"], float), float(d["s2"])
        m.G_inv = np.linalg.pinv(m.G)
        return m

    def eye_posterior(self, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and covariance of one eye's (intercept, slope) given its tests."""
        z = np.c_[np.ones_like(t), t]
        a = z.T @ z / self.s2 + self.G_inv
        u = np.linalg.solve(a, z.T @ (y - z @ self.beta) / self.s2)
        return self.beta + u, np.linalg.inv(a)

    def eye_line(self, t: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.eye_posterior(t, y)[0]

    def predict_full(self, rows: pd.DataFrame, series: dict[str, EyeSeries]) -> pd.DataFrame:
        """Per row: forecast, predictive SD (line uncertainty + test noise) and the eye's slope."""
        out = np.empty((len(rows), 3))
        tv = rows["target_visit"].to_numpy()
        for (e, a), idx in rows.groupby(["eye_id", "anchor_visit"]).indices.items():
            s = series[e]
            mean, cov = self.eye_posterior(s.t[: a + 1], s.mtd[: a + 1])
            x = np.c_[np.ones(len(idx)), s.t[tv[idx]]]
            out[idx, 0] = x @ mean
            out[idx, 1] = np.sqrt(np.einsum("ij,jk,ik->i", x, cov, x) + self.s2)
            out[idx, 2] = mean[1]
        return pd.DataFrame(out, columns=["pred", "sd", "slope"], index=rows.index)

    def predict(self, rows: pd.DataFrame, series: dict[str, EyeSeries]) -> np.ndarray:
        return self.predict_full(rows, series)["pred"].to_numpy()
