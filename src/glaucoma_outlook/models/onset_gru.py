"""Onset model: discrete-time survival GRU.

Follow-up after the anchor is cut into intervals of `interval` years up to `max_time`. The net
outputs one hazard h_k per interval. Likelihood per row:
- onset in interval k: prod_{j<k} (1 - h_j) * h_k;
- censored at c: prod over intervals that end by c of (1 - h_j), so a censored row only
  counts for the time it is known to be onset-free (never as a negative beyond that).
Risk by H = 1 - prod_{j < H / interval} (1 - h_j). No class weights (E2).

Inputs: the visit sequence up to the anchor (`sequences.encode`) + the 17 baseline features.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel
from torch.nn import functional as Fn

from glaucoma_outlook.baselines.onset import FEATURES
from glaucoma_outlook.models.nets import OnsetNet, TrainConfig, train
from glaucoma_outlook.models.sequences import N_STEP, EyeSeries, Standardiser, encode


class OnsetGRUConfig(BaseModel, frozen=True):
    interval: float = 0.5
    max_time: float = 3.0
    max_len: int = 10
    train: TrainConfig = TrainConfig()

    @property
    def n_intervals(self) -> int:
        return round(self.max_time / self.interval)


def interval_targets(
    time: np.ndarray, event: np.ndarray, cfg: OnsetGRUConfig
) -> tuple[np.ndarray, np.ndarray]:
    """(survived, onset) masks, each (N, n_intervals)."""
    k_all = cfg.n_intervals
    surv = np.zeros((len(time), k_all), np.float32)
    onset = np.zeros_like(surv)
    for i, (t, e) in enumerate(zip(time, event, strict=True)):
        if e and t <= cfg.max_time + 1e-9:
            k = max(0, math.ceil(t / cfg.interval - 1e-9) - 1)
            surv[i, :k], onset[i, k] = 1, 1
        else:
            surv[i, : min(k_all, math.floor(t / cfg.interval + 1e-9))] = 1
    return surv, onset


def nll(model, x, lengths, static, surv, onset) -> torch.Tensor:
    logit = model(x, lengths, static)
    ll = surv * Fn.logsigmoid(-logit) + onset * Fn.logsigmoid(logit)
    return -ll.sum(dim=1).mean()


def risk(logit: torch.Tensor, horizons: tuple[float, ...], cfg: OnsetGRUConfig) -> dict:
    log_s = Fn.logsigmoid(-logit).cumsum(dim=1)  # log S at the end of each interval
    return {
        h: (1 - torch.exp(log_s[:, round(h / cfg.interval) - 1])).numpy().astype(float)
        for h in horizons
    }


def val_split(df: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    """Boolean mask of validation rows: a seeded share of *patients*."""
    pats = np.array(sorted(df["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    n_val = max(1, round(len(pats) * frac)) if len(pats) > 1 else 0
    val = set(rng.choice(pats, n_val, replace=False)) if n_val else set()
    return df["patient_id"].isin(val).to_numpy()


def _tensors(df, series, std, cfg, with_targets=True):
    x, lengths = encode(series, df["eye_id"].to_numpy(), df["anchor_visit"].to_numpy(),
                        cfg.max_len)  # fmt: skip
    out = [torch.from_numpy(x), torch.from_numpy(lengths), torch.from_numpy(std(df[FEATURES]))]
    if with_targets:
        surv, onset = interval_targets(df["time"].to_numpy(), df["event"].to_numpy(bool), cfg)
        out += [torch.from_numpy(surv), torch.from_numpy(onset)]
    return tuple(out)


def fit(
    train_df: pd.DataFrame, series: dict[str, EyeSeries], cfg: OnsetGRUConfig, *, early_stop=True
):
    """Train on `train_df` (rows of `baselines.onset.features`). Returns (model, std, history)."""
    torch.manual_seed(cfg.train.seed)
    is_val = val_split(train_df, cfg.train.val_frac, cfg.train.seed) if early_stop else None
    fit_df = train_df if is_val is None else train_df[~is_val]
    std = Standardiser().fit(fit_df[FEATURES].to_numpy(float))
    model = OnsetNet(N_STEP, len(FEATURES), cfg.n_intervals, cfg.train)
    val = None if is_val is None else _tensors(train_df[is_val], series, std, cfg)
    model, hist = train(model, nll, _tensors(fit_df, series, std, cfg), val, cfg.train)
    return model, std, hist


def predict(model, std, df, series, cfg: OnsetGRUConfig, horizons) -> dict[float, np.ndarray]:
    x, lengths, static = _tensors(df, series, std, cfg, with_targets=False)
    with torch.no_grad():
        return risk(model(x, lengths, static), horizons, cfg)
