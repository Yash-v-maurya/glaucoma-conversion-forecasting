"""GRU networks and one seeded training loop shared by both tasks."""

from __future__ import annotations

from collections.abc import Callable

import torch
from pydantic import BaseModel, Field
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TrainConfig(BaseModel, frozen=True):
    hidden: int = 32
    dropout: float = Field(default=0.2, ge=0, lt=1)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 60
    patience: int = 8  # epochs without validation improvement before stopping
    val_frac: float = 0.15  # share of training *patients* held out for early stopping
    seed: int = 20261117


class Encoder(nn.Module):
    """GRU over the real tests (packed, so padding is never seen) + static features."""

    def __init__(self, n_step: int, n_static: int, hidden: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(n_step, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out_dim = hidden + n_static

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, static: torch.Tensor):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return torch.cat([self.drop(h[-1]), static], dim=1)


def _mlp(d_in: int, hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, d_out)
    )


class OnsetNet(nn.Module):
    """Discrete-time survival: one hazard logit per follow-up interval."""

    def __init__(self, n_step: int, n_static: int, n_intervals: int, cfg: TrainConfig):
        super().__init__()
        self.enc = Encoder(n_step, n_static, cfg.hidden, cfg.dropout)
        self.head = _mlp(self.enc.out_dim, cfg.hidden, n_intervals, cfg.dropout)

    def forward(self, x, lengths, static):
        return self.head(self.enc(x, lengths, static))


class RateNet(nn.Module):
    """pred(dt) = last mtd + c + r * dt; Laplace scale log b = v + g * log1p(dt)."""

    def __init__(self, n_step: int, n_static: int, cfg: TrainConfig):
        super().__init__()
        self.enc = Encoder(n_step, n_static, cfg.hidden, cfg.dropout)
        self.head = _mlp(self.enc.out_dim, cfg.hidden, 3, cfg.dropout)
        self.g = nn.Parameter(torch.zeros(1))

    def forward(self, x, lengths, static, dt, last):
        c, r, v = self.head(self.enc(x, lengths, static)).unbind(dim=1)
        pred = last + c + r * dt
        log_b = (v + self.g * torch.log1p(dt)).clamp(-4.0, 4.0)
        return pred, log_b


def train(
    model: nn.Module,
    loss_fn: Callable[..., torch.Tensor],
    train_data: tuple[torch.Tensor, ...],
    val_data: tuple[torch.Tensor, ...] | None,
    cfg: TrainConfig,
) -> tuple[nn.Module, list[tuple[int, float, float | None]]]:
    """Adam + gradient clipping. With `val_data`, keep the best-validation weights and stop
    after `patience` epochs without improvement; without it, run `max_epochs`.
    Returns (model in eval mode, [(epoch, train loss, val loss)])."""
    gen = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(train_data[0])
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(n, generator=gen).split(cfg.batch_size):
            opt.zero_grad()
            loss = loss_fn(model, *(t[idx] for t in train_data))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(idx)
        vloss = None
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model, *val_data))
            if vloss < best - 1e-5:
                best, bad = vloss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        history.append((epoch, total / n, vloss))
        if val_data is not None and bad >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), history
