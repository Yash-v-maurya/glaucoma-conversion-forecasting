"""Field-loss rule, confirmation and routing.

A test shows **field loss** if one hemifield has a contiguous cluster of >= `min_cluster` tested
points with TD <= `td_thresh` dB, and the field has >= `n_severe` points with TD <= `severe_thresh`
dB (8-neighbour on the 6-degree grid; clusters never cross the horizontal meridian).

This is a transparent proxy for Hodapp-Parrish-Anderson / Foster. Those use pattern-deviation
probability maps and the Glaucoma Hemifield Test, which need normative data we do not have, so
the rule works on total deviation. Ported from the legacy `criterion.py` + `coords.py`; the PSD
option is dropped because PSD is computed differently by each device.

**Onset** is the first test with field loss whose *next* test also shows field loss (confirmation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from glaucoma_outlook.data.grid import BLIND_IDX, COORDS, N_POINTS, TESTED_IDX


class Criterion(BaseModel, frozen=True):
    name: str
    min_cluster: int = Field(ge=1)
    td_thresh: float = Field(le=0)
    n_severe: int = Field(ge=0)
    severe_thresh: float = Field(le=0)
    md_gate: float | None = None  # also require mtd <= md_gate (None = off)


PRESETS: dict[str, Criterion] = {
    c.name: c
    for c in (
        Criterion(name="lenient", min_cluster=3, td_thresh=-5, n_severe=0, severe_thresh=-10),
        Criterion(name="moderate", min_cluster=3, td_thresh=-5, n_severe=1, severe_thresh=-10),
        Criterion(
            name="strict", min_cluster=4, td_thresh=-6, n_severe=1, severe_thresh=-12, md_gate=-3
        ),
    )
}
DEFAULT = PRESETS["moderate"]


def _adjacency() -> tuple[tuple[int, ...], ...]:
    """8-neighbours within 6 degrees in x and y, same hemifield, blind spots excluded."""
    tested = set(TESTED_IDX)
    adj = []
    for i, (xi, yi) in enumerate(COORDS):
        adj.append(
            tuple(
                j
                for j, (xj, yj) in enumerate(COORDS)
                if i in tested
                and j in tested
                and j != i
                and abs(xi - xj) <= 6
                and abs(yi - yj) <= 6
                and (yi > 0) == (yj > 0)
            )
        )
    return tuple(adj)


ADJ = _adjacency()


def largest_cluster(mask: np.ndarray) -> int:
    """Size of the largest connected group of True points (within one hemifield)."""
    seen = np.zeros(N_POINTS, dtype=bool)
    best = 0
    for start in np.flatnonzero(mask):
        if seen[start]:
            continue
        seen[start] = True
        stack, size = [start], 0
        while stack:
            cur = stack.pop()
            size += 1
            for nb in ADJ[cur]:
                if mask[nb] and not seen[nb]:
                    seen[nb] = True
                    stack.append(nb)
        best = max(best, size)
    return best


def field_loss(td: np.ndarray, crit: Criterion = DEFAULT) -> np.ndarray:
    """Field-loss flag per test. `td` is (n_tests, 54) or (54,); blind spots are ignored."""
    td = np.asarray(td, dtype=float)
    single = td.ndim == 1
    td = np.atleast_2d(td).copy()
    if td.shape[1] != N_POINTS:
        raise ValueError(f"expected {N_POINTS} TD values per test, got {td.shape[1]}")
    td[:, list(BLIND_IDX)] = np.nan
    with np.errstate(invalid="ignore"):
        depressed = td <= crit.td_thresh
        severe_ok = (td <= crit.severe_thresh).sum(axis=1) >= crit.n_severe
    out = np.zeros(len(td), dtype=bool)
    for k in np.flatnonzero(severe_ok & (depressed.sum(axis=1) >= crit.min_cluster)):
        out[k] = largest_cluster(depressed[k]) >= crit.min_cluster
    if crit.md_gate is not None:
        out &= np.nanmean(td, axis=1) <= crit.md_gate
    return out[0] if single else out


def onset_index(flags: np.ndarray) -> int | None:
    """First test with field loss confirmed by the next test, else None."""
    f = np.asarray(flags, dtype=bool)
    hit = np.flatnonzero(f[:-1] & f[1:])
    return int(hit[0]) if hit.size else None


def last_onset_free(flags: np.ndarray) -> int:
    """Index of the last test at which we *know* onset has not happened (-1 if none).

    Before a confirmed onset: the test just before it. Without onset: the last test, unless
    it shows field loss that is still unconfirmed, then the one before.
    """
    f = np.asarray(flags, dtype=bool)
    on = onset_index(f)
    if on is not None:
        return on - 1
    return len(f) - 1 if not f[-1] else len(f) - 2


Pathway = Literal["at_risk", "glaucoma"]


@dataclass(frozen=True)
class Route:
    pathway: Pathway
    onset_visit: int | None  # first test of the confirmed pair
    needs_confirmation: bool  # latest test shows field loss not yet confirmed: repeat the test


def route(flags: np.ndarray) -> Route:
    """Pathway for an eye given its field-loss flags so far (oldest first)."""
    f = np.asarray(flags, dtype=bool)
    if f.size == 0:
        raise ValueError("an eye needs at least one test")
    on = onset_index(f)
    if on is not None:
        return Route("glaucoma", on, False)
    return Route("at_risk", None, bool(f[-1]))
