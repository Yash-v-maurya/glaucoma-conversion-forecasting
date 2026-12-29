"""Typed input and output of the outlook engine.

Wording follows the project's ethics rules: no "diagnosis", no "healthy", no "guaranteed"; onset
risk is shown as a tier, never as a chance, because calibration did not hold on held-back data
(M7). Malformed input raises a pydantic `ValidationError`; well-formed input that the models do
not cover gets `status="refused"` with plain-language reasons.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DISCLAIMER = (
    "Research tool, not a diagnosis. It forecasts visual-field results from this eye's past "
    "fields. A clinician decides on care."
)

Pathway = Literal["at_risk", "needs_confirmation", "field_loss"]
Tier = Literal["low", "raised", "high"]
Speed = Literal["slow", "moderate", "fast", "not yet measurable"]
Stage = Literal["early", "moderate", "advanced"]

# Orders used by the monotonicity checks: a worse field never moves an eye down these lists.
PATHWAY_ORDER: dict[str, int] = {"at_risk": 0, "needs_confirmation": 1, "field_loss": 2}
TIER_ORDER: dict[str, int] = {"low": 0, "raised": 1, "high": 2}


# ------------------------------------------------------------------------------ input
class VisitIn(BaseModel):
    """One Humphrey 24-2 test."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    years: float = Field(description="years since this eye's first test in the history")
    age: float | None = Field(None, description="age in years at this test, if known")
    td: list[float | None] = Field(
        min_length=54,
        max_length=54,
        description=(
            "total deviation (dB) at the 54 locations in the eye's own layout, row by row as "
            "printed (top to bottom, left to right); the two blind-spot locations left empty"
        ),
    )


class EyeHistory(BaseModel):
    """All tests of one eye, oldest first. No names or record numbers: none are needed."""

    model_config = ConfigDict(extra="forbid")
    eye: Literal["R", "L"]
    sex: Literal["M", "F", "unknown"] = "unknown"
    pattern: str = Field("24-2", description="test pattern; only '24-2' is supported")
    visits: list[VisitIn] = Field(min_length=1)


# ------------------------------------------------------------------------------ output
class RiskTier(BaseModel):
    horizon_years: float
    tier: Tier
    flag: bool = Field(description="tier is raised or high: the eye is flagged for closer review")


class AtRiskOutlook(BaseModel):
    """Eye without field loss under the rule: risk of confirmed field loss starting."""

    tiers: list[RiskTier]
    guard_applied: bool = Field(
        description="the score was raised so that worse fields never give a lower tier"
    )
    note: str


class Band(BaseModel):
    level: float
    low: float
    high: float


class TrajectoryPoint(BaseModel):
    years_ahead: float
    mtd: float = Field(description="forecast mean total deviation (dB) on the trend line")
    bands: list[Band]


class StageTime(BaseModel):
    threshold_db: float
    reached: bool = Field(description="the trend line is already at or below the threshold")
    years: float | None = Field(
        description="years until the trend line reaches the threshold; None = not within 10 yr"
    )


class ProgressionOutlook(BaseModel):
    """Eye with confirmed field loss under the rule: where the mean TD is heading."""

    stage: Stage
    mtd_latest: float = Field(description="measured mean TD of the latest test (dB)")
    trend_now: float = Field(description="mixed-model trend line at the latest test (dB)")
    trend_rate: float = Field(description="mixed-model rate (dB/yr), shrunk toward the cohort")
    measured_rate: float | None = Field(description="least-squares rate over all tests (dB/yr)")
    speed: Speed
    trajectory: list[TrajectoryPoint]
    years_to_stage: list[StageTime]


class Region(BaseModel):
    name: Literal["central 10 degrees", "superior hemifield", "inferior hemifield"]
    n_points: int
    mean_td: float = Field(description="mean TD of the region in the latest test (dB)")
    rate: float | None = Field(description="least-squares rate of the region mean (dB/yr)")
    p_value: float | None = Field(description="one-sided p-value for a decline")
    status: Literal["worsening", "no clear worsening", "too few tests"]


class FollowUp(BaseModel):
    months: int
    reason: str
    rule: str


class OutlookResult(BaseModel):
    status: Literal["ok", "refused"]
    reasons: list[str] = Field(default_factory=list, description="why the input was refused")
    pathway: Pathway | None = None
    at_risk: AtRiskOutlook | None = None
    progression: ProgressionOutlook | None = None
    regions: list[Region] = Field(default_factory=list)
    follow_up: FollowUp | None = None
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
    engine: str = ""
