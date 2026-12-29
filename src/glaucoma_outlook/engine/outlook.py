"""The outlook engine: `Engine.predict(eye) -> OutlookResult`.

Pathways (M3 rule): an eye without confirmed field loss is **at risk** (already monitored; the
tool cannot say it is free of disease). If its latest test shows loss not yet confirmed, it
**needs confirmation** (repeat the test; no forecast). Otherwise an eye with confirmed loss gets
a **progression** outlook.

* At risk: the shipped random survival forest (M5) scores the eye at its latest test. The score
  becomes a tier (low / raised / high) per horizon. The flag threshold is the M6 risk-control τ.
  No chances are shown: calibration did not hold on held-back data (M7).
* Progression: the mixed-model trend line (M5) at 1-5 yr with Mondrian bands (M6), years until
  the line reaches -6 / -12 dB, a speed tier from the measured rate, and a follow-up interval.
* Regions: central 10 degrees and the two hemifields, described from the eye's own tests.

**Monotonicity** ("more loss in never gives a better forecast"). Forests are not monotone, and
on development eyes about 8 % lost a little risk when every test was made worse. The engine
therefore scores an at-risk eye as the highest forest risk over the eye's own history improved
uniformly by 0, STEP, 2·STEP, ... dB, up to the point where the forest's outputs stop
changing. So a history worsened uniformly by any multiple of STEP never gets a lower tier. The
speed tier uses the least-squares rate, which a uniform shift does not change. The trend line's
response to added loss depends only on the test times, and is checked for every prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from glaucoma_outlook.baselines import onset as BO
from glaucoma_outlook.baselines.trend import ols
from glaucoma_outlook.calibration import conformal as CF
from glaucoma_outlook.cohort.cohorts import stage as stage_of
from glaucoma_outlook.cohort.criterion import DEFAULT, Criterion, field_loss, route
from glaucoma_outlook.data.grid import BLIND_IDX, COORDS, N_POINTS, TESTED_IDX
from glaucoma_outlook.engine.schema import (
    TIER_ORDER,
    AtRiskOutlook,
    Band,
    EyeHistory,
    FollowUp,
    OutlookResult,
    ProgressionOutlook,
    Region,
    RiskTier,
    StageTime,
    TrajectoryPoint,
)
from glaucoma_outlook.models.progression_models import LinearMixedModel

STEP = 0.5  # dB, guard lattice (HFA reports whole dB, so whole-dB worsening is covered)
HORIZONS = (1.0, 2.0, 3.0, 4.0, 5.0)
STAGE_THRESHOLDS = (-6.0, -12.0)
MAX_YEARS = 10.0
MIN_TESTS = 3
AGE_RANGE = (18.0, 90.0)  # adults; development onset rows span 13.5-87.5 yr (1 % < 32)
TD_RANGE = (-40.0, 20.0)
MAX_MTD = 10.0  # M3 excludes tests with mean TD above +10 dB as implausible
RATE_MIN_TESTS, RATE_MIN_YEARS = 5, 2.0
FAST, MODERATE = -1.0, -0.5  # dB/yr
REGION_RATE, REGION_P = -0.5, 0.05
YOUNG = 50.0

AFFINE = ("mtd", "mtd_mean", "td_min", "sup_mean", "inf_mean")  # move one-for-one with a shift
_IDX = {f: i for i, f in enumerate(BO.FEATURES)}

FOLLOW_UP = {  # months; never longer for a worse stage (down) or a faster eye (right)
    "early": {"slow": 12, "moderate": 6, "fast": 4, "not yet measurable": 4},
    "moderate": {"slow": 6, "moderate": 6, "fast": 4, "not yet measurable": 4},
    "advanced": {"slow": 6, "moderate": 4, "fast": 3, "not yet measurable": 3},
}
AT_RISK_FOLLOW_UP = {"low": 12, "raised": 6, "high": 4}
CONFIRM_MONTHS = 3
RULE = (
    "Research rule, not a clinical guideline. It follows the principles of the European "
    "Glaucoma Society guidelines (5th ed., 2021): about three fields a year until the rate can "
    "be measured, and shorter intervals for advanced or fast-worsening eyes."
)

TIER_NOTE = (
    "Tiers rank risk; they are not chances. In development cross-validation the flag missed "
    "about 10 % of eyes that went on to field loss; on held-back data (UWHVF test set, Rotterdam) "
    "it missed 24-40 %."
)
W_AGE = "Age not given: the median development age was used."
W_YOUNG_ONSET = "Under 50: the 3-year risk ranking was weaker for under-50s in development data."
W_YOUNG_BAND = "Under 50: in development data the 90 % band held about 85 % of later results."
W_FAST = "Fast-worsening eye: in development data the 90 % band held about 87 % of later results."
W_FEW = (
    f"Fewer than {RATE_MIN_TESTS} tests over {RATE_MIN_YEARS:g} years: the rate is not yet "
    "measurable, so the trend leans on the cohort average."
)
W_SCHEDULE = (
    "For this test schedule the trend line could rise if new loss were added; read the "
    "trajectory with care."
)

_CENTRAL = [i for i in TESTED_IDX if COORDS[i][0] ** 2 + COORDS[i][1] ** 2 <= 100]  # 12 points
REGIONS = {
    "central 10 degrees": _CENTRAL,
    "superior hemifield": [i for i in TESTED_IDX if COORDS[i][1] > 0],
    "inferior hemifield": [i for i in TESTED_IDX if COORDS[i][1] < 0],
}


def native_order(eye: str) -> np.ndarray:
    """Canonical (right-eye layout) index of each value in the order printed for this eye.

    A right eye prints in canonical order. A left eye is the mirror image (x -> -x); printed
    row by row, left to right, so within a row its canonical x runs from high to low.
    """
    if eye == "R":
        return np.arange(N_POINTS)
    return np.array(sorted(range(N_POINTS), key=lambda i: (-COORDS[i][1], -COORDS[i][0])))


# ------------------------------------------------------------------------------ input checks
@dataclass(frozen=True)
class Prepared:
    t: np.ndarray  # (n,) years from the first test
    full: np.ndarray  # (n, 54) canonical layout, NaN at the blind spots
    td: np.ndarray  # (n, 52) tested points, TESTED_IDX order
    mtd: np.ndarray  # (n,) mean TD of the 52 points
    ages: np.ndarray  # (n,) NaN if unknown
    age_given: bool


def prepare(eye: EyeHistory) -> tuple[Prepared | None, list[str]]:
    """Canonical arrays, or the reasons the input is out of scope."""
    reasons: list[str] = []
    if eye.pattern.strip().upper() != "24-2":
        reasons.append("Only Humphrey 24-2 fields are supported.")
    n = len(eye.visits)
    if n < MIN_TESTS:
        reasons.append(f"At least {MIN_TESTS} tests are needed (got {n}).")
    years = np.array([v.years for v in eye.visits], float)
    if not np.isfinite(years).all() or (np.diff(years) <= 0).any():
        reasons.append("Test times must be numbers that strictly increase, oldest test first.")
    raw = np.array([[np.nan if x is None else x for x in v.td] for v in eye.visits], float)
    full = np.full_like(raw, np.nan)
    full[:, native_order(eye.eye)] = raw
    tested = full[:, list(TESTED_IDX)]
    if np.isfinite(full[:, list(BLIND_IDX)]).any():
        reasons.append(
            "The two blind-spot locations hold values: check the eye (R/L) and the point order."
        )
    if not np.isfinite(tested).all():
        bad = sorted({int(i) + 1 for i in np.flatnonzero(~np.isfinite(tested).all(axis=1))})
        reasons.append(f"Every tested location needs a TD value (missing in test(s) {bad}).")
    elif ((tested < TD_RANGE[0]) | (tested > TD_RANGE[1])).any():
        reasons.append(f"TD values must lie between {TD_RANGE[0]:g} and +{TD_RANGE[1]:g} dB.")
    elif (tested.mean(axis=1) > MAX_MTD).any():
        reasons.append(f"A test has mean TD above +{MAX_MTD:g} dB, which is implausible.")
    known = [(i, v.age) for i, v in enumerate(eye.visits) if v.age is not None]
    known = [(i, a) for i, a in known if np.isfinite(a)]
    ages = np.full(n, np.nan)
    if known and not reasons:
        i0, a0 = known[-1]
        ages = a0 + (years - years[i0])  # one age plus the test times fixes every age
        for i, a in known:
            ages[i] = a
        if not AGE_RANGE[0] <= ages[-1] <= AGE_RANGE[1]:
            reasons.append(
                f"Age at the latest test must be {AGE_RANGE[0]:g}-{AGE_RANGE[1]:g} years: the "
                "tool covers adults within the ages of the development data."
            )
    if reasons:
        return None, reasons
    t = years - years[0]
    return Prepared(t, full, tested, tested.mean(axis=1), ages, bool(known)), []


# ------------------------------------------------------------------------------ pieces
def tier_of(score: float, tau: float, high: float) -> str:
    return "high" if score >= high else "raised" if score >= tau else "low"


def speed_of(rate: float | None) -> str:
    if rate is None:
        return "not yet measurable"
    return "fast" if rate <= FAST else "moderate" if rate <= MODERATE else "slow"


def measured_rate(t: np.ndarray, y: np.ndarray) -> float | None:
    """Least-squares rate, only once there are enough tests over enough time."""
    if len(t) < RATE_MIN_TESTS or t[-1] - t[0] < RATE_MIN_YEARS:
        return None
    return float(ols(t, y)[0])


def years_to(level_now: float, rate: float, threshold: float) -> StageTime:
    """When the trend line reaches `threshold` (within MAX_YEARS), measured from now."""
    if level_now <= threshold:
        return StageTime(threshold_db=threshold, reached=True, years=0.0)
    if rate < 0:
        y = (threshold - level_now) / rate
        if y <= MAX_YEARS:
            return StageTime(threshold_db=threshold, reached=False, years=round(float(y), 2))
    return StageTime(threshold_db=threshold, reached=False, years=None)


def regions(p: Prepared) -> list[Region]:
    out = []
    for name, idx in REGIONS.items():
        m = p.full[:, idx].mean(axis=1)
        rate = p_one = None
        status = "too few tests"
        if measured_rate(p.t, m) is not None:
            fit = stats.linregress(p.t, m)
            rate = float(fit.slope)
            p2 = float(fit.pvalue) if np.isfinite(fit.pvalue) else 1.0
            p_one = p2 / 2 if rate < 0 else 1 - p2 / 2
            worse = rate <= REGION_RATE and p_one < REGION_P
            status = "worsening" if worse else "no clear worsening"
        out.append(Region(name=name, n_points=len(idx), mean_td=round(float(m[-1]), 2),
                          rate=None if rate is None else round(rate, 3),
                          p_value=None if p_one is None else round(p_one, 4),
                          status=status))  # fmt: skip
    return out


# ------------------------------------------------------------------------------ engine
class Engine:
    def __init__(
        self,
        rsf,
        median: np.ndarray,
        onset: dict,
        lmm: LinearMixedModel,
        bands: CF.MondrianBands,
        guard_max: dict[str, float],
        version: str,
        criterion: Criterion = DEFAULT,
    ) -> None:
        self.rsf, self.median, self.onset = rsf, np.asarray(median, float), onset
        self.lmm, self.bands, self.guard_max = lmm, bands, guard_max
        self.version, self.criterion = version, criterion

    # -------------------------------------------------------------- at risk
    def onset_scores(self, p: Prepared, flags, sex: str, eye: str) -> tuple[dict, dict]:
        """(raw, guarded) forest risk per horizon key ('2y', ...)."""
        a = len(p.t) - 1
        f0 = BO.anchor_features(p.t, p.mtd, p.td, flags, p.ages, sex, eye, a)
        lim = max(self.criterion.td_thresh, -5.0)  # no loss / no point <= -5 above this
        need = [lim - p.td.min()]
        need += [self.guard_max[f] - f0[f] for f in AFFINE if f in self.guard_max]
        deltas = STEP * np.arange(int(np.floor(max(0.0, *need) / STEP)) + 2)
        x = np.repeat(np.array([f0[f] for f in BO.FEATURES], float)[None], len(deltas), axis=0)
        for f in AFFINE:
            x[:, _IDX[f]] += deltas
        x[:, _IDX["n_td_le_minus5"]] = ((p.td[a][None] + deltas[:, None]) <= -5).sum(axis=1)
        if a > 0:
            shifted = (p.full[None, :a] + deltas[:, None, None]).reshape(-1, N_POINTS)
            prior = field_loss(shifted, self.criterion).reshape(len(deltas), a)
            x[:, _IDX["n_prior_loss_tests"]] = prior.sum(axis=1)
        x = np.where(np.isnan(x), self.median, x)
        fns = self.rsf.predict_survival_function(x)
        raw, guarded = {}, {}
        for key in self.onset:
            risk = 1.0 - BO._surv_at(fns, float(key.rstrip("y")))
            raw[key], guarded[key] = float(risk[0]), float(risk.max())
        return raw, guarded

    def _at_risk(self, p: Prepared, flags, eye: EyeHistory) -> AtRiskOutlook:
        raw, score = self.onset_scores(p, flags, eye.sex, eye.eye)
        tiers = []
        for key, cut in self.onset.items():
            tier = tier_of(score[key], cut["tau"], cut["high"])
            tiers.append(RiskTier(horizon_years=float(key.rstrip("y")), tier=tier,
                                  flag=tier != "low"))  # fmt: skip
        guard = any(score[k] > raw[k] + 1e-12 for k in raw)
        return AtRiskOutlook(tiers=tiers, guard_applied=guard, note=TIER_NOTE)

    # -------------------------------------------------------------- progression
    def _progression(self, p: Prepared) -> tuple[ProgressionOutlook, list[str]]:
        mean, cov = self.lmm.eye_posterior(p.t, p.mtd)
        now = p.t[-1]
        h = np.array(HORIZONS)
        x = np.c_[np.ones_like(h), now + h]
        pred = x @ mean
        sd = np.sqrt(np.einsum("ij,jk,ik->i", x, cov, x) + self.lmm.s2)
        keys = CF.groups(np.full(len(h), p.mtd[-1]), np.full(len(h), mean[1]), h)
        half = {lv: self.bands.half_width(sd, keys, lv) for lv in self.bands.levels}
        traj = [
            TrajectoryPoint(
                years_ahead=float(h[i]), mtd=round(float(pred[i]), 2),
                bands=[Band(level=lv, low=round(float(pred[i] - half[lv][i]), 2),
                            high=round(float(pred[i] + half[lv][i]), 2)) for lv in half],
            )
            for i in range(len(h))
        ]  # fmt: skip
        level_now = float(mean[0] + mean[1] * now)
        rate = measured_rate(p.t, p.mtd)
        speed = speed_of(rate)
        warn = []
        if speed == "fast" or mean[1] <= FAST:
            warn.append(W_FAST)
        if rate is None:
            warn.append(W_FEW)
        # Response of the line on [now, now + MAX_YEARS] to lowering every test, or the latest
        # test, by 1 dB. It depends only on the test times; negative = the line would rise.
        z = np.c_[np.ones_like(p.t), p.t]
        grid = np.linspace(now, now + MAX_YEARS, 41)
        resp = np.c_[np.ones_like(grid), grid] @ cov @ np.c_[z.sum(axis=0), z[-1]] / self.lmm.s2
        if resp.min() < 0:
            warn.append(W_SCHEDULE)
        out = ProgressionOutlook(
            stage=str(stage_of(np.array([p.mtd[-1]]))[0]),
            mtd_latest=round(float(p.mtd[-1]), 2),
            trend_now=round(level_now, 2),
            trend_rate=round(float(mean[1]), 3),
            measured_rate=None if rate is None else round(rate, 3),
            speed=speed,
            trajectory=traj,
            years_to_stage=[years_to(level_now, float(mean[1]), thr) for thr in STAGE_THRESHOLDS],
        )
        return out, warn

    # -------------------------------------------------------------- public
    def predict(self, eye: EyeHistory | dict) -> OutlookResult:
        """Outlook for one eye. Raises pydantic ValidationError on malformed input."""
        if not isinstance(eye, EyeHistory):
            eye = EyeHistory.model_validate(eye)
        p, reasons = prepare(eye)
        if p is None:
            return OutlookResult(status="refused", reasons=reasons, engine=self.version)
        flags = field_loss(p.full, self.criterion)
        r = route(flags)
        warn = [] if p.age_given else [W_AGE]
        young = bool(np.isfinite(p.ages[-1]) and p.ages[-1] < YOUNG)
        res = {"status": "ok", "regions": regions(p), "engine": self.version}
        if r.pathway == "glaucoma":
            prog, w = self._progression(p)
            months = FOLLOW_UP[prog.stage][prog.speed]
            fu = FollowUp(months=months, rule=RULE,
                          reason=f"{prog.stage} stage, speed {prog.speed}")  # fmt: skip
            warn += w + ([W_YOUNG_BAND] if young else [])
            res |= {"pathway": "field_loss", "progression": prog, "follow_up": fu}
        elif r.needs_confirmation:
            fu = FollowUp(
                months=CONFIRM_MONTHS, rule=RULE,
                reason="The latest test shows field loss that is not yet confirmed: repeat the "
                "test to confirm it before any forecast.",
            )  # fmt: skip
            res |= {"pathway": "needs_confirmation", "follow_up": fu}
        else:
            at = self._at_risk(p, flags, eye)
            top = max((t.tier for t in at.tiers), key=TIER_ORDER.__getitem__)
            fu = FollowUp(months=AT_RISK_FOLLOW_UP[top], rule=RULE,
                          reason=f"highest risk tier: {top}")  # fmt: skip
            warn += [W_YOUNG_ONSET] if young else []
            res |= {"pathway": "at_risk", "at_risk": at, "follow_up": fu}
        return OutlookResult(**res, warnings=warn)
