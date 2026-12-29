"""What the UI and the PDF say, kept apart from Streamlit so it can be tested.

Patient view: plain sentences, no jargon, no percentages for onset risk. Clinician view: the
full `OutlookResult` as tables. Both always carry the disclaimer, and the warnings verbatim.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from glaucoma_outlook.data.grid import BLIND_IDX, COORDS
from glaucoma_outlook.engine.outlook import Prepared
from glaucoma_outlook.engine.schema import EyeHistory, OutlookResult

MARKDOWN = re.compile(r"([\\\[\]!<>*$~#|]|:(?=\S))")  # ": " is plain text


def plain(message: str) -> str:
    """Escape Markdown in a message about an upload, so that text from a file can never become an
    image or a link (the browser would fetch it). `code` spans are kept."""
    return MARKDOWN.sub(r"\\\1", message)


CREDITS = (
    "Models developed on UWHVF (Montesano et al., TVST 2022; BSD-3-Clause) and checked on the "
    "Rotterdam longitudinal fields (Bryan et al., IOVS 2013; files from Li et al., TVST 2023). "
    "Local research tool: nothing you upload is stored."
)
TIER_WORDS = {
    "low": "low compared with similar monitored eyes",
    "raised": "raised compared with similar monitored eyes",
    "high": "high compared with similar monitored eyes",
}
SPEED_WORDS = {
    "slow": "changing slowly",
    "moderate": "worsening at a moderate pace",
    "fast": "worsening quickly",
    "not yet measurable": "not yet changing at a measurable pace (too few tests so far)",
}
STAGE_NAMES = {-6.0: "the moderate stage (-6 dB)", -12.0: "the advanced stage (-12 dB)"}
TIER_BADGE = {"low": ":green-badge[Low]", "raised": ":orange-badge[Raised]",
              "high": ":red-badge[High]"}  # fmt: skip
FORMAT_HELP = """
**One eye per file, one row per test, oldest first.** Commas, semicolons or tabs all work.

| column | what to put in it |
|---|---|
| `years` | years since the first test (0, 0.5, 1.1 ...), or `age` with decimals |
| `eye` | R or L (OD / OS also work), the same on every row |
| `td_1` ... `td_54` | total deviation (dB) as printed, row by row; blind spots blank |
| `td_1` ... `td_52` | or: the 52 tested points only, in printed order |
| `age`, `sex` | optional: age at each test, M / F |

Humphrey **24-2** only, at least **3 tests**. Remove names, record numbers, ids and dates first:
files with such columns are refused, and nothing you upload is stored.
"""


def eye_caption(eye: EyeHistory) -> str:
    """'6 tests over 4.2 years, right eye' for the demo list and the file check."""
    n, span = len(eye.visits), eye.visits[-1].years - eye.visits[0].years
    side = "right" if eye.eye == "R" else "left"
    return f"{n} test{'s' * (n != 1)} over {span:.1f} years, {side} eye"


def headline(r: OutlookResult) -> list[tuple[str, str, str | None]]:
    """The few numbers shown first, as (label, value, small note under the value)."""
    if r.status != "ok":
        return []
    nxt = ("Next test", f"{r.follow_up.months} months", "research rule")
    if r.pathway == "at_risk":
        tiers = [(f"Risk within {t.horizon_years:g} yr", t.tier.capitalize(),
                  "flagged" if t.flag else "not flagged") for t in r.at_risk.tiers]  # fmt: skip
        return [*tiers, nxt]
    if r.pathway == "needs_confirmation":
        return [("Next step", "Repeat test", "to confirm the loss"), nxt]
    p = r.progression
    last = p.trajectory[-1]
    rate = p.measured_rate if p.measured_rate is not None else p.trend_rate
    band = next(b for b in last.bands if b.level == 0.9)
    return [
        ("Stage", p.stage.capitalize(), "by mean TD"),
        ("Mean TD now", f"{p.mtd_latest:.1f} dB", "latest test"),
        ("Speed", p.speed.capitalize(), f"{rate:+.2f} dB/yr"),
        (f"In {last.years_ahead:g} years", f"{last.mtd:.1f} dB",
         f"{band.low:.0f} to {band.high:.0f} dB"),
        nxt,
    ]  # fmt: skip


def tests_frame(p: Prepared) -> pd.DataFrame:
    """One row per test: the file check preview."""
    return pd.DataFrame({
        "test": np.arange(1, len(p.t) + 1),
        "years": np.round(p.t, 2),
        "age": [None if np.isnan(a) else round(float(a), 1) for a in p.ages],
        "mean TD (dB)": np.round(p.mtd, 2),
    })  # fmt: skip


def field_frame(p: Prepared, eye: str, test: int = -1) -> pd.DataFrame:
    """TD of one test at each 24-2 location, laid out as this eye prints it (left eye mirrored)."""
    vals = p.full[test]
    sign = 1 if eye == "R" else -1
    return pd.DataFrame(
        [{"x": sign * x, "y": y, "td": round(float(vals[i]), 1)}
         for i, (x, y) in enumerate(COORDS) if i not in BLIND_IDX]
    )  # fmt: skip


def field_chart(frame: pd.DataFrame):
    """The latest field as a grid: red = below normal, blue = above, grey = about normal."""
    import altair as alt

    xs, ys = sorted(frame["x"].unique()), sorted(frame["y"].unique(), reverse=True)
    base = alt.Chart(frame).encode(
        x=alt.X("x:O", sort=xs, axis=None), y=alt.Y("y:O", sort=ys, axis=None)
    )
    scale = alt.Scale(scheme="redblue", domain=[-25, 5], domainMid=0, clamp=True)
    cells = base.mark_rect(cornerRadius=4, stroke="white", strokeWidth=2).encode(
        color=alt.Color("td:Q", scale=scale, legend=alt.Legend(title="TD (dB)")),
        tooltip=[alt.Tooltip("td:Q", title="TD (dB)")],
    )
    text = base.mark_text(fontSize=11).encode(
        text=alt.Text("td:Q", format=".0f"),
        color=alt.condition("abs(datum.td) > 14", alt.value("white"), alt.value("#222222")),
    )
    return (cells + text).properties(width=420, height=320)


def patient_text(r: OutlookResult) -> list[str]:
    """Plain-language paragraphs for the patient view."""
    if r.status == "refused":
        return ["We cannot give an outlook for these tests:", *r.reasons]
    out: list[str] = []
    if r.pathway == "at_risk":
        out.append(
            "Your field tests do not show field loss under the rule this tool uses. That does not "
            "rule out glaucoma; it only describes the field tests."
        )
        for t in r.at_risk.tiers:
            out.append(
                f"Risk of field loss starting within {t.horizon_years:g} years: "
                f"{TIER_WORDS[t.tier]}."
            )
        out.append("These are rankings, not percentages.")
    elif r.pathway == "needs_confirmation":
        out.append(
            "The latest test shows a change that has not been confirmed yet. Field tests vary from "
            "one day to the next, so a repeat test is the usual way to check. No forecast is given "
            "until then."
        )
    else:
        p = r.progression
        last = p.trajectory[-1]
        band = next(b for b in last.bands if b.level == 0.9)
        out.append(
            f"Your field tests show field loss under the rule this tool uses ({p.stage} stage by "
            f"mean deviation). The field is {SPEED_WORDS[p.speed]}."
        )
        out.append(
            f"If the current trend continues, the average field value (mean deviation) is "
            f"expected to be about {last.mtd:.1f} dB in {last.years_ahead:g} years, now "
            f"{p.mtd_latest:.1f} dB. The range {band.low:.1f} to {band.high:.1f} dB is built to "
            "hold about 9 in 10 later results."
        )
        for s in p.years_to_stage:
            name = STAGE_NAMES[s.threshold_db]
            if s.reached:
                continue
            out.append(
                f"On the current trend it would reach {name} in about {s.years:.0f} years."
                if s.years is not None
                else f"On the current trend it would not reach {name} within 10 years."
            )
    out.append(
        f"A research rule suggests the next field test in about {r.follow_up.months} months. "
        "Your eye doctor decides."
    )
    return out


def summary_table(p: Prepared, eye: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"value": [str(len(p.t)), f"{p.t[-1]:.1f}", eye, f"{p.mtd[-1]:.2f}",
                   "yes" if p.age_given else "no"]},
        index=["tests", "years followed", "eye", "latest mean TD (dB)", "age given"],
    )  # fmt: skip


def clinician_tables(r: OutlookResult) -> dict[str, pd.DataFrame]:
    """Every part of the result as a table (empty dict when refused)."""
    if r.status != "ok":
        return {}
    t: dict[str, pd.DataFrame] = {}
    if r.at_risk:
        t["Onset risk tiers"] = pd.DataFrame(
            [{"horizon (yr)": f"{x.horizon_years:g}", "tier": x.tier,
              "flag": "yes" if x.flag else "no"}
             for x in r.at_risk.tiers]
        )  # fmt: skip
    if r.progression:
        p = r.progression
        t["Progression"] = pd.DataFrame(
            {"value": [str(v) for v in (p.stage, p.mtd_latest, p.trend_now, p.trend_rate,
                       "-" if p.measured_rate is None else p.measured_rate, p.speed)]},
            index=["stage", "latest mean TD (dB)", "trend line now (dB)",
                   "trend rate, mixed model (dB/yr)", "measured rate, OLS (dB/yr)", "speed"],
        )  # fmt: skip
        rows = []
        for pt in p.trajectory:
            row = {"years ahead": pt.years_ahead, "forecast (dB)": pt.mtd}
            for b in pt.bands:
                row[f"{b.level:.0%} band"] = f"{b.low:.1f} to {b.high:.1f}"
            rows.append(row)
        t["Trajectory"] = pd.DataFrame(rows)
        t["Years to stage (trend line)"] = pd.DataFrame(
            [{"threshold (dB)": s.threshold_db,
              "years": "reached" if s.reached else (">10" if s.years is None else f"{s.years:g}")}
             for s in p.years_to_stage]
        )  # fmt: skip
    t["Regions"] = pd.DataFrame([x.model_dump() for x in r.regions])
    t["Follow-up"] = pd.DataFrame(
        {"value": [str(r.follow_up.months), r.follow_up.reason, r.follow_up.rule]},
        index=["months", "reason", "rule"],
    )
    return t


def trajectory_frame(p: Prepared, r: OutlookResult) -> pd.DataFrame:
    """Measured mean TD (years before the latest test) and the forecast with bands."""
    rows = [{"years": float(t - p.t[-1]), "kind": "measured", "mtd": float(m)}
            for t, m in zip(p.t, p.mtd, strict=True)]  # fmt: skip
    if r.progression:
        rows.append({"years": 0.0, "kind": "forecast", "mtd": r.progression.trend_now})
        for pt in r.progression.trajectory:
            row = {"years": pt.years_ahead, "kind": "forecast", "mtd": pt.mtd}
            for b in pt.bands:
                pct = round(b.level * 100)  # no dots: Vega-Lite reads "a.b" as a nested field
                row[f"low_{pct}"], row[f"high_{pct}"] = b.low, b.high
            rows.append(row)
    return pd.DataFrame(rows)


def chart(frame: pd.DataFrame):
    """Altair chart: 90 % and 80 % bands, the forecast line (dashed), the measured tests and the
    stage thresholds (-6 / -12 dB) that lie near the data."""
    import altair as alt

    x = alt.X("years:Q", title="years from the latest test")
    y = alt.Y("mtd:Q", title="mean TD (dB)", scale=alt.Scale(zero=False))
    tip = [
        alt.Tooltip("years:Q", format=".1f"),
        alt.Tooltip("mtd:Q", title="mean TD", format=".1f"),
    ]
    measured = (
        alt.Chart(frame[frame["kind"] == "measured"])
        .mark_line(point=alt.OverlayMarkDef(size=60))
        .encode(x, y, tooltip=tip)
    )
    layers = []
    fc = frame[frame["kind"] == "forecast"]
    if len(fc):
        for lv, opacity in (("90", 0.18), ("80", 0.3)):
            band = fc.dropna(subset=[f"low_{lv}"])
            layers.append(alt.Chart(band).mark_area(opacity=opacity).encode(
                x, alt.Y(f"low_{lv}:Q"), alt.Y2(f"high_{lv}:Q")))  # fmt: skip
        layers.append(alt.Chart(fc).mark_line(strokeDash=[6, 3]).encode(x, y, tooltip=tip))
        lo = np.nanmin(frame.filter(regex="^(mtd|low_90)$").to_numpy(float))
        hi = np.nanmax(frame["mtd"].to_numpy(float))
        stages = pd.DataFrame([{"mtd": s, "label": f"{s:g} dB"} for s in (-6.0, -12.0)
                               if lo - 2 <= s <= hi + 2])  # fmt: skip
        if len(stages):
            rule = alt.Chart(stages).encode(y="mtd:Q")
            layers.append(rule.mark_rule(strokeDash=[2, 3], opacity=0.6))
            layers.append(rule.mark_text(align="left", dx=4, dy=-6, opacity=0.8).encode(
                x=alt.value(0), text="label:N"))  # fmt: skip
    return alt.layer(*layers, measured).properties(height=340)
