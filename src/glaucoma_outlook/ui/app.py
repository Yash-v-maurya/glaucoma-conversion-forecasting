"""Glaucoma Outlook UI (Streamlit). Run with `outlook ui`: 127.0.0.1 only, usage statistics off.

One page, two panels: choose an eye on the left (a demo eye or a CSV upload, checked before any
result), the outlook on the right. Every page starts with the research-tool banner. Demo eyes come
only from the locked UWHVF test set (E6). Uploads stay in memory: the CSV is parsed from bytes, the
PDF is built in memory, and the file name is never shown (it could hold a name).
"""

from __future__ import annotations

import streamlit as st

import glaucoma_outlook.ui as ui
from glaucoma_outlook.api.upload import eye_to_csv, parse_csv, template
from glaucoma_outlook.config import default_data_dir
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.engine import Engine, EyeHistory, OutlookResult, load
from glaucoma_outlook.engine.build import load_demos
from glaucoma_outlook.engine.outlook import prepare
from glaucoma_outlook.engine.schema import DISCLAIMER
from glaucoma_outlook.ui import views as V
from glaucoma_outlook.ui.pdf import report

MAX_UPLOAD = 1_000_000
SOURCES = ["Demo eye", "Upload CSV"]
TITLES = {
    "at_risk": "No field loss under the rule: risk of it starting",
    "needs_confirmation": "New loss, not yet confirmed",
    "field_loss": "Confirmed field loss: where the field is heading",
}
CSS = """<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1280px;}
[data-testid="stMetricValue"] {font-size: 1.35rem;}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
[data-testid="stMetric"] + div [data-testid="stCaptionContainer"] {margin-top: -0.6rem;}
h1 {margin-bottom: 0 !important;}
</style>"""


@st.cache_resource(show_spinner="Loading the models (first time only)...")
def _engine(path: str) -> Engine:
    return load(path)


def engine_and_demos() -> tuple[Engine, list[dict]]:
    if "engine" in ui.TEST_OVERRIDE:  # tests inject a small engine
        return ui.TEST_OVERRIDE["engine"], ui.TEST_OVERRIDE.get("demos", [])
    d = default_data_dir()
    return _engine(str(d)), load_demos(d)


# ------------------------------------------------------------------------------ input panel
def demo_picker(demos: list[dict]) -> tuple[EyeHistory | None, str]:
    if not demos:
        st.info("No demo eyes found: run `outlook engine build`.")
        return None, ""
    eyes = {d["label"]: EyeHistory.model_validate(d["eye"]) for d in demos}
    label = st.radio(
        "Demo eye", list(eyes), key="demo",
        captions=[V.eye_caption(e) for e in eyes.values()],
        help="Real eyes from the locked UWHVF test set, never used for training. Pick one to "
        "see what the tool says about it.",
    )  # fmt: skip
    eye = eyes[label]
    st.download_button(
        "Download this eye as CSV", eye_to_csv(eye), file_name="example_eye.csv",
        mime="text/csv", icon=":material/download:", width="stretch",
        help="The upload format, filled in: edit it or upload it as it is.",
    )  # fmt: skip
    return eye, label


def uploader(demos: list[dict]) -> tuple[EyeHistory | None, str]:
    up = st.file_uploader(
        "Drop one eye's CSV here", type=["csv", "tsv", "txt"], key="upload",
        help="One eye per file, one row per test. See 'File format' below.",
    )  # fmt: skip
    left, right = st.columns(2)
    left.download_button("Template", template(), file_name="outlook_template.csv",
                         mime="text/csv", icon=":material/description:", width="stretch",
                         help="The header row only: fill in one row per test.")  # fmt: skip
    if demos:
        right.download_button(
            "Example file", eye_to_csv(EyeHistory.model_validate(demos[-1]["eye"])),
            file_name="example_eye.csv", mime="text/csv", icon=":material/download:",
            width="stretch", help="A real demo eye in this format: upload it to try.",
        )  # fmt: skip
    if up is None:
        return None, ""
    raw = up.getvalue()
    if len(raw) > MAX_UPLOAD:
        st.error("This file is over 1 MB: one eye's tests should be far smaller.")
        return None, ""
    parsed = parse_csv(raw)
    if parsed.eye is None:
        st.error("This file cannot be used:", icon=":material/error:")
        for e in parsed.errors:
            st.markdown(f"- {V.plain(e)}")
        return None, ""
    st.success(f"File read: {V.eye_caption(parsed.eye)}.", icon=":material/check_circle:")
    for w in parsed.warnings:
        st.caption(V.plain(w))
    p, _ = prepare(parsed.eye)
    if p is not None:  # out-of-scope files are explained in the result panel
        with st.expander("Check the tests read from the file"):
            st.dataframe(V.tests_frame(p), hide_index=True, width="stretch")
    return parsed.eye, "Uploaded eye"


# ------------------------------------------------------------------------------ result panel
def metrics(r: OutlookResult) -> None:
    items = V.headline(r)
    for col, (label, value, note) in zip(st.columns(len(items)), items, strict=True):
        col.metric(label, value)
        if note:
            col.caption(note)


def show(r: OutlookResult, eye: EyeHistory, label: str, view: str) -> None:
    if r.status == "refused":
        st.error("No outlook for this eye:", icon=":material/block:")
        for reason in r.reasons:
            st.markdown(f"- {V.plain(reason)}")
        return
    p, _ = prepare(eye)
    st.header(TITLES[r.pathway])
    st.caption(f"{label}: {V.eye_caption(eye)}")
    with st.container(border=True):
        metrics(r)
    for w in r.warnings:
        st.warning(w, icon=":material/warning:")
    has_chart = r.progression is not None
    if view == "Patient":
        for para in V.patient_text(r):
            st.write(para)
        if has_chart:
            st.altair_chart(V.chart(V.trajectory_frame(p, r)), width="stretch")
            st.caption("Dots: your tests. Dashed line: the trend. Shaded: where later results "
                       "are expected to fall (darker 8 in 10, lighter 9 in 10).")  # fmt: skip
    else:
        clinician(r, p, eye, has_chart)
    st.download_button(
        "Download PDF report", report(r, V.summary_table(p, eye.eye), label),
        file_name="outlook_report.pdf", mime="application/pdf", type="primary",
        icon=":material/picture_as_pdf:",
    )  # fmt: skip


def clinician(r: OutlookResult, p, eye: EyeHistory, has_chart: bool) -> None:
    tables = V.clinician_tables(r)
    names = ["Overview", "Latest field", "Regions", "Details"]
    overview, field, regions, details = st.tabs(names)
    with overview:
        st.info(f"Follow-up: about {r.follow_up.months} months. {r.follow_up.reason}",
                icon=":material/event:")  # fmt: skip
        if has_chart:
            st.altair_chart(V.chart(V.trajectory_frame(p, r)), width="stretch")
        if r.at_risk:
            st.markdown("  ".join(f"{t.horizon_years:g} yr: {V.TIER_BADGE[t.tier]}"
                                  for t in r.at_risk.tiers))  # fmt: skip
            st.caption(r.at_risk.note + (" The monotone guard raised this score."
                                         if r.at_risk.guard_applied else ""))  # fmt: skip
        first = next((k for k in ("Progression", "Onset risk tiers") if k in tables), None)
        if first:
            st.subheader(first)
            st.table(tables[first])
        else:
            st.markdown("No forecast until the new loss is confirmed by a repeat test.")
    with field:
        st.altair_chart(V.field_chart(V.field_frame(p, eye.eye)), width="content")
        st.caption("Total deviation of the latest test, as printed for this eye. Red: below "
                   "age-normal; blue: above.")  # fmt: skip
        st.dataframe(V.tests_frame(p), hide_index=True, width="stretch")
    with regions:
        st.subheader("Regions")
        st.table(tables["Regions"])
    with details:
        st.subheader("Input")
        st.table(V.summary_table(p, eye.eye))
        for title, df in tables.items():
            if title not in (first, "Regions"):
                st.subheader(title)
                st.table(df)
        st.caption(f"Engine: {r.engine}")


# ------------------------------------------------------------------------------ page
def main() -> None:
    st.set_page_config(page_title="Glaucoma Outlook", page_icon=":material/visibility:",
                       layout="wide", initial_sidebar_state="collapsed")  # fmt: skip
    st.markdown(CSS, unsafe_allow_html=True)
    st.warning(DISCLAIMER, icon=":material/info:")  # on every page
    head, toggle = st.columns([3, 1], vertical_alignment="bottom")
    head.title("Glaucoma Outlook")
    head.caption("Visual-field forecasts from an eye's Humphrey 24-2 test history. "
                 "Runs on this computer only.")  # fmt: skip
    view = toggle.radio("View", ["Patient", "Clinician"], key="view", horizontal=True)
    try:
        engine, demos = engine_and_demos()
    except DataError as e:
        st.error(f"No outlook engine: {e}")
        engine, demos = None, []
    left, right = st.columns([1, 2.3], gap="large")
    with left, st.container(border=True):
        st.subheader("1 · Choose an eye")
        source = st.radio("Source", SOURCES, key="source", horizontal=True,
                          label_visibility="collapsed")  # fmt: skip
        eye, label = demo_picker(demos) if source == SOURCES[0] else uploader(demos)
    with right:
        if engine is None:
            st.info("Build the engine first: `outlook engine build`.")
        elif eye is None and source == SOURCES[1]:
            with st.container(border=True):
                st.subheader("How to prepare the file")
                st.markdown(V.FORMAT_HELP)
        elif eye is None:
            st.info("Pick a demo eye, or upload a CSV, to see its outlook here.",
                    icon=":material/arrow_back:")  # fmt: skip
        else:
            show(engine.predict(eye), eye, label, view)
    st.divider()
    st.caption(V.CREDITS)


if __name__ == "__main__":
    main()
