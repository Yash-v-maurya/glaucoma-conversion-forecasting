"""M10 UI: streamlit.testing covers both pathways, both views and bad uploads with 0 exceptions."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import glaucoma_outlook.ui as ui
from glaucoma_outlook.cli import app as cli
from glaucoma_outlook.engine.schema import DISCLAIMER
from tests.api.test_upload import to_csv
from tests.engine.helpers import history, toy_engine
from tests.engine.test_outlook import ARC, flat, with_loss

SCRIPT = str(Path(ui.__file__).parent / "app.py")


def demos() -> list[dict]:
    at_risk = history(*flat(5, -1.0))
    y, td = flat(5, -1.0)
    td[-1, ARC] = -12.0
    loss_y, loss_td = with_loss(7)
    loss_td -= 0.8 * loss_y[:, None]
    return [
        {"label": "Eye A", "kind": "at risk", "eye": at_risk},
        {"label": "Eye B", "kind": "needs confirmation", "eye": history(y, td)},
        {"label": "Eye C", "kind": "field loss", "eye": history(loss_y, loss_td, eye="L")},
    ]


@pytest.fixture(scope="module", autouse=True)
def injected():
    ui.TEST_OVERRIDE.update(engine=toy_engine(), demos=demos())
    yield
    ui.TEST_OVERRIDE.clear()


def run(view="Patient", demo=None, source="Demo eye", upload=None) -> AppTest:
    at = AppTest.from_file(SCRIPT, default_timeout=60).run()
    at.radio(key="view").set_value(view)
    at.radio(key="source").set_value(source).run()
    if demo is not None:
        at.radio(key="demo").set_value(demo).run()
    if upload is not None:
        at.file_uploader[0].set_value(("eye.csv", upload, "text/csv")).run()
    assert not at.exception, at.exception
    assert at.warning[0].value == DISCLAIMER  # the banner leads every page
    return at


def texts(at: AppTest) -> str:
    parts = [e.value for kind in ("markdown", "header", "subheader", "error", "warning", "info",
                                  "success", "caption") for e in getattr(at, kind)]  # fmt: skip
    return "\n".join(str(p) for p in parts)


@pytest.mark.parametrize("view", ["Patient", "Clinician"])
def test_both_pathways_and_views(view):
    at = run(view, "Eye A")
    assert at.header[0].value.startswith("No field loss")
    t = texts(at)
    assert ("not percentages" in t) if view == "Patient" else ("not chances" in t)
    assert "%" not in "\n".join(m.value for m in at.markdown)  # no onset chances anywhere

    at = run(view, "Eye C")
    assert at.header[0].value.startswith("Confirmed field loss")
    # patient: the trajectory; clinician: the trajectory and the latest-field map
    assert len(at.get("vega_lite_chart")) == (1 if view == "Patient" else 2)
    assert {m.label for m in at.metric} >= {"Stage", "Mean TD now", "Speed", "Next test"}
    if view == "Clinician":
        assert [t.label for t in at.tabs] == ["Overview", "Latest field", "Regions", "Details"]
        assert {"Progression", "Trajectory", "Regions", "Follow-up"} <= {
            s.value for s in at.subheader
        }
    assert any(b.label == "Download PDF report" for b in at.get("download_button"))

    at = run(view, "Eye B")
    assert at.header[0].value.startswith("New loss") and "repeat" in texts(at)


def pdf_buttons(at: AppTest) -> list:
    return [b for b in at.get("download_button") if b.label == "Download PDF report"]


def test_demo_list_is_one_click_and_downloadable():
    at = run("Patient")
    demo = at.radio(key="demo")
    # every demo listed under a neutral name; the result shows only once an eye is picked
    assert demo.options == ["Eye A", "Eye B", "Eye C"] and demo.value == "Eye A"
    assert not any(f"{d['label']}: {d['kind']}" in texts(at) for d in demos())
    assert any(b.label == "Download this eye as CSV" for b in at.get("download_button"))
    assert at.header[0].value.startswith("No field loss")  # the first demo shows at once


def test_upload_panel_explains_the_format_before_a_file():
    at = run("Patient", source="Upload CSV")
    assert "How to prepare the file" in texts(at) and "td_1" in texts(at)
    labels = {b.label for b in at.get("download_button")}
    assert {"Template", "Example file"} <= labels and not pdf_buttons(at)


def test_valid_upload():
    y, td = with_loss(6)
    at = run("Clinician", source="Upload CSV",
             upload=to_csv(history(y, td), extra={"iop": 16}).encode())  # fmt: skip
    assert at.header[0].value.startswith("Confirmed field loss")
    t = texts(at)
    assert "Ignored column(s): iop." in t and "File read: 6 tests" in t


def test_semicolon_upload_with_decimal_commas():
    y, td = with_loss(6)
    eu = to_csv(history(y, td)).replace(",", ";").replace(".", ",")
    at = run("Patient", source="Upload CSV", upload=eu.encode())
    assert at.header[0].value.startswith("Confirmed field loss")


@pytest.mark.parametrize(
    ("content", "shown"),
    [
        (b"name,years,eye\nJane Doe,0,R\n", "identifying"),
        (b"\xff\xfe garbage \x00", "cannot be used"),
        (b"", "cannot be used"),
        (b"years,eye,sens_1\n0,R,30\n", "sensitivity"),
    ],
)
def test_bad_upload_is_explained_not_raised(content, shown):
    at = run("Patient", source="Upload CSV", upload=content)
    t = texts(at)
    assert shown in t and "Jane" not in t
    assert not at.header and not pdf_buttons(at)
    assert "How to prepare the file" in t  # the format guide stays in view


IMAGE = "![x](http://127.0.0.1:9/a.png)"


@pytest.mark.parametrize("field", ["eye", "sex", "pattern"])
def test_markdown_in_a_cell_never_reaches_the_page(field):
    h = history(*flat(5, -1.0))
    text = to_csv(h | {field: IMAGE} if field != "pattern" else h)
    if field == "pattern":
        first, *rest = text.splitlines()
        text = "\n".join([first + ",pattern", *(f"{x},{IMAGE}" for x in rest)])
    t = texts(run(source="Upload CSV", upload=text.encode()))
    assert "a.png" not in t and "![" not in t
    assert ("not recognised" in t) if field != "pattern" else ("Only Humphrey 24-2" in t)


def test_messages_are_escaped_even_if_they_hold_markdown(monkeypatch):
    """Second barrier: a message that did carry file text would still show as plain text."""
    from glaucoma_outlook.api import upload

    monkeypatch.setattr(upload, "parse_csv", lambda raw: upload.Parsed(None, [IMAGE]))
    t = texts(run(source="Upload CSV", upload=b"x"))
    assert "![" not in t and "a.png" in t


def test_out_of_scope_upload_is_refused():
    y, td = flat(2)
    at = run("Patient", source="Upload CSV", upload=to_csv(history(y, td)).encode())
    assert "No outlook for this eye" in texts(at) and "At least 3" in texts(at)


def test_missing_engine_is_a_message(monkeypatch, tmp_path):
    saved = dict(ui.TEST_OVERRIDE)
    ui.TEST_OVERRIDE.clear()
    monkeypatch.setenv("OUTLOOK_DATA_DIR", str(tmp_path))
    try:
        at = AppTest.from_file(SCRIPT, default_timeout=60).run()
        assert not at.exception and "No outlook engine" in texts(at)
        assert at.warning[0].value == DISCLAIMER
    finally:
        ui.TEST_OVERRIDE.update(saved)


def test_ui_command_is_local_and_private(monkeypatch, tmp_path):
    seen = {}

    def call(cmd, env):
        seen.update(cmd=cmd, env=env)
        return 0

    monkeypatch.setattr("subprocess.call", call)
    res = CliRunner().invoke(cli, ["ui", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    cmd = seen["cmd"]
    for flag, value in (("--server.address", "127.0.0.1"),
                        ("--browser.gatherUsageStats", "false"),
                        ("--server.maxUploadSize", "1")):  # fmt: skip
        assert cmd[cmd.index(flag) + 1] == value
    assert seen["env"]["OUTLOOK_DATA_DIR"] == str(tmp_path.resolve())
