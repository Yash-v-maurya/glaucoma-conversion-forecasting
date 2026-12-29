"""PDF export, built in memory (never written to disk). Core PDF fonts are Latin-1 only, so
text is transliterated first."""

from __future__ import annotations

from datetime import date

import pandas as pd
from fpdf import FPDF

from glaucoma_outlook.engine.schema import DISCLAIMER, OutlookResult
from glaucoma_outlook.ui.views import CREDITS, clinician_tables, patient_text

_SUBS = {chr(c): r for c, r in (
    (0x2212, "-"), (0x2013, "-"), (0x2014, "-"), (0x2264, "<="), (0x2265, ">="),
    (0x2026, "..."), (0x2018, "'"), (0x2019, "'"), (0x201C, '"'), (0x201D, '"'),
)}  # fmt: skip


def latin1(text: str) -> str:
    for a, b in _SUBS.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def _table(pdf: FPDF, title: str, df: pd.DataFrame) -> None:
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, latin1(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    frame = df if isinstance(df.index, pd.RangeIndex) else df.reset_index(names="")
    rows = [[str(c) for c in frame.columns]] + [[latin1(str(v)) for v in r] for r in frame.values]
    with pdf.table(text_align="LEFT", first_row_as_headings=True) as table:
        for r in rows:
            row = table.row()
            for v in r:
                row.cell(v)
    pdf.ln(2)


def report(r: OutlookResult, summary: pd.DataFrame | None = None, label: str = "") -> bytes:
    """A two-part report: plain-language summary, then the clinician tables."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, "Glaucoma Outlook - research report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 10)
    pdf.multi_cell(0, 5, latin1(DISCLAIMER), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, latin1(f"{label}  |  {date.today().isoformat()}  |  {r.engine}"),
             new_x="LMARGIN", new_y="NEXT")  # fmt: skip
    pdf.ln(2)
    if summary is not None:
        _table(pdf, "Input", summary)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for para in patient_text(r):
        pdf.multi_cell(0, 5, latin1(para), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    if r.warnings:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Warnings", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for w in r.warnings:
            pdf.multi_cell(0, 5, latin1(f"- {w}"), new_x="LMARGIN", new_y="NEXT")
    if r.at_risk:
        pdf.set_font("Helvetica", "I", 9)
        pdf.multi_cell(0, 5, latin1(r.at_risk.note), new_x="LMARGIN", new_y="NEXT")
    for title, df in clinician_tables(r).items():
        _table(pdf, title, df)
    pdf.set_font("Helvetica", "I", 7)
    pdf.multi_cell(0, 4, latin1(CREDITS), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
