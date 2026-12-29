"""CSV upload -> `EyeHistory`. Never raises: every problem comes back as a plain message.

Format: one eye per file, one row per test, oldest first.
* `years`: years since the first test (aliases: time_years, time, years_since_first,
  time_from_baseline). Dates are not accepted: convert them to years first.
* `eye`: R / L (also OD / OS, right / left). The same value on every row.
* `td_1` ... `td_54`: total deviation (dB) as printed, row by row, blind spots blank. Or
  `td_1` ... `td_52`: the tested points only, in printed order.
* Optional: `age` (at each test), `sex` (M / F), `pattern` (default 24-2).
* Without `years`, test times are taken from `age` (years since the first test), with a warning.
Commas, semicolons or tabs separate the columns; with semicolons or tabs a decimal comma
(-3,2) is read as a decimal point. Other columns are ignored and listed in the warnings.
**Identifier columns** (names, record numbers, patient ids, dates of birth or tests, contact
details) are refused outright, so they never reach the engine. Messages name rows and columns
but never repeat a cell's value: a cell can hold a name typed in the wrong column.

Changes from the legacy `csv_upload.py`: TD must be supplied (the legacy version estimated it
from sensitivity with home-made normal values). Several eyes in one file are refused rather
than silently cut to the first. Rows are not re-sorted.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pydantic import ValidationError

from glaucoma_outlook.data.grid import BLIND_IDX, N_POINTS
from glaucoma_outlook.engine.outlook import native_order
from glaucoma_outlook.engine.schema import EyeHistory

ALIASES = {
    "years": ("years", "time_years", "time", "years_since_first", "time_from_baseline"),
    "eye": ("eye", "laterality", "side"),
    "age": ("age", "age_years"),
    "sex": ("sex", "gender"),
    "pattern": ("pattern", "test_pattern"),
}
EYES = {"r": "R", "od": "R", "re": "R", "right": "R", "l": "L", "os": "L", "le": "L", "left": "L"}
SEXES = {"m": "M", "male": "M", "f": "F", "female": "F"}
IDENTIFYING = {
    "name", "names", "firstname", "lastname", "surname", "forename", "initials",
    "mrn", "record", "hospital", "nhs", "ssn", "insurance", "patient", "patid", "pid",
    "subject", "id", "uid", "dob", "birth", "birthday", "born", "date", "dates", "datetime",
    "address", "street", "city", "zip", "zipcode", "postcode", "phone", "mobile", "email",
}  # fmt: skip
IDENTIFYING_PARTS = ("name", "mrn", "birth", "patient", "date", "email", "phone", "address")
SENSITIVITY = re.compile(r"^(sens|s|p|point|threshold)_?\d+$")
MAX_ROWS = 200


@dataclass
class Parsed:
    eye: EyeHistory | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def norm(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def identifying(col: str) -> bool:
    """Does a (normalised) column name look like an identifier? e.g. patient_id, exam_date."""
    flat = col.replace("_", "")
    return (
        bool(set(col.split("_")) & IDENTIFYING)
        or any(k in flat for k in IDENTIFYING_PARTS)
        or flat.endswith("id")
    )


def td_columns(cols: list[str]) -> tuple[list[str] | None, int]:
    names = {re.sub(r"^td_?", "td_", c): c for c in cols if re.fullmatch(r"td_?\d+", c)}
    for n in (N_POINTS, N_POINTS - 2):
        want = [f"td_{i}" for i in range(1, n + 1)]
        if all(w in names for w in want):
            extra = sorted(set(names) - set(want))
            return ([names[w] for w in want], n) if not extra else (None, -1)
    return None, 0


def template() -> str:
    """Header row of the upload format (54-point layout)."""
    return ",".join(["years", "eye", "age", "sex", *(f"td_{i}" for i in range(1, 55))]) + "\n"


def eye_to_csv(eye: EyeHistory) -> str:
    """An `EyeHistory` in the upload format (54 points as printed): `parse_csv` reads it back."""
    lines = [template().strip()]
    for v in eye.visits:
        td = ["" if x is None else f"{x:.10g}" for x in v.td]
        age = "" if v.age is None else f"{v.age:.10g}"
        sex = "" if eye.sex == "unknown" else eye.sex
        lines.append(",".join([f"{v.years:.10g}", eye.eye, age, sex, *td]))
    return "\n".join(lines) + "\n"


def _separator(header: str) -> str:
    """Comma unless the header line clearly uses semicolons or tabs."""
    counts = {s: header.count(s) for s in (",", ";", "\t")}
    return max(counts, key=lambda s: (counts[s], s == ","))


def _one(series: pd.Series, what: str, errors: list[str]) -> str | None:
    vals = sorted({v.strip() for v in series if v.strip()})
    if len(vals) > 1:
        errors.append(f"The {what} column has {len(vals)} different values: one eye per file.")
        return None
    return vals[0] if vals else None


def _numbers(df: pd.DataFrame, cols: list[str], errors: list[str]) -> pd.DataFrame:
    """Numeric copy of `cols` (blank -> NaN); text cells are reported by row and column."""
    out = pd.DataFrame(index=df.index)
    bad = []
    for c in cols:
        s = df[c].str.strip()
        num = pd.to_numeric(s.where(s != ""), errors="coerce")
        bad += [f"row {i + 1}, column {c}" for i in df.index[(s != "") & num.isna()]]
        out[c] = num
    if bad:
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        errors.append(f"{len(bad)} cell(s) are not numbers: {'; '.join(bad[:5])}{more}.")
    return out


def parse_csv(content: bytes | str) -> Parsed:
    try:
        return _parse(content)
    except Exception as exc:  # last-resort guard: a message, never a traceback
        return Parsed(None, [f"Could not read this file as CSV ({type(exc).__name__})."])


def _parse(content: bytes | str) -> Parsed:
    text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    if not text.strip():
        return Parsed(None, ["The file is empty."])
    sep = _separator(text.lstrip().splitlines()[0])
    raw = pd.read_csv(
        io.StringIO(text),
        header=None,
        dtype=str,
        keep_default_na=False,
        skipinitialspace=True,
        sep=sep,
    )  # fmt: skip (header read by hand: no renaming)
    df = raw.iloc[1:].reset_index(drop=True)
    if sep != ",":  # European exports: decimal comma
        df = df.apply(lambda s: s.str.replace(",", ".", regex=False))
    df.columns = [norm(c) for c in raw.iloc[0]]
    if len(set(df.columns)) < len(df.columns):
        return Parsed(None, ["Two columns have the same name."])
    known = {a: k for k, al in ALIASES.items() for a in al}
    tds, n_td = td_columns(list(df.columns))
    ident = [c for c in df.columns
             if c not in known and not re.fullmatch(r"td_?\d+", c) and identifying(c)]  # fmt: skip
    if ident:
        return Parsed(None, [
            f"Remove identifying column(s) before uploading: {', '.join(ident)}. The tool needs "
            "no names, record numbers, ids or dates (give test times as years since the first)."
        ])  # fmt: skip
    df = df[(df != "").any(axis=1)].reset_index(drop=True)
    if df.empty:
        return Parsed(None, ["The file has a header but no rows: add one row per test."])
    if len(df) > MAX_ROWS:
        return Parsed(None, [f"At most {MAX_ROWS} tests per file (got {len(df)})."])

    errors: list[str] = []
    col = {k: next((c for c in df.columns if known.get(c) == k), None) for k in ALIASES}
    years_from_age = col["years"] is None and col["age"] is not None
    if col["years"] is None and not years_from_age:
        errors.append(
            "No `years` column: give each test's time in years since the first test "
            "(or an `age` column in years with decimals)."
        )
    if tds is None:
        if n_td == -1:
            errors.append("TD columns beyond td_54 were found: the 24-2 pattern has 54.")
        elif any(SENSITIVITY.fullmatch(c) for c in df.columns):
            errors.append(
                "Only sensitivity columns were found. The tool needs total deviation (TD) as "
                "printed by the perimeter: columns td_1 ... td_54 (or td_1 ... td_52)."
            )
        else:
            errors.append("No TD columns: expected td_1 ... td_54 (or td_1 ... td_52).")
    eye = None
    if col["eye"] is None:
        errors.append("No `eye` column: give R or L.")
    else:
        raw = _one(df[col["eye"]], "eye", errors)
        eye = EYES.get((raw or "").lower())
        if raw is not None and eye is None:
            errors.append("Eye value not recognised: use R / L (or OD / OS).")
        elif raw is None and not errors:
            errors.append("The eye column is blank: give R or L.")
    if errors:
        return Parsed(None, errors)

    warnings: list[str] = []
    used = {c for c in col.values() if c} | set(tds)
    ignored = [c for c in df.columns if c not in used]
    if ignored:
        warnings.append(f"Ignored column(s): {', '.join(ignored)}.")
    sex = "unknown"
    if col["sex"]:
        raw = _one(df[col["sex"]], "sex", errors)
        sex = SEXES.get((raw or "").lower(), "unknown")
        if raw and sex == "unknown":
            warnings.append("Sex value not recognised: treated as unknown.")
    pattern = (_one(df[col["pattern"]], "pattern", errors) or "24-2") if col["pattern"] else "24-2"
    num_cols = ([col["years"]] if col["years"] else []) + tds + ([col["age"]] if col["age"] else [])
    num = _numbers(df, num_cols, errors)
    time_col = col["years"] or col["age"]
    blank = df[time_col].str.strip() == ""
    if blank.any():
        rows = [int(i) + 1 for i in df.index[blank]]
        errors.append(f"`{'years' if col['years'] else 'age'}` is blank in row(s) {rows[:10]}.")
    if errors:
        return Parsed(None, errors, warnings)
    times = num[time_col] - (num[time_col].iloc[0] if years_from_age else 0.0)
    if years_from_age:
        warnings.append(
            "No `years` column: test times were taken from `age` (years since the first test)."
        )

    td = num[tds].to_numpy(float)
    full = td
    if n_td == N_POINTS - 2:  # put the blind spots back, where this eye prints them
        keep = [k for k, i in enumerate(native_order(eye)) if i not in BLIND_IDX]
        full = np.full((len(td), N_POINTS), np.nan)
        full[:, keep] = td
    visits = [
        {"years": float(times.iloc[i]),
         "age": None if not col["age"] or pd.isna(num[col["age"]].iloc[i])
         else float(num[col["age"]].iloc[i]),
         "td": [None if np.isnan(v) else float(v) for v in full[i]]}
        for i in range(len(df))
    ]  # fmt: skip
    try:
        return Parsed(EyeHistory(eye=eye, sex=sex, pattern=pattern, visits=visits), [], warnings)
    except ValidationError as e:
        return Parsed(None, [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()])
