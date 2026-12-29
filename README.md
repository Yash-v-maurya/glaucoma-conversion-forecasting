# Glaucoma Outlook

Local research tool that forecasts **visual-field outcomes** for eyes that are **already under
glaucoma monitoring**:
- **At-risk eyes:** the risk that field loss starts within 2–3 years.
- **Glaucoma eyes:** how the field is likely to change over 1–5 years.

It predicts *function* (what future field tests are likely to show). **It does not diagnose
glaucoma and is not a medical device.** Plan: `../PROJECT_PLAN.md`.

## Quick start: from a fresh clone to a forecast (about 6 min)
Needs [uv](https://docs.astral.sh/uv/) and internet (Python packages plus ~40 MB of data).
Timed on a fresh copy with an empty uv cache: 5 min 27 s, 2.5 of them in `uv sync`. Windows
PowerShell shown; on macOS / Linux the commands are the same.
```powershell
uv sync                                               # Python 3.12 + locked dependencies
uv run outlook data fetch uwhvf                       # development data, SHA-256 checked
uv run outlook data fetch rotterdam --accept-licence  # external test data (research use)
uv run outlook reproduce                              # every result, from the raw data
uv run outlook engine build                           # the shipped models + 7 demo eyes
uv run outlook engine predict --demo 6                # a forecast for demo Eye F, as JSON
uv run outlook ui                                     # the same in a browser, 127.0.0.1:8501
```
- `--demo 1` to `--demo 7` = demo Eyes A to G: low / raised / high risk, needs confirmation,
  field loss early / moderate / advanced. The UI shows only the neutral name ("Eye A") and the
  facts (tests, years, eye), so the result appears once an eye is picked. Your own eye: `outlook engine predict eye.json` (format in "Outlook
  engine" below) or a CSV upload in the UI (template and an example file next to the upload).
- Read [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) before using any output.

**Other commands**
```powershell
uv run outlook data list           # datasets, licences, status on disk
uv run outlook data fetch --all    # also GRAPE (and Harvard-GDP metadata with --accept-licence)
uv run outlook data verify         # re-hash everything on disk
uv run outlook serve               # local API on http://127.0.0.1:8000/docs
uv run pytest                      # offline test suite (~3 min)
uv run pytest -m network           # real downloads + published-count checks
```
`outlook reproduce` runs these steps, which can also be run one at a time: `data harmonise`,
`cohort build`, `baselines run`, `models run`, `tune run`, `calibrate run`, `evaluate run`,
`evaluate explain`. `--skip-tuning` leaves out the ~6-min nested-CV tuning.

## Documents
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md): what the models do, intended use, performance,
  where they do worse, limits.
- [`docs/DATA_CARD.md`](docs/DATA_CARD.md): datasets, licences, citations, processing, biases.
- [`docs/ETHICS.md`](docs/ETHICS.md): intended population, misuse, privacy, fairness.

## What this repository contains
- Code, tests, documents, the frozen patient splits (`data/splits/`), result summaries
  (`data/results/`) and the trained engine (`data/models/engine_v1/`).
- **Not the datasets.** `outlook data fetch` downloads the exact files from their sources and checks
  their SHA-256. The splits and demo eyes derive from UWHVF, used under its BSD-3-Clause licence
  ([`docs/UWHVF_LICENSE.txt`](docs/UWHVF_LICENSE.txt)).

## Datasets
Nothing is bundled. Every file is downloaded from its public source and checked against a pinned
SHA-256. Licences and citations are in [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

| key | role | access |
|---|---|---|
| `uwhvf` | training + internal CV | automatic |
| `grape` | exploratory cross-device check | automatic |
| `harvard_gdp` | optional (structure + progression labels), non-commercial | `--accept-licence` |
| `rotterdam` | external validation (same device) | `--accept-licence` (research use; pinned mirror) |

## Status
| Module | State |
|---|---|
| M0 project setup | ✅ done |
| M1 data acquisition | ✅ done (all 4 datasets download and verify) |
| M2 harmonisation | ✅ done: UWHVF + Rotterdam → 33,806 tests, schema-validated |
| M3 labels, cohorts, splits | ✅ done: field-loss rule, routing, onset + progression cohorts, frozen splits |
| M4 baselines | ✅ done: MTD forecasts, PoPLR, logistic / GBM / Cox / RSF onset risk |
| M5 models | ✅ done: onset survival GRU loses to RSF (RSF ships); mixed model ships for MTD |
| M6 calibration + conformal | ✅ done: Platt-calibrated onset risk, FNR-controlled flag, Mondrian bands |
| M7 evaluation | ✅ done: locked UWHVF test + Rotterdam scored once, fairness, corrected statistics |
| M8 outlook engine | ✅ done: `predict(eye)`, typed output, refusals, monotone by test |
| M9 local API | ✅ done: FastAPI on 127.0.0.1, JSON + CSV, identifiers refused, in memory only |
| M10 UI | ✅ done: Streamlit patient + clinician views, demo eyes from the locked test set, PDF |
| M11 docs and ethics | ✅ done: model card, data card, ethics, quick start |

## Harmonised table (`visits.parquet`)
- One row per test.
- Columns: `dataset`, `patient_id`, `eye` (R/L), `eye_id`, `visit`, `age_years`, `time_years`, `sex` (M/F/**unknown**), `device`, `strategy`, `iop`, `md_device`, `psd_device`, `mtd`, `sens_1..54`, `td_1..54`.
- All eyes use the right-eye 24-2 layout. Blind spots (26, 35) are empty.
- `mtd` is the mean TD over the 52 tested points, computed the same way for every dataset.
- Every cleaning rule is counted in `harmonise_report.json`.

## Labels and cohorts (`outlook cohort build`)
- **Field loss** (one test): >= 3 contiguous points in one hemifield with TD <= -5 dB and >= 1 point
  <= -10 dB. This is a total-deviation proxy for Hodapp-Parrish-Anderson / Foster, not a diagnosis.
  `--criterion lenient|strict` gives the sensitivity variants.
- **Onset** = a field-loss test confirmed by the next test. Eyes with onset are on the glaucoma
  pathway; all others are at-risk (an unconfirmed latest test is flagged "repeat the test").
- **Onset cohort**: one landmark row per clean anchor test (>= 3 tests of history), labels at 2 and
  3 yr. A label is negative only if a later test proves no onset; otherwise it is censored (`m = 0`).
- **Progression cohort**: eyes with confirmed onset, >= 3 tests from the confirming test.
- Excluded: tests with mean TD > +10 dB (29 in UWHVF). Counts are in `cohort_report.json`.
- **Splits**: UWHVF patients -> locked test set (15 %) + 5 folds, both eyes together, SHA-256
  checked on load. Rotterdam is external test data only.

## Baselines (`outlook baselines run`)
Reference predictors every later model must beat. They are scored on the 5 UWHVF development
folds only; the locked test set and Rotterdam are untouched.
- **Progression** (glaucoma pathway): forecast the mean TD of later tests up to 5 yr ahead from
  tests up to an anchor: `last_value`, `context_mean` (last 3 tests), `linear_trend` (OLS).
- **PoPLR** (O'Leary 2012, pointwise sensitivity, permutation p-value): does it pick the eyes whose
  *later, separate* tests fall at <= -1 dB/yr?
- **Onset** (at-risk pathway, 2 / 3 yr): unfitted scores (anchor MTD, MTD slope), logistic
  regression, gradient boosting, Cox and random survival forest on 17 clinical / field features.
  Censored rows are never negatives; probabilities are not re-weighted and not yet calibrated (M6).

## Models (`outlook models run`)
Each model is scored on the same rows and folds as the baselines. It is **selected only if the
patient-bootstrap 95 % interval of its gain over the best baseline excludes 0**; a tie goes to
the simpler method.
- **Onset:** discrete-time survival GRU (half-year hazards to 3 yr; censored rows count only for
  the time they are known onset-free) over the visit sequence + the 17 baseline features.
- **Progression:** rate GRU (last MTD + offset + rate x dt, Laplace scale for later bands) and a
  linear mixed model (random intercept + slope per eye; a new eye's line is its empirical-Bayes
  estimate from its own tests).
- Out-of-fold predictions go to `data/results/oof_{onset,progression}.parquet` for calibration (M6).

## Calibration and uncertainty (`outlook calibrate run`)
Everything is fitted on four development folds and judged on the fifth (the M5 out-of-fold
predictions), so calibration data never overlap the rows they are judged on.
- **Onset probabilities:** none / Platt / isotonic, chosen by held-out Brier. Reported: Brier,
  ECE, calibration slope, reliability table. "Calibration proven" = ECE <= 0.03 and slope in
  0.8-1.2; until then M8 shows tiers only.
- **Flag (2 / 3 yr):** conformal risk control, expected share of converters missed <= 10 %.
  The guarantee is on average over eyes, not per fold or subgroup.
- **MTD bands:** Mondrian split-conformal on |error| / predictive SD, per stage x speed x horizon
  (fallback: stage x speed, speed, all). Judged: |coverage - nominal| <= 2 % in every group with
  >= 200 rows; misses are listed, not hidden.

## Evaluation (`outlook evaluate run`, or `outlook reproduce` for everything)
- **Held-back cohorts, scored once** with models fitted on all development rows: the locked UWHVF
  test set and Rotterdam (external). Onset: AUROC with patient-bootstrap CI, Brier, ECE,
  calibration slope, flag FNR. MTD: MAE with CI, gain over last value, band coverage by group.
- **Fairness** by age, sex, laterality and severity in internal CV and both held-back cohorts.
  The rules are fixed in `evaluation/fairness.py`; every breach is listed.
- **Statistics:** selected model vs every alternative per CV fold, Nadeau-Bengio corrected t-test,
  Holm-adjusted.
- **Decision curves:** net benefit of the onset probability (and logistic regression, the GRU
  and the flag) against acting on all or no eyes, thresholds 1-40 %, with patient-bootstrap CIs.
- **Tuning** (`outlook tune run`): nested CV on the development folds only (8 forest settings,
  6 per GRU); reports whether tuning would change what ships (it does not).
- **SHAP** (`outlook evaluate explain`): exact interventional TreeSHAP of the shipped forest's
  2- and 3-yr risk, additivity checked per row; importance, direction and the per-cohort shift.
- Tuning, decision curves and SHAP were added after the held-back cohorts were first scored;
  nothing shipped changed.
- `evaluation_tables.md` is generated from the JSON. A golden-file test guards the whole chain.
- GRAPE is not evaluated: its Octopus G pattern does not map onto the 24-2 grid without guessing.

## Outlook engine (`outlook engine build`, `outlook engine predict`)
- **Input** (`EyeHistory`): eye R/L, sex (optional), pattern, and per test the years since the
  first test, the age (optional), and 54 TD values as printed (blind spots empty). Extra fields,
  such as names, are rejected. Left eyes are mirrored to the right-eye layout.
- **Refused** with reasons: not 24-2, fewer than 3 tests, times not increasing, missing or
  implausible TD values, age outside 18-90.
- **Pathways** (M3 rule): *at risk* gets a low / raised / high tier per horizon (2, 3 yr) and a
  flag (raised or high), never a chance. *Needs confirmation* (unconfirmed new loss): repeat the
  test. *Field loss* gets the mixed-model trajectory at 1-5 yr with Mondrian bands, years until
  the trend reaches -6 / -12 dB, a speed tier from the measured rate, and the regions (central
  10 degrees, hemifields).
- **Follow-up interval:** a research rule after EGS principles; a clinician decides.
- **More loss never gives a better outlook.** The forest is not monotone, so the at-risk score
  is the highest forest risk over the eye's own history improved in 0.5-dB steps (exact for
  uniform worsening in 0.5-dB steps). Property tests check tiers, flags, trajectory, years to
  stage and interval.
- The build refits the M7 models. A network test checks that the engine reproduces every
  held-back M7 prediction. `load` verifies SHA-256 hashes and package versions before
  unpickling.

## Local API (`outlook serve`)
- Binds to **127.0.0.1 only** (no host option). Docs at `/docs`, schema at `/openapi.json`.
- `POST /validate` and `POST /predict` take an `EyeHistory` as JSON. `POST /validate/csv` and
  `POST /predict/csv` take a CSV body (`Content-Type: text/csv`); the header is at `GET /template.csv`.
- **CSV format:** one eye per file, one row per test, oldest first. Columns: `years` (since the
  first test), `eye` (R/L or OD/OS), `td_1`…`td_54` as printed with the blind spots blank, or
  `td_1`…`td_52`. Optional: `age`, `sex`, `pattern`. Other columns are ignored and listed.
  Commas, semicolons or tabs work (with semicolons or tabs, a decimal comma is read as a point).
  Without `years`, test times come from `age` (with a warning).
- **Privacy:**
  - Identifier columns (names, record numbers, ids, dates, contact details) are refused.
  - Validation errors never echo the submitted values.
  - Nothing is written to disk or logged (access log off); responses carry
    `Cache-Control: no-store`.
  - Bodies over 1 MB are refused.
- **Status codes:** 200 = outlook, or `status: "refused"` with reasons; 422 = malformed input;
  413 = too large; 503 = no engine built (`/validate` still works).
- FastAPI depends on `opentelemetry-api`. Without an SDK or exporter installed it does nothing
  and sends nothing.

## UI (`outlook ui`)
- Streamlit on **127.0.0.1 only**, with Streamlit's usage statistics and its "Deploy" button
  off (`.streamlit/config.toml` holds the same settings).
- One page, no sidebar. The research-tool banner leads it; a toggle at the top switches between
  the patient and clinician views.
- **Left panel, "Choose an eye":** the demo eyes as a one-click list (tests, years, eye), each
  downloadable as an example CSV; or a drag-and-drop CSV upload with the template, an example
  file, a "File read: n tests over x years" check and a preview of the tests read. While no
  usable file is loaded, the file-format guide fills the right panel.
- **Right panel:** the pathway, a row of headline numbers (tiers, or stage / mean TD / speed /
  5-yr forecast), then the view.
- **Patient view:** plain sentences. Onset risk is ranked, never given as a percentage. The
  trajectory chart (with the -6 / -12 dB stage lines) and the warnings appear as given.
- **Clinician view:** tabs Overview (follow-up, chart, tiers or progression), Latest field (TD
  map as printed for this eye, tests table), Regions, and Details (every other table, engine).
- The upload's file name is never shown in the result or the PDF (it could hold a name).
- **Demo eyes** (`demo_eyes.json`, written by `outlook engine build`) come only from the locked
  UWHVF test set: one per pathway and tier or stage, with no dataset ids.
- **PDF report:** built in memory, with the summary, warnings, tables, dataset credits and
  the AI-assistance note. Uploads are parsed from memory and never saved.

