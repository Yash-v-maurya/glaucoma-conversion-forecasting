# Ethics: Glaucoma Outlook

*27 Nov 2026. Read with `MODEL_CARD.md` (what the models can and cannot do) and `DATA_CARD.md`
(where the data come from).*

## 1. Intended population
- Adults aged 18–90 whose eyes are **already under glaucoma monitoring**: suspects, ocular
  hypertension, fellow eyes, treated glaucoma.
- Humphrey 24-2 total-deviation fields, at least 3 tests per eye.
- "At risk" means *already monitored with no field loss under the rule*. No public dataset
  follows members of the public until glaucoma starts, so the tool says nothing about
  unscreened people (E1).

## 2. Intended use and misuse
**Use:** local research, teaching, and discussing likely field change and the timing of the
next test, with a clinician.

**Misuse** (the tool warns or refuses, but cannot prevent it):
| Misuse | What the tool does |
|---|---|
| Treating the output as a diagnosis or ruling glaucoma out | Banner on every page and PDF; the wording never says "diagnosis", "healthy" or "guaranteed"; a low tier says it "does not rule out glaucoma" |
| Reading tiers as chances | Tiers only; no percentage is shown for onset risk (E2), because calibration failed on held-back data |
| Trusting bands blindly for fast eyes | Bands are Mondrian (per stage × speed), and fast or young eyes get a written warning (E3) |
| Using it on other devices, patterns, children or one test | Refused with reasons (8 refusal rules) |
| Screening the general public | Out of scope (§1); stated in the model card |
| Changing treatment from it | The follow-up interval is labelled a research rule; a clinician decides |
| Hosting it for others | Not supported: it binds to 127.0.0.1 only (§3) |

## 3. Privacy (E13)
- Everything runs on the user's own computer. The API and UI bind to **127.0.0.1**, with no host
  option.
- Uploads are parsed **in memory** and never written to disk or logged. The PDF is built in
  memory. Responses carry `Cache-Control: no-store`, the access log is off, and bodies over
  1 MB are refused.
- **Identifier columns** (names, record numbers, ids, dates of birth, dates, contact details)
  make a file unusable, and error messages never echo submitted values. The JSON schema
  forbids extra fields.
- Streamlit usage statistics are off. FastAPI's `opentelemetry-api` does nothing without an
  exporter, and none is installed.
- The public datasets are de-identified at source. Demo eyes carry only a hashed patient id.

## 4. Fairness and honest reporting (E3, E8, E10)
- Subgroup rules (age, sex, eye, severity) were fixed before the held-back data were scored.
  Every breach is listed in `evaluation_results.json`; the main ones are in the model card §5.
- Known under-served groups: fast-worsening eyes, under-50s, and the Rotterdam population
  (calibration fails in nearly every subgroup).
- Race and ethnicity cannot be checked: the development data do not record them.
- Sex is kept as **unknown** when missing; it is never imputed (E5).
- The held-back sets were scored once. Demo eyes come only from the locked test set (E6).
  Thresholds come from cross-fold calibration, not a single split (E7, E9).
- Statistics are fold-corrected (Nadeau–Bengio) with Holm adjustment. Nothing reached
  significance, and the docs say so (E8).
- A model ships only if it beats a simpler one. The GRUs did not, so they do not ship.

## 5. Data licences and credit (E12)
- **UWHVF:** BSD-3-Clause. **Rotterdam:** research use only, cited to Bryan et al. 2013, files
  from the Li et al. 2023 mirror, needs `--accept-licence`. **GRAPE:** CC0-1.0, not evaluated.
  **Harvard-GDP:** CC BY-NC-ND 4.0, non-commercial, no clinical use; not used yet (M12).
- Nothing is bundled: every file is downloaded from its source and checked by SHA-256.
- The UI, PDF and README credit the datasets. Citations are in `DATA_CARD.md`.
- The code licence (MIT) covers the code only, never the data. Authors and licence holders:
  Navaneeth Bhaskar and Yash V. Maurya (`CITATION.cff`, `LICENSE`).

## 6. Open ethics items
- The original RODREP terms can no longer be read (the site is offline). Re-check them if it
  comes back.
- No ethics approval was sought: the tool uses public, de-identified data only. Any study with
  local patient data needs its own approval.
