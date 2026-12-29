# Model card: Glaucoma Outlook engine v1

*27 Nov 2026. Every number comes from `outlook reproduce` (results in `data/results/`); the
evaluation tables are regenerated in `evaluation_tables.md`. Research tool, not a diagnosis.*

## 1. What it is
Two models behind one function, `Engine.predict(eye)` (`outlook engine predict`, API, UI):

| Pathway (M3 field-loss rule) | Model | Output |
|---|---|---|
| **At risk:** no confirmed field loss | Random survival forest (300 trees, 17 features of the eye's tests) | Tier low / raised / high at 2 and 3 yr, and a flag (raised or high) |
| **Needs confirmation:** new loss, not yet confirmed | none | "Repeat the test" |
| **Field loss:** confirmed loss | Linear mixed model (random intercept + slope on mean TD) | Mean TD at 1–5 yr with Mondrian conformal bands (50 / 80 / 90 / 95 %), years until the trend reaches −6 / −12 dB, speed tier, regions, follow-up interval |

- **Input:** one eye's Humphrey 24-2 total-deviation fields (≥ 3 tests), times, optional age and sex.
- **Field-loss rule:** a contiguous cluster of ≥ 3 points at ≤ −5 dB in one hemifield, plus ≥ 1
  point at ≤ −10 dB, confirmed by the next test. It is a transparent proxy for Hodapp-Parrish-
  Anderson criteria, not those criteria.
- **Selection** followed the plan's rule: a complex model ships only if it clearly beats a simpler
  one. The onset GRU lost to the forest (AUROC −0.03 at 2 yr, CI excludes 0). The rate GRU tied
  the mixed model, so the simpler mixed model ships.
- **Monotone guard:** the forest is not monotone (14 % of 666 development eyes lost some risk
  when every test was made 0.5–3 dB worse, and 12 dropped a tier).
  The engine scores an eye as the highest forest risk over its own history
  improved in 0.5-dB steps. A uniformly worse history therefore never gets a lower tier.
  On held-back data the guard changed 1 tier in 1,734 row-horizons.

## 2. Intended use
- **Who:** researchers and clinicians exploring visual-field forecasts, on their own computer.
- **Which eyes:** adults (18–90) **already under glaucoma monitoring** (suspects, ocular
  hypertension, fellow eyes, treated glaucoma) with Humphrey 24-2 total-deviation fields.
- **What for:** discussing likely field change and the timing of the next test.

**Not for:** diagnosing or ruling out glaucoma, screening the general public, deciding
treatment, other perimeters or patterns (30-2, 10-2, 24-2C, Octopus), children, or any use
without a clinician. "Field loss under the rule" is not a glaucoma diagnosis.

## 3. Data
UWHVF (one US academic clinic, 1998–2018) for development. Rotterdam (one Dutch hospital,
prospective glaucoma cohort) only for external testing. See `DATA_CARD.md`.

| | UWHVF development (5 folds) | UWHVF locked test set | Rotterdam |
|---|---|---|---|
| Patients | 3,290 (85 %) | 581 (15 %), scored once | 139, scored once |
| Onset rows / eyes / converter eyes | 1,680 / 670 / 154 | 2 yr: 321 / 118 / 18 converter rows | 2 yr: 528 / 60 / 53 converter rows (24 converter eyes) |
| Progression pairs / eyes | 11,621 / 1,471 | 1,829 / 243 | 20,528 / 240 |

Splits are by patient, frozen and hashed (`data/splits/uwhvf_v1.json`). Labels are censored
correctly: a row counts as negative only if a later test shows the eye still free of loss
past the horizon.

## 4. Performance
**Onset (forest).** AUROC with 95 % patient-bootstrap CI.

| | 2 yr | 3 yr |
|---|---|---|
| Development CV | 0.861 | 0.836 |
| UWHVF test | 0.762 (0.638–0.879) | 0.744 (0.630–0.856) |
| Rotterdam | 0.827 (0.739–0.906) | 0.823 (0.727–0.908) |
| Logistic regression, test / Rotterdam | 0.759 / 0.769 | 0.754 / 0.776 |

- **Calibration was proven in CV but not on held-back data.**
  - CV (Platt): ECE 0.011 / 0.020, slope 0.98 / 0.93.
  - UWHVF test: ECE 0.043 / 0.068, slope 0.55 / 0.61 (over-predicts).
  - Rotterdam: ECE 0.067 / 0.099 (under-predicts: mean 0.033 vs 0.100 observed at 2 yr).
  - **The engine therefore shows tiers, never percentages.**
- **The flag misses more converters on new data.** It is set to miss ≤ 10 % of converters,
  and it met that in CV (FNR 0.097). On the UWHVF test set it missed 0.28 / 0.24; on
  Rotterdam 0.40 / 0.33.
- **The tiers still rank risk.** Share of rows converting within 2 yr, by tier (low / raised
  / high):

| | low | raised | high |
|---|---|---|---|
| Development | 1.3 % | 15 % | 35 % |
| UWHVF test | 2.4 % | 9.8 % | 17 % |
| Rotterdam | 5.0 % | 28 % | 2 of 5 |

**Progression (mixed model).** Mean absolute error (MAE) of the mean-TD forecast, and how often
the 90 % band held the later result.

| | MAE (dB) | Last value MAE | 90 % band holds |
|---|---|---|---|
| Development CV | 1.96 | 2.09 | 0.90 (Mondrian, all 12 groups within ±2 %) |
| UWHVF test | 1.85 (1.62–2.08) | 1.97 | 0.92 |
| Rotterdam | 1.49 (1.35–1.63) | 1.53 | 0.94 (wider than needed) |

**The GRUs on held-back data (added after the first scoring; nothing shipped changed).** Fitted
on all development rows with their M5 settings and scored once, in
`evaluation_results.json` → `deep_learning_comparison`.

| | Survival GRU AUROC 2 / 3 yr | Rate GRU MAE (dB) |
|---|---|---|
| UWHVF test | 0.735 / 0.723 (forest better by 0.027, CI −0.023 to 0.078) | 1.81 (tie with the mixed model) |
| Rotterdam | 0.694 / 0.675 (forest better by 0.134, CI 0.065–0.207) | 1.63 (mixed model better by 0.15; worse than last value) |

**Tuning, decision curves and SHAP (added after the first scoring; nothing shipped changed).**
- **Tuning** (`outlook tune run`, nested CV on the development folds only, ~6 min): 8 forest
  settings and 6 settings per GRU. Tuning did not change any choice.
  - Forest: AUROC 0.858 / 0.834 tuned vs 0.861 / 0.836 default (−0.004, CI −0.008 to 0.001).
  - Survival GRU: tuning picked the largest network but ranked worse (0.818 / 0.805), still
    below the forest by 0.043 (CI 0.022–0.067).
  - Rate GRU: MAE 1.97 dB tuned, a tie with the mixed model.
- **Decision curves** (`evaluation_results.json` → `decision_curves`): net benefit of acting on
  eyes above a risk threshold, against acting on all or none.
  - Development: the calibrated forest is better than both at every threshold from 1 % to 40 %.
  - Held-back: still better at 2 yr over 3–14 % (test) and 5–29 % (Rotterdam), but the gain at
    10 % is small and its CI includes 0 (test 0.014, Rotterdam 0.035).
- **SHAP** (`outlook evaluate explain`, exact TreeSHAP of the raw forest): the top features are
  the worst TD point, average mean TD, TD spread, age and points ≤ −5 dB, all in the expected
  direction. Rotterdam's at-risk eyes have a higher average mean TD (−0.5 vs −2.2 dB) but
  convert as often; that one feature explains 55 % of their lower predicted risk. This is the
  dataset shift behind the Rotterdam under-prediction.

**Statistics.** Fold-level tests (Nadeau–Bengio corrected, Holm over 12 comparisons) found
**no significant difference** between the shipped models and their alternatives. The mixed
model vs last value gave +0.13 dB, p = 0.057, Holm 0.62.

## 5. Where it does worse (fairness rules fixed in advance; all breaches are listed in `evaluation_results.json`)
- **Fast-worsening eyes** (≤ −1 dB/yr, 44 development eyes, 255 pairs): the 90 % band held 0.87.
- **Under-50s:** 3-yr ranking weaker (AUROC gap > 0.10) and more converters missed; the 90 %
  band held 0.85.
- **Eyes with mean TD between −2 and 0 dB:** more converters missed by the flag.
- **UWHVF test, 3 yr:** calibration gap and missed converters for women, a calibration gap for
  left eyes and for mean TD ≤ −2 dB, missed converters for right eyes, and the 90 % band
  off for ages 50–69.
- **Rotterdam:** calibration fails in nearly every subgroup (under-prediction), and bands
  over-cover in every subgroup.
- Race and ethnicity cannot be checked: no development dataset records them.

## 6. Limits
- **Labels and data:**
  - Labels come from a rule applied to the fields, not from clinical diagnoses (UWHVF has
    none).
  - There is no IOP, OCT or treatment information.
- **Generalisation:**
  - Both datasets are single-centre, so other populations and devices are untested.
  - GRAPE (Octopus) was not evaluated: mapping its grid to 24-2 would be a guess.
- **What the outputs mean:**
  - The years to −6 / −12 dB come from the trend line only; the bands are not propagated
    into them.
  - Regions are described from the eye's own tests; there is no regional model.
  - The follow-up interval is a research rule after EGS principles, not a guideline.
- **Scope:** under-18s are refused.

## 7. Versioning and reproduction
- `outlook reproduce` rebuilds every number from the verified raw data. A golden-file test
  guards the chain, and a network test checks the headline numbers to 1e-3.
- `outlook engine build` refits the shipped models. A network test checks that the engine
  reproduces every held-back M7 prediction (difference < 1e-9).
- The manifest records the split hash, package versions and file SHA-256 values.
