# Data card

*Checked 17 Nov 2026; processing sections added 27 Nov 2026. The source of truth for URLs and hashes is `src/glaucoma_outlook/data/registry.py`.
Each fetched dataset also gets `data/raw/<key>/PROVENANCE.json` (licence, citation, hashes, date).*

## Datasets

| | UWHVF | Rotterdam (RODREP) | GRAPE | Harvard-GDP |
|---|---|---|---|---|
| **Role** | Training + internal CV | External validation | Exploratory only | Optional M12 |
| **Device** | Humphrey 24-2 (SITA / Full Threshold) | Humphrey 24-2 Full Threshold | Octopus G1 (61 pts) | OCT RNFLT + HFA 24-2 MD/TD |
| **Size** | 28,943 tests · 3,871 patients · 7,428 eyes | 4,863 tests · 139 patients · both eyes, ~10 yr | 263 eyes · 144 patients | 1,000 patients |
| **Population** | Everyone tested at one US academic clinic, 1998–2018 | Glaucoma patients in a prospective cohort (Rotterdam Eye Hospital) | Glaucoma patients (Zhejiang, 2015–22) | Harvard ophthalmology patients |
| **Labels** | None (rule-based proxies built by us) | None (IOP included) | VF progression | Glaucoma + progression (rule-based) |
| **Licence** | BSD-3-Clause | Research use only (original RODREP terms unreachable; mirror repo is MIT) | CC0-1.0 | **CC BY-NC-ND 4.0**: non-commercial, no clinical decisions |
| **Access** | Automatic (GitHub, commit `0c07384`) | Automatic from the Li et al. 2023 mirror (commit `604e557`), needs `--accept-licence` | Automatic (figshare file 41670009) | Automatic, needs `--accept-licence`. 9.5 GB images optional |
| **Consent / ethics** | IRB-approved extraction, de-identified, consent waived by IRB | per source publication | per source publication | per source publication |

## Citations
- **UWHVF:** Montesano G, Chen A, Lu R, Lee CS, Lee AY. UWHVF: A Real-World, Open Source Dataset of Perimetry Tests From the Humphrey Field Analyzer at the University of Washington. *Trans Vis Sci Tech* 2022;11(1):2.
- **Rotterdam:** Bryan SR, Vermeer KA, Eilers PH, Lemij HG, Lesaffre EM. Robust and censored modeling and prediction of progression in glaucomatous visual fields. *IOVS* 2013;54(10):6694–6700. Files obtained from the mirror of Li Y et al., *TVST* 2023;12(6):27 (github.com/lcapacitor/glaucomatous-longitudinal-vf-simulator).
- **GRAPE:** Huang X et al. GRAPE: A multi-modal dataset of longitudinal follow-up visual field and fundus images for glaucoma management. *Scientific Data* 2023. doi:10.1038/s41597-023-02424-4.
- **Harvard-GDP:** Luo Y, Shi M, Tian Y, Elze T, Wang M. Harvard Glaucoma Detection and Progression. *ICCV* 2023, pp. 20471–20482.

## Known biases and limits (these carry into every result)
- **No public dataset follows healthy members of the public until glaucoma develops.** "At-risk" therefore means *already monitored* (suspect, ocular hypertension, fellow eye), never the general population.
- UWHVF has no diagnoses, IOP or OCT. Every label we use is constructed from the fields themselves.
- UWHVF gender is missing or "O" for about 19 % of rows. It is kept as **unknown**, never imputed.
- All four sources are single-centre (US, Netherlands, China, US), so geographic and ethnic generalisation is unproven. Harvard-GDP is the only one with race labels.
- GRAPE uses a different perimeter and grid, so it gives a feasibility check, not validation.

## How the data are processed (`outlook reproduce`)
| Step | UWHVF | Rotterdam |
|---|---|---|
| **Harmonise** (M2) | 28,943 tests kept. 12 ages < 5 yr set missing; sex unknown for 916 patients (kept as unknown) | 4,863 tests. Left eyes mirrored to the right-eye layout; THRESHOLD −1 → 0 dB (35,539 points); IOP −1 → missing (603); age days → years |
| **Exclude** (M3) | 29 tests with mean TD > +10 dB (no eye lost) | none |
| **Median tests / follow-up per eye** | 3 tests / 2.5 yr | 18 tests / 9.3 yr |
| **Onset cohort** (no confirmed loss, ≥ 3 tests of history) | 792 eyes / 538 patients / 181 converters / 2,008 landmark rows | 60 eyes / 56 patients / 24 converters / 541 rows |
| **Progression cohort** (confirmed loss, ≥ 3 tests from entry) | 1,714 eyes / 1,127 patients | 240 eyes / 139 patients |
| **Role** | 85 % of patients → 5 development folds; 15 % (581 patients) → locked test set | external test only |

- Every eye uses one 24-2 layout (right eye, blind spots 26 and 35 empty). `mtd` is the mean TD
  of the 52 tested points, computed the same way for both datasets. Rotterdam's device MD is
  kept separately: it is weighted and is not the same quantity.
- The schema (pandera) checks ranges, blind spots, 52 points per test and increasing times.
- Labels come from the field-loss rule (`MODEL_CARD.md` §1). A label is negative only if a later
  test shows the eye still free of loss past the horizon; otherwise it is censored.
- Splits are by patient (both eyes together), seeded, and stored with a SHA-256 checked on
  every load (`data/splits/uwhvf_v1.json`).
- **Demo eyes** in the UI (`demo_eyes.json`) come only from the locked test set and carry a
  hashed patient id, never the dataset's ids.
- Counts are written by the code to `harmonise_report.json` and `cohort_report.json`.
- **Not used for any result:** GRAPE (different perimeter) and Harvard-GDP (single visit; M12).

## Rotterdam: where the files come from
- The official site, rodrep.com, is offline as of 17 Nov 2026: broken TLS plus a bot gate that never completes. Its original licence page can no longer be read.
- The three original release files (`Patients`, `VisualFields`, `VFPoints`) are redistributed in the repository of a peer-reviewed paper (Li et al. 2023), which cites Bryan et al. 2013.
- The contents match the published cohort: 139 patients, both eyes, 4,863 tests × 54 points, Full Threshold, with IOP.
- We use the files **for research only**, cite the original authors, and ask for explicit acknowledgement (`--accept-licence`).
- If RODREP comes back online, re-check its terms and switch the URLs. The hashes must stay the same.
- Columns: `AGE` is in **days**; `IOP = -1` means missing; `SITE` is OD/OS.
- The mirror's derived `RT_dataset.csv` is **not** used.
