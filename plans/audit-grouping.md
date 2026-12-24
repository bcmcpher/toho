# Audit validity for repeated measures

Status: implemented and merged to `main`, 2026-12-24

## Problem

`audit_harmonization` splits rows, not subjects. When subjects have several rows in one site, the
classifier learns subject identity and reports it as site signal. Test: 60 subjects with 5 rows
each, sites assigned at random, no site effect. The site AUC was 0.784 for logistic regression and
0.998 for random forest. The correct value is about 0.5.

Commit `3724fae` fixed this in the benchmark scripts. The package function still has the error.

The audit also uses data that the harmonizer was fitted on. Its "OOS" label describes only the
classifier, so a good result does not show that the maps generalize.

## Requirements

- Add `subject_col` to `audit_harmonization` and to `toho audit`. Pass it from `harmonize_table`
  and from `toho fit-transform`.
- With `subject_col`, use group-aware folds for the site, covariate and nuisance scores.
- If there are too few subjects per class, return `None` and a warning, not a row-level score.
- Move the grouped scoring helpers from `benchmarks/` into the package, and import them there.
- Rename the output text so it states that harmonization was fitted on the same rows.
- Report the covariate-adjusted eta² first when covariates are given.

## Acceptance tests

- In the test above, both AUC values are between 0.35 and 0.65, averaged over 10 seeds.
- A real site effect still gives an AUC above 0.9.
- Results without `subject_col` do not change.

## Decision

2026-12-24: add an audit that refits the harmonizer in each fold, as a separate function.

## As built

- `src/toho/_scoring.py` holds the shared folds and scores. `benchmarks/` imports them.
  `grouped_oos_site_rf_auc` now uses stratified grouped folds, so its values change slightly
  (0.869 to 0.866 and 0.849 to 0.852 in two checks).
- A score needs 3 subjects in each site or category, and 10 subjects for a numeric covariate.
  It also needs every site or category in each training fold. If not, it is `None` with a warning.
- A missing subject ID is an error.
- The report has two new fields. `cv_unit` is `row` or `subject`. `fit_scope` tells which rows the
  harmonizer was fitted on. `toho audit` cannot know this, so its text is conditional.
- The JSON keys `oos_site_*` keep their names, although the summary text no longer says "OOS".
- Measured over 10 seeds without a site effect: AUC 0.484 (logistic regression) and 0.519 (random
  forest) with subject folds, 0.658 and 0.959 with row folds. With a site effect: 0.997 and 0.991.
- Output without `subject_col` is byte-identical to `9413ca5` on 24 audits, except the two new
  fields and the summary text.
- `audit_with_refit(df, harmonizer)` in `src/toho/refit_audit.py` fits one copy per fold. Eta² and
  covariance distance are fold means over held-out rows, because pooling the folds would cancel the
  errors. A fold with too few rows is left out, and the value is `None` if no fold remains. The
  adjusted eta² takes its slopes from the training rows.
- The refit audit gives two site AUC values. `oos_site_*` trains on harmonized training rows, whose
  site means are already removed, so it stays near 0.5 even if new rows keep an offset.
  `held_out_site_*` is cross-validated within the held-out rows and shows that offset. With few
  held-out rows it is noisy and underestimates it, and it needs 3 subjects (or 2 rows) of each site
  in a fold. The table gives mean logistic regression AUC for 3 sites with offset SD 2 (12 seeds).
  "Fresh rows" scores 60 new rows per site. "Exact" subtracts the true site means:

  | Site n | Features | `oos_site` | `held_out_site` | Fresh rows | `held_out_site`, exact |
  | :-- | :-- | :-- | :-- | :-- | :-- |
  | 15 | 20 | 0.500 | 0.647 | 0.840 | 0.526 |
  | 15 | 50 | 0.502 | 0.685 | 0.910 | 0.486 |
  | 30 | 20 | 0.500 | 0.582 | 0.705 | 0.488 |
  | 30 | 50 | 0.500 | 0.624 | 0.789 | 0.465 |
  | 60 | 50 | 0.500 | 0.586 | 0.683 | 0.476 |
  | 100 | 50 | 0.500 | 0.592 | 0.605 | 0.503 |

- Grouped folds permute the subject codes instead of `shuffle=True`, which does not stratify
  correctly in scikit-learn 1.7 and earlier (27 of 300 tables lost a 3-subject site from a
  training fold in 1.3.2 and 1.7.2, none after the change).
- `audit_with_refit` raises an error if a site cannot be in each training fold. It is a Python
  function only, with no CLI command.
- Limit: a covariate that the harmonizer reads in `transform` leaks into its own score. The report
  warns about this. `prediction-target-leakage` adds the parameter that avoids it.
- Limit: eta² still counts rows, so repeated measures raise its chance level.
