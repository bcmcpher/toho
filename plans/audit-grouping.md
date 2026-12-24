# Audit validity for repeated measures

Status: proposed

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

## Open decision

Add an option that refits the harmonizer in each fold? It gives an honest estimate and costs one
fit per fold. Recommended: yes, as a separate function, after the grouping fix.
