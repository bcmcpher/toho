# Federated disclosure and equivalence

Status: proposed

## Problem

The module states that zero subject rows are shared. The only control is a site minimum of 5 rows.

1. **Rare categories expose a row.** Round 1 sends `C^T X`. If one subject has a category, that
   line of the matrix is the subject's full feature vector. It was recovered with zero error.
2. **Quantile knots expose values.** 101 knots from 30 rows are linear interpolations of the sorted
   data. 28 of the 30 values were recovered to 1e-16 for the feature tested.
3. **Spline bounds are exact.** The schema step sends the true minimum and maximum, such as the age
   of the oldest participant.
4. **Pooled and federated defaults differ.** The docstring claims equivalence to pooled `fit`. The
   federated path forces `robust=False`, but pooled uses `"auto"`. On clean t-distributed data
   (3 sites of 200) the mean absolute difference was 0.06 and the maximum was 1.5. The rules
   for `quantile_pre="auto"` also differ.
5. **Longitudinal model files contain subject IDs** and one effect vector per subject. This applies
   to all saved models, not only federated ones.
6. **Site exports do not support all models.** `extract_site_harmonizer()` rejects nested and
   longitudinal models. Before it did, the export held the statistics of every parent batch, such
   as another vendor with one hospital, or the subject IDs and effects of every site.

## Requirements

- Add `min_cell_n`, default 5. A site must not send a cross-product for a category with a smaller
  non-zero count, or with a smaller non-zero complement. State the category in the local error only.
- Limit the number of quantile knots by site size, so each interval covers at least `min_cell_n` rows.
- Let the user supply spline bounds. Otherwise, round them outward before sending.
- Use one shared function for the quantile rule. Record in the report that estimation is not robust.
- `save(include_subjects=False)` writes no subject IDs or subject effects.
- `extract_site_harmonizer()` supports nested models: keep only the parent batches of the site at
  each level. It also supports longitudinal models: keep only the subjects and the effect of the
  site. Record the sites of each subject at fit, because the model does not store them now.
- Replace "zero subject rows" and "privacy-preserving" with a list of what is sent and the
  remaining risks. These include differencing between repeated fits, and combinations of categories.

## Acceptance tests

- A category with one member is refused before any payload is created.
- The value-recovery test above fails to recover order statistics at n = 30.
- Pooled `fit(robust=False)` and `fit_federated` agree to 1e-6 where knots and bounds are the same.
- A file saved without subjects contains no subject ID.
- A site export of a nested or longitudinal model names no other site, parent batch or subject, and
  gives the same output as the full model for that site.

## Decisions

- 2026-12-23: the federated module is a proof of concept, not a vetted deployment. Label it
  experimental in the README and the module docstring. Secure aggregation and differential privacy
  are out of scope. A real deployment needs a separate review by a privacy specialist.

## Open decisions

1. What should `save` do by default? Recommended: exclude subjects, because a shared model rarely
   needs them. This changes later output for returning subjects, so `load` must report it.
