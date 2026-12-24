# Federated disclosure and equivalence

Status: implemented on `plan/federated-disclosure`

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

- 2026-12-24: `save` leaves out subject IDs and effects by default, and `load` gives a warning.

## As built

- **Small cells.** The schema step checks each category, including the reference category. Round 1 checks
  every design column: at least `min_cell_n` rows must differ from the most common value, and no row may give
  more than 80% of the sum of squares. `sources` adds the omitted category and the omitted spline column to
  the check.
- **Splines, not in the original problem list.** The first and last spline columns are zero outside one segment.
  One old participant then exposes a row, as a rare category does. The site refuses, and the error gives
  the remedies. In simulations with one site and its own rounded bounds, the refused part was:

  | Rows | 20 | 30 | 50 | 100 | 300 |
  |---|---|---|---|---|---|
  | Ages uniform in 18-80 | 58% | 14% | 2% | 0% | 0% |
  | Ages normal, 45 ± 15 | 87% | 71% | 50% | 32% | 11% |

  At the refused sites, the features of one person were estimated with a mean error of 0.3 SD. The site mean
  gives 0.8 SD. With normal ages and `spline_bounds` of 25 to 65, 8% of sites with 50 rows were refused, and
  none with 100.
- **Quantiles.** At least `min_cell_n` rows lie between two quantiles and outside the first and last one. A
  site with 30 rows sends 5. The coordinator interpolates them to the shared grid, linearly in the normal
  score. A site with fewer than `4 * min_cell_n` rows skips the stage, with a warning. The stage is off if fewer
  than two sites can send quantiles, or if `quantile_pre="auto"` and the reference site cannot.
- **Bounds.** Rounded outward to a multiple of 1, 2 or 5 times a power of 10, or given in `spline_bounds`.
- **Quantile rule.** `resolve_quantile_rule`, `max_skew_excess` and `QuantileBarycenterMap.set_site_knots`
  serve both fits.
- **Saved models.** The rule applies to `.toho` and `.joblib`. The CLI has `--include-subjects`. A model from an
  earlier version, which cannot predict new subjects, raises an error unless subjects are included.
- **Site exports.** The model now records the sites of each subject and the parents of each site. Models from
  earlier versions raise an error that asks for a refit.
- `min_cell_n=0` turns the category, column and quantile limits off.

## Results

- The tests recover a row from a rare category, and 28 of 30 values from 101 quantiles, with the limits off.
  With the default limits, the site refuses in the first case, and no value is recovered in the second.
- Pooled `fit(robust=False)` and `fit_federated` agree to 1e-10 for sites of 520 to 700 rows, with all limits on.
- A file without subjects gave the stored output to 1e-14 in 26 combinations of mode and design, when the
  call had all visits.
- Cost of the quantile limit: at 6 sites of about 60 rows the output changed by a median of 0.03 SD (95th
  percentile 0.15). In simulations of skewed data, the remaining difference between sites rose from 0.202 to
  0.209 for sites of 30 to 300 rows, and from 0.266 to 0.293 for sites of 30 rows.
- Pooled output is unchanged in all 32 pooled modes of `compare_revisions`.

## Limits

- A category that the caller codes as numeric columns is checked column by column, without its omitted level.
- The 80% limit is for one person. Two to four people far from all others are not detected.
- An export keeps the category names of all sites, because the model does not record which site has which.
- A file without subjects cannot invert output that the model gave for only some visits of a subject.
- An export of a training subject's other site: if that subject later has a row at the exported site, the
  export predicts the effect and the full model uses the stored one.
- A quantile can still be the exact value of one person. The remaining risks are in the docstring of
  `toho.federated`.
