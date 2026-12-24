# Site mean shrinkage in the other models

Status: specified, not implemented. Covers the backlog item "`mean_shrinkage="eb"` is off for some
models". It continues [site-moment-estimation](site-moment-estimation.md).

## Problem

`mean_shrinkage="eb"` moves a small site by only a part of its sample offset, because the rest is
probably noise. It works only if the Bures-Wasserstein stage is the first stage that sees the site means.

1. **Heteroscedastic and quantile models.** An earlier stage removes the full sample offset. A site with
   one row then lands on the target mean. The federated fit with quantiles has the same gap.
2. **Crossed models.** The backlog says that the joint mean model removes the full offset here too. That
   is not correct for small levels. This is a separate bug, and it must be fixed first.

### The bug in crossed models

The joint mean model is a `ContinuousNuisanceModel` with its default outlier guard. The guard reduces the
predicted effect of a row that is far from the average row. All rows of a rare batch level are far from it.
The guard acts on the whole row, so it also reduces the effects of the other batch columns.

In the test below, one site has 1 to 40 rows. The guard multiplies the effect of its rows by 0.08 to 0.48.
These rows keep 46% to 92% of the coil effect, which is the same at all sites and well estimated. If the
site column has no covariance stage, nothing removes the rest.

## Evidence

All tests use a prototype outside the package. Five sites have 200 rows, and one small site has `n`. There
are 20 features, the noise SD is 1, and each cell is the mean of 40 seeds. The value is the mean squared
error of new rows of the small site, relative to the mean of the five large sites.

Now / with shrinkage:

| Model | Offset SD | n = 1 | n = 3 | n = 10 | n = 40 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Heteroscedastic | 0 | 1.095 / 0.091 | 0.318 / 0.038 | 0.100 / 0.013 | 0.027 / 0.005 |
| | 0.3 | 1.095 / 0.181 | 0.318 / 0.106 | 0.100 / 0.062 | 0.027 / 0.025 |
| | 1 | 1.095 / 0.606 | 0.318 / 0.260 | 0.100 / 0.100 | 0.028 / 0.030 |
| | 3 | 1.094 / 0.983 | 0.318 / 0.312 | 0.102 / 0.105 | 0.043 / 0.045 |
| `quantile_pre=True` | 0 | 0.998 / 0.050 | 0.429 / 0.035 | 0.146 / 0.029 | 0.044 / 0.017 |
| | 0.3 | 0.996 / 0.138 | 0.429 / 0.132 | 0.146 / 0.095 | 0.045 / 0.041 |
| | 1 | 0.979 / 0.525 | 0.429 / 0.345 | 0.146 / 0.143 | 0.046 / 0.048 |
| | 3 | 0.935 / 0.848 | 0.429 / 0.419 | 0.148 / 0.150 | 0.061 / 0.063 |
| `quantile_pre="auto"`, skewed data | 0 | 0.976 / 0.170 | 0.340 / 0.038 | 0.100 / 0.009 | 0.068 / 0.037 |
| | 0.3 | 0.976 / 0.267 | 0.340 / 0.118 | 0.100 / 0.061 | 0.068 / 0.066 |
| | 1 | 0.976 / 0.653 | 0.340 / 0.284 | 0.100 / 0.099 | 0.071 / 0.073 |
| | 3 | 0.976 / 0.909 | 0.340 / 0.333 | 0.102 / 0.105 | 0.087 / 0.089 |

Crossed model with a coil effect of 1. Now / guard off / guard off with shrinkage:

| Offset SD | n = 1 | n = 3 | n = 10 | n = 40 |
| :-- | :-- | :-- | :-- | :-- |
| 0 | 0.218 / 0.961 / 0.022 | 0.194 / 0.341 / 0.012 | 0.166 / 0.105 / 0.006 | 0.073 / 0.024 / 0.002 |
| 0.3 | 0.311 / 0.961 / 0.119 | 0.274 / 0.341 / 0.093 | 0.215 / 0.105 / 0.059 | 0.104 / 0.024 / 0.022 |
| 1 | 1.234 / 0.961 / 0.584 | 0.993 / 0.341 / 0.280 | 0.314 / 0.105 / 0.101 | 0.088 / 0.026 / 0.027 |
| 3 | 1.472 / 0.961 / 0.929 | 0.581 / 0.341 / 0.336 | 0.293 / 0.106 / 0.108 | 0.124 / 0.040 / 0.042 |

- Shrinkage lowers the error most for the smallest sites and small offsets. With a large offset and 10 or
  more rows, it raises the error by at most 0.003.
- With the guard off, no coil effect is left. The error of a very small site with a small offset then
  rises until shrinkage is added. Release the two changes together.

The prototype did not test robust estimates, nested columns, a reference site, a model with both a
heteroscedastic and a quantile stage, or a crossed column with parent columns.

## Design

**Fit all stages as now. Then correct the stored offset in the first stage that removes it.**

1. Compute the site means and the within-site variance on the residuals before these stages.
2. Estimate the between-site variance and the shrunk means with the existing functions
   `estimate_between_site_variance` and `shrink_site_mean`. Let `d = sample mean - shrunk mean`.
3. Subtract `d` from the offset that the first stage stores for the site:

| First stage that removes the offset of the site | Change |
| :-- | :-- |
| Heteroscedastic | `scale_site_offsets_[s] -= d` |
| Quantile, site has knots | `site_knots_[s] -= d` |
| Quantile, site was skipped | `bw_map_.site_means_[s] -= d / resid_scale_` |
| Joint mean model of a crossed fit | shrink the level effects in `theta_` |

The later stages stay as they were fitted on fully aligned data, so they do not remove `d` again. The steps
of `transform()` and `inverse_transform()` do not change, and the inverse stays exact. In the prototype the
round trip was correct to 1e-7. Shrinking before the later stages are fitted does not work: they would
remove the rest of the offset.

### Rules

- The reference site is not shrunk. The prior mean, the limit on the step, and the minimum of 3 sites and
  10 within-site degrees of freedom are those of the Bures-Wasserstein stage.
- In a nested model, a site shrinks toward its finest parent. Move the estimate of the shrunk parent means
  out of `BuresWassersteinMap.fit` into a function that both paths use. Do not copy it.
- Robust fits use the robust site means and variances, as now.
- `mean_shrinkage="none"` turns off shrinkage in all models.

### Crossed models

- Build the joint mean model with `clip_quantiles=None`, which turns off the guard. Do this also with
  `mean_shrinkage="none"`, because it is a bug fix. Nuisance models keep the guard.
- Shrink the levels of one batch column at a time. Replace the number of rows by the effective number
  `1 / (v + 1 / N)`. `v` is the design part of the sampling variance of the centered level effect, and `N`
  is the total number of rows. With one batch column this is the number of rows.
- A level shrinks toward zero, or toward its parent if the column has parent columns. A column with fewer
  than 3 levels is not shrunk.
- The model stores differences between levels. Shrinkage can therefore move all rows by the same small
  constant. This does not affect comparisons between sites.

### Calibration of a new site

`adapt_unseen_site()` must apply the same rule. Store the prior mean and the two variances, in the units of
the residuals before the first stage. For a crossed model, store them for each batch column, and use them in
the internal stage that adapts the new level.

With `overwrite=True`, a crossed level can already have an effect in the joint mean model. That model removes
this effect before the internal stage runs. Apply the rule to the total offset: add the stored effect back,
shrink, then subtract the stored effect from the mean that the stage stores. Otherwise the level is shrunk
twice, and too much of its offset is removed.

Increase the model schema version. Old files must load and
give their old output. `extract_site_harmonizer` must remove the new fields, as it does for `tau2_` now.

### Federated fit

The sites send nothing new. The Round 1 message gives the mean and the within-site sum of squares of the
residuals at each site, after the slopes are known. Only the coordinator changes.

## Steps

Each step is one commit with its tests. Do all of them on one branch.

1. Turn off the guard in the joint mean model.
2. Move the estimate of the site and parent means into a shared function. The output must not change.
3. Shrink in heteroscedastic and quantile models, and in `adapt_unseen_site()`. Update the file format and
   the site export.
4. Shrink in the federated fit with quantiles.
5. Shrink in crossed models, and in their `adapt_unseen_site()`.
6. Remove `MEAN_SHRINKAGE_OFF_MESSAGE`. Update the README, the docstrings, the limits in
   `site-moment-estimation.md` and the backlog. Replace the tests that expect no shrinkage.

## Acceptance tests

The `small_site_*` presets of `simulate_cohort` generate the cohorts, and `benchmarks/small_sites.py` measures
the error and the share of the coil effect that is left. In that script the coils are balanced at the small
site, so leftover coil effects mostly cancel in its site error. Its crossed errors are therefore not
comparable with the table above. Judge the coil effect by the share that is left.

- **Error:** in every cell of both tables, the error with shrinkage is at most 0.005 above the error with
  `mean_shrinkage="none"`. For an offset SD of 0.3 or less and `n` of 3 or less, it is below half of it.
- **Crossed bug:** rows of a site with 1, 3, 10 and 40 rows keep less than 5% of the coil effect.
- **Large offsets:** an offset of 3 in one feature is removed to below 0.3 at a site with 10 rows, for each
  model type.
- **Untested cases:** the error rule also holds for robust fits, nested columns, a reference site, both
  stages together, and a crossed column with parents. If a case fails, stop and report it.
- **Reference site:** its rows do not change where that holds now.
- **Inverse:** `inverse_transform()` restores the input within 1e-7 for each model type.
- **New site:** in heteroscedastic and quantile models, calibration with the rows of a training site gives
  that site the stored offset of the fit, within the tolerance of the frozen target. In crossed models,
  a calibrated small level meets the error rule.
- **Recalibration:** in a crossed model, `overwrite=True` with the training rows of a small level removes the
  same total offset as the fit, within the tolerance of the frozen target.
- **Federated:** the pooled and federated fits agree within 1e-10 for quantile fits in which all sites send
  all their quantiles. The payload sizes do not change.
- **No change elsewhere:** `transform()` gives identical output for models with only the Bures-Wasserstein
  stage, and for heteroscedastic and quantile models with `mean_shrinkage="none"`.
- **Old files:** files of schema 0.5.0 and earlier give identical output.
- **Benchmarks:** compare with `main` using `benchmarks/compare_revisions.py`. Report the changes in
  `true_R2`, site eta² and site AUC. Site eta² can rise for small sites, as accepted on 2026-12-24.

## Decisions for the review of this spec

1. **Default.** Recommended: `"eb"` stays the default and now applies to all models, so default output
   changes for small sites. The alternative is a new option value, which keeps two behaviors to maintain.
2. **Crossed models: one column at a time, or all together.** Recommended: one column at a time, because it
   uses the existing functions. A joint mixed model is more exact if batch columns are strongly
   confounded, but it needs a new solver.
3. **Scope.** Recommended: one branch for all steps. Step 1 can go first alone if the crossed bug is urgent,
   but the error of sites with 1 to 3 rows and small offsets then rises until step 5.
