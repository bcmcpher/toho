# Identifiability and input checks

Status: implemented on `plan/identifiability-and-input-checks`, not merged

## Problem

1. **Confounded covariates are erased.** `fit_covariate_and_site_effects` leaves site intercepts
   unpenalized and puts a ridge penalty on covariates. If a covariate is a function of site, the
   site intercept absorbs its full effect. Transport then removes it. With two sites of 60, all
   controls in one and all patients in the other, the gap changed from 0.98 to 0.00. The user had
   listed `dx` as protected. `fit_warnings_` and the audit warnings were both empty.
2. **Unseen sites pass through silently.** `transform` returns their rows unharmonized.
3. **Unseen categories are encoded as the reference category silently.**
4. **Auto-detected features include unrelated columns.** With `feature_cols=None`, the unlisted
   numeric columns `age`, `target_score` and `participant` were all harmonized.

## Requirements

- `fit` tests whether each encoded covariate can be separated from site. Use the residual variance
  fraction of the covariate after projection on site and on the other covariates.
- If the fraction is numerically zero, raise `ValueError`. Name the covariate and the sites.
- If the fraction is below 0.10, emit `TohoRegimeWarning` and record it in `fit_warnings_`.
- Apply the test to every fitting path: single, hierarchical, crossed, longitudinal and federated.
- `transform` warns once per call for unseen sites and unseen categories, with row counts.
- With `feature_cols=None`, warn and list the detected columns.
- The CLI prints these warnings.

## Acceptance tests

- The two-site example raises an error. A 50% / 50% design gives no warning.
- A 95% / 5% design warns, and the output is the same as before the change.
- A diagnosis category present in only one site is accepted if that site also has other categories.
- A hierarchical model with a known parent does not warn that the site is unharmonized.

## Decisions

- 2026-12-23: complete confounding is an error, with an explicit `on_confounded="warn"` override.

- 2026-12-24: `feature_cols` is required for DataFrame input. It stays optional for arrays.

## As built

- The warning limit is 0.20, not 0.10. The requirements conflicted: a 95% / 5% design has a
  fraction of 0.19, so a limit of 0.10 gives no warning. 0.20 is a variance inflation factor of 5.
- Complete confounding is tested on combinations of covariates, not on one column at a time. This
  finds a diagnosis contrast that is lost although no single dummy column is constant.
- Multi-batch models are tested against all batch columns together. The test runs once, in the
  outer model, also for the sequential strategy.
- The federated test uses the Round 1 cross-products. No additional data leaves a site.
- Crossed models give an unseen site the mean correction of the reference level. The warning says
  this. The numerical behavior did not change.
- A saved model now records the reference category. A model saved earlier cannot tell it from an
  unseen category, so it gives no category warning.
- Site-free mode (`site_col=None`) has no confounding test.

Changes after code review (2026-12-24):

- Partial confounding is tested per source covariate, not per encoded column. The columns of a spline
  basis hid each other's confounding. The result is the same for a covariate with one column.
- Round 1 sends the site mean of the covariates and cross-products centered on it. This replaces the
  uncentered cross-products, with the same payload size. Round 1 files from earlier code do not load.
- `extract_site_harmonizer()` clears `fit_warnings_`, because the messages describe other sites.
- `fit()` marks the model as not fitted until it succeeds. A rejected refit cannot be used.
- Sequential models record the training levels of skipped batch columns, to report unseen ones.
- A pickled or `.joblib` model from earlier code raises an error that asks for a refit.

Changes after the second code review (2026-12-24):

- If the covariates have more independent encoded columns than within-site degrees of freedom, the joint
  test always finds confounding. `fit()` then tests each covariate alone and warns about the row count.
- `transform()` accepts a `sites` mapping that omits a batch column skipped at fit.
- `extract_site_harmonizer()` keeps no quantile data of other sites when the quantile stage skipped
  `site_id`, and it removes the names of skipped sites and of another `reference_site`.
