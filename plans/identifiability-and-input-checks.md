# Identifiability and input checks

Status: proposed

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

## Open decisions

1. Error or warning for complete confounding? Recommended: error, with an explicit
   `on_confounded="warn"` override.
2. Require `feature_cols` instead of warning? Recommended: require it. There is no release yet.
