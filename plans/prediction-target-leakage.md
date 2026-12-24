# Prediction-target leakage

Status: proposed

## Problem

For a site with map `A`, the output is `A x + (I - A) C beta`, apart from constants. The second
term contains the covariates of the row being transformed. If the prediction target is in
`covar_cols`, each held-out row receives a function of its own label.

Test: features are pure noise, labels are random, and four sites have SD 0.5, 1, 2 and 3. There
are 30 training and 30 test rows per site, and 20 features. Mean held-out AUC over 40 seeds:

| `reference_site` | Label in `covar_cols` | Same, test labels shuffled | Label not used |
| :-- | :-- | :-- | :-- |
| lowest-variance site | 0.616 ± 0.009 | 0.502 | 0.501 |
| none (barycenter) | 0.460 ± 0.008 | 0.504 | 0.501 |
| highest-variance site | 0.409 ± 0.008 | 0.501 | 0.501 |

The bias can go in either direction. The README quickstart protects `diagnosis` and states that
pipelines have zero test leakage. A user who combines the two gets this error.

## Requirements

- Add `fit_only_covar_cols`. These columns take part in estimating the site effects and the other
  slopes. Their effect is not subtracted or restored in `transform`, for training or test rows.
- `transform` does not require these columns to be present.
- When `fit` receives `y`, and `y` equals a column in `covar_cols` or `spline_cols`, raise an
  error that names `fit_only_covar_cols`. A scikit-learn `Pipeline` already passes `y` to `fit`.
- Save and load the new parameter. Add it to the CLI.
- Correct the README claim, and show the safe pattern for a prediction task.

## Acceptance tests

- In the test above, AUC with `fit_only_covar_cols=["dx"]` is 0.50 within sampling error for all
  three reference choices.
- Changing the label of a held-out row does not change its harmonized features.
- With site and diagnosis partly confounded, site effects are still estimated without bias.
- `inverse_transform` stays exact.

## Open decisions

1. Is the `y` match an error or a warning? Recommended: error.
2. Without restoration, `A` also rescales the diagnosis effect. Accept this, or offer a
   mean-only mode for prediction? Recommended: accept and document it.
