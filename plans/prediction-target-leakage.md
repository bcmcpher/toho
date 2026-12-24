# Prediction-target leakage

Status: implemented on branch `plan/prediction-target-leakage`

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

## Decisions

- 2026-12-24: a match between `y` and a protected covariate is an error.
- 2026-12-24: `A` also rescales the diagnosis effect. This is accepted and documented. There is no
  mean-only mode.

## As built

- The site statistics, quantile maps and nuisance slopes are fitted on residuals without the fit-only
  effect. `transform` leaves this effect in the data. This applies to every mode: flat, nested, crossed,
  sequential, longitudinal and site-free.
- With nuisance columns, the effects are fitted a second time after the nuisance effect is known.
  Without this step, the fit-only effect takes up a part of a correlated nuisance effect.
- The stored random effect of a training subject does not contain the subject's own fit-only values. The
  site statistics are estimated first, with effects that are adjusted for these values. The random
  effects are then computed again without the adjustment, with the same variance components. Two training
  subjects that differ only in the label get the same output.
- The nuisance slopes ignore directions that the covariates explain almost completely.
- The `y` check also finds relabeled categories and linearly rescaled values. It does not find a target
  that is only derived from a covariate.
- `adapt_unseen_site` uses the fit-only columns if the calibration data have them, and warns if not. Rows
  with a missing or unseen value get the training average. The fitted effect is therefore stored in the
  model file, but `extract_site_harmonizer` removes it. The schema version did not change.
- The audit in `harmonize_table` and the CLI adjusts for the fit-only columns as covariates.
- `fit_federated` does not have the parameter. Array covariates are rejected with it.

Mean held-out AUC over 40 seeds in the test above, with standard errors:

| `reference_site` | `covar_cols` | `fit_only_covar_cols` | Label not used |
| :-- | :-- | :-- | :-- |
| lowest-variance site | 0.612 ± 0.009 | 0.502 ± 0.008 | 0.501 ± 0.008 |
| none (barycenter) | 0.461 ± 0.008 | 0.502 ± 0.008 | 0.501 ± 0.008 |
| highest-variance site | 0.414 ± 0.009 | 0.502 ± 0.008 | 0.501 ± 0.008 |

With 20% to 80% patients per site and a true patient effect of 1.0, the largest remaining site
difference is 0.12 in flat mode. It is 0.62 if the diagnosis is ignored, and 0.10 if it is protected.
The patient effect after harmonization is 1.00.

## Limits

- In longitudinal mode, all rows of a subject must be in one fold, because its rows resemble each other.
- If covariates explain a nuisance column completely, its effect stays in the data, with a warning.
- Numeric fit-only columns enter linearly.
- A target in `nuisance_cols` also leaks, and is not checked.
