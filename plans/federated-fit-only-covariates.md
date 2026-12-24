# Fit-only covariates in the federated fit

Status: implemented, 2026-12-24. Closes the backlog item "`fit_federated` has no `fit_only_covar_cols`".

## Problem

`fit_federated` accepts a diagnosis only in `covar_cols`. `transform()` then restores an effect that it
computes from the label of each row, which is label leakage. Without the diagnosis, a different case mix
per site is removed as a site effect. The pooled fit solves this with `fit_only_covar_cols`.

## Finding

The sites do not need a new kind of statistic. A federated fit with the diagnosis in `covar_cols` already
gives the slopes and residual moments of the pooled fit with `fit_only_covar_cols`. If the diagnosis
slopes are then left out of the model, `transform()` agrees with the pooled fit to 3e-14. This holds with
the quantile stage off and on. Without the diagnosis, the largest difference is 0.60 (off) and 0.76 (on).
The test used 3 sites, 220 rows, 6 features, and 20%, 50% and 80% patients.

## What each site newly sends

These are more columns in the existing messages. A site sends them for a diagnosis only if the caller
lists it.

- Schema: the column type and the category names.
- Round 1: the share of each category, which gives the number of patients, and the cross-products of the
  diagnosis with the features and with the other covariates. The site totals and these cross-products
  give the feature means of patients and of controls at each site.
- Quantile exchange and Round 2: no new values. The residuals exclude the diagnosis effect.

`min_cell_n` applies to the new columns as to the others. It does not cover pairs: a site with one male
patient is accepted, and the coordinator learns that this person exists. The module docstring lists this
risk already. It matters more for a diagnosis.

## Steps

1. Raise an error if a covariate is numeric at one site and categorical at another. Today
   `build_shared_covariate_template` uses the types of the first site. With the labels `ctl` and `pat` at
   two sites and 0 and 1 at the third, the fit is accepted and all rows of the third site count as
   controls. This also affects `covar_cols`, so it gets its own commit and test.
2. Add `fit_only_covar_cols` to `federated.fit_federated` and to the class method.
   - Compute a second schema and a second template for these columns, with the existing functions.
     Numeric columns enter linearly, as in the pooled fit.
   - Append the design to the protected design in Round 1, and join the `sources` lists. The cell checks
     and the confounding check then cover it.
   - Remove the full effect from the residuals. The later rounds do not change.
   - Split the slopes, means and scales. Store the parts in `beta_`, `covariate_encoder_`,
     `fit_only_beta_` and `fit_only_encoder_`, and pass the parameter to the constructor.
   - Call `check_column_roles` on the columns. Raise an error for NumPy tables, which have no names.
3. Update the README, both docstrings, and "What each site sends" and "Remaining risks" in the module.
   Tick the backlog item.

The classes and functions of the site messages keep their signatures. `extract_site_harmonizer` already
removes the fit-only effect, and `serialization.py` already stores it.

## Acceptance tests

- Pooled (`robust=False`) and federated fits agree within 1e-10, the tolerance of the existing tests: for
  `transform()` and `fit_only_beta_`, with each quantile mode, with and without a reference site, with and
  without protected covariates, and with a numeric and a categorical fit-only column.
- `transform()` gives the same output with the diagnosis changed or absent.
- `adapt_unseen_site()` agrees between the two models. A saved and loaded model gives the same output.
- An export for one site contains no fit-only effect.
- A diagnosis category with fewer than `min_cell_n` rows at a site raises an error. A diagnosis that varies
  only between sites raises the confounding error.
- A column in two roles, a NumPy table and a mixed column type each raise an error.
- Without `fit_only_covar_cols`, the output and the payload sizes do not change.

## Decision

Pairs of categories: the risk is documented, and small pairs such as diagnosis by sex are not refused. A
pair check would refuse many small sites, it would also change fits with `covar_cols` only, and this
module is a proof of concept.

## As built

- The type check also raises an error if the sites do not list the same covariates.
- Each site sends a second schema message for the fit-only columns. It repeats the feature names.
- `fit_federated` now creates the model object first, because `check_column_roles` needs it.
- Without `fit_only_covar_cols`, the output and the payload sizes are identical to those of `b98cbb9` in
  three fits, one for each quantile mode.
- NumPy tables now raise an error if only some sites have covariates. The code review found that such a
  fit gave a model that ignored the covariate.
