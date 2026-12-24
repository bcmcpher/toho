# Backlog

Known issues without a spec, highest priority first. Each was checked on `72a5777`, 2026-12-24. Give
an item its own branch when work starts. Write a spec first if the item is marked "needs a spec". Tick
the item in the commit that fixes it.

## Behavior

- [ ] **A prediction target in `nuisance_cols` or `nuisance_spline_cols` is not detected.**
  `fit(X, y)` raises an error if `y` is in `covar_cols` or `spline_cols`, but not for these two.
  `transform` subtracts an effect that it computes from the label of each row, so the features contain
  the label.
  - Evidence: pure noise, 20 features, 400 rows, 30 seeds. A classifier trained and tested on
    transformed held-out rows has a mean AUC of 0.558 (standard error 0.013), or 0.616 (0.014) with
    `nuisance_ridge_alpha=1e-3`. Without the label it is 0.508 (0.011).
  - Start: `check_target` in `inputs.py`, and its call in `estimator.py`. The error text must also fit
    nuisance columns.
  - Done when: `fit` raises an error that names the column, for tables and for a `nuisance` array.

- [ ] **`fit_federated` has no `fit_only_covar_cols`.** A federated user cannot protect a diagnosis
  that differs between sites without the risk of label leakage. Needs a spec, because the sites must
  send more statistics and the disclosure checks must cover them.
  - Start: `federated.py`, and `_fit_only_effect` in `estimator.py`.
  - Done when: pooled and federated fits agree within the tolerance of the existing federated tests.

- [ ] **`mean_shrinkage="eb"` is off for some models.** These are models with an active heteroscedastic
  or quantile stage, and crossed models. An earlier stage has removed the full site means there, so
  small sites are still over-corrected. For the first two, a warning says so if a site is small. Needs a
  spec, because the output changes.
  - Start: `mean_shrinkage` in `estimator.py`, and the notes in
    [site-moment-estimation](site-moment-estimation.md).
  - Done when: small sites keep the expected share of their mean in these models too.

## Messages and documentation

- [ ] **Warnings from `fit` point to `estimator.py`.** They must point to the line of the user.
  - Start: the `warnings.warn` calls with `stacklevel=2` in the fitting code of `estimator.py`.
  - Done when: a test checks the file name for `fit`, `fit_transform`, and crossed and sequential fits.
    `benchmarks/compare_revisions.py` then reports the new locations as message differences.

- [ ] **The README says that `orthogonalize_nuisance=True` "guarantees zero attenuation".** The
  [design review](design-review.md) found that this holds only on training rows, before
  out-of-distribution damping. State that limit.

## Housekeeping

- [ ] **`uv.lock` is out of date.** `uv lock --check` fails. Run `uv lock`. CI does not use the lock
  file, so it does not show this. Consider a check in CI.

- [ ] **The slide deck is not rebuilt after the latest changes.** Follow `docs/slides/README.md`. The
  output is not in git, so only changes to the scripts need a commit.
