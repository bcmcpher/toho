# Backlog

Known issues, highest priority first. Each was checked on `72a5777`, 2026-12-24. Give
an item its own branch when work starts. Write a spec first if the item is marked "needs a spec". Tick
the item on the branch that fixes it.

## Behavior

- [x] **A prediction target in `nuisance_cols` or `nuisance_spline_cols` is not detected.** Fixed 2026-12-24.
  `fit(X, y)` raises an error that names the column, for tables and arrays. A target that is only
  derived from a nuisance column is not detected, as for covariates.

- [x] **`fit_federated` has no `fit_only_covar_cols`.** Fixed 2026-12-24. The pooled and federated fits
  agree within 1e-10. See [the plan](federated-fit-only-covariates.md).

- [ ] **Crossed models keep batch effects at small sites.** Found 2026-12-24. The outlier guard of the joint
  mean model reduces the correction for all rows of a rare batch level. In a simulation, rows of a site
  with 1 to 40 rows kept 46% to 92% of the coil effect. Step 1 of
  [the spec](mean-shrinkage-other-stages.md).

- [ ] **`mean_shrinkage="eb"` is off for some models.** These are models with an active heteroscedastic
  or quantile stage, and crossed models. The first two remove the full sample offset of a small site. For
  these, a warning says so if a site is small. Specified in
  [mean-shrinkage-other-stages](mean-shrinkage-other-stages.md), not implemented.
  - Done when: small sites keep the expected share of their mean in these models too.

## Messages and documentation

- [x] **Warnings from `fit` point to `estimator.py`.** Fixed 2026-12-24.
  All `TohoRegimeWarning` messages now go through `warn_user` in `_warnings.py`. It skips the frames
  of `toho`, scikit-learn and joblib. `refit_audit.py` still re-issues the warnings of other
  packages with a fixed stack level.

- [x] **The README says that `orthogonalize_nuisance=True` "guarantees zero attenuation".** Fixed 2026-12-24.
  The README, the docstrings and the slide text state the limit.

## Housekeeping

- [x] **`uv.lock` is out of date.** Fixed 2026-12-24. CI was removed on 2026-12-24, so check the lock file
  by hand with `uv lock --check`.

- [ ] **`test_site_export_names_nothing_from_elsewhere` fails on some platforms.** Found 2026-12-24. The case
  `nested_longitudinal-True` failed on the GitHub runners, but the export looks correct locally. The test
  searches the raw bytes for the vendor name `GE`. The probable cause is a chance match of these two
  bytes in float data. This is not confirmed.

- [ ] **The slide deck is not rebuilt after the latest changes.** Follow `docs/slides/README.md`. The
  output is not in git, so only changes to the scripts need a commit.
