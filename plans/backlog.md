# Backlog

Known issues without a spec, highest priority first. Each was checked on `72a5777`, 2026-12-24. Give
an item its own branch when work starts. Write a spec first if the item is marked "needs a spec". Tick
the item on the branch that fixes it.

## Behavior

- [x] **A prediction target in `nuisance_cols` or `nuisance_spline_cols` is not detected.** Fixed 2026-12-24.
  `fit(X, y)` raises an error that names the column, for tables and arrays. A target that is only
  derived from a nuisance column is not detected, as for covariates.

- [ ] **`fit_federated` has no `fit_only_covar_cols`.** A federated user cannot protect a diagnosis
  that differs between sites without the risk of label leakage. Needs a short plan, not a spec: the
  existing statistics are sufficient. See [the plan](federated-fit-only-covariates.md).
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

- [x] **Warnings from `fit` point to `estimator.py`.** Fixed 2026-12-24.
  All `TohoRegimeWarning` messages now go through `warn_user` in `_warnings.py`. It skips the frames
  of `toho`, scikit-learn and joblib. `refit_audit.py` still re-issues the warnings of other
  packages with a fixed stack level.

- [x] **The README says that `orthogonalize_nuisance=True` "guarantees zero attenuation".** Fixed 2026-12-24.
  The README, the docstrings and the slide text state the limit.

## Housekeeping

- [x] **`uv.lock` is out of date.** Fixed 2026-12-24. CI now runs `uv lock --check`.

- [ ] **The slide deck is not rebuilt after the latest changes.** Follow `docs/slides/README.md`. The
  output is not in git, so only changes to the scripts need a commit.
