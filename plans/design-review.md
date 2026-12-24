# Design review, 2026-12-23

Reviewed at `25dc226`. Each finding below was reproduced on synthetic data with known truth.
Each spec needs sign-off before implementation. Its `Status` line gives its current state.

## Findings with a spec

| Order | Spec | Problem | Evidence |
| :-- | :-- | :-- | :-- |
| 1 | [identifiability-and-input-checks](identifiability-and-input-checks.md) | A covariate confounded with site is erased with no warning | Diagnosis gap 0.98 becomes 0.00; no warning from fit or audit |
| 2 | [prediction-target-leakage](prediction-target-leakage.md) | A label in `covar_cols` leaks into held-out features | AUC 0.616 on pure noise; 0.502 when test labels are shuffled |
| 3 | [unseen-subject-harmonization](unseen-subject-harmonization.md) | Longitudinal mode distorts subjects that were not in training | Nested design, R² 0.26 (`ridge_blup`) or 0.12 (`reml`); cross-sectional mode gives 0.66 |
| 4 | [site-moment-estimation](site-moment-estimation.md) | Small sites are over-corrected in mean and variance | One-row site keeps none of its signal; small-site variance is 0.82 to 0.85 (truth 1.0) |
| 5 | [federated-disclosure](federated-disclosure.md) | "Aggregate" payloads can contain raw subject values | One subject's full feature row recovered exactly |
| 6 | [audit-grouping](audit-grouping.md) | The audit reports site signal that does not exist | Random-forest site AUC 0.998 with no site effect |

Specs 1 and 2 come first because they give wrong scientific conclusions silently, and their checks
are small. Spec 4 changes numerical output for most users, so it needs a schema version increase.

## Order of work

Two refactors change structure only. They stay separate from the specs that change behavior.

1. `identifiability-and-input-checks`
2. [refactor-shared-paths](refactor-shared-paths.md)
3. Three tracks that can run at the same time, each in its own worktree:

   | Track | Specs, in order | Main files |
   | :-- | :-- | :-- |
   | A | `prediction-target-leakage`, then `unseen-subject-harmonization` | `estimator.py`, `longitudinal.py` |
   | B | `site-moment-estimation`, then `federated-disclosure` | `transport.py`, `federated.py` |
   | C | `audit-grouping` | `diagnostics.py`, `benchmarks/` |

4. [refactor-stage-structure](refactor-stage-structure.md)

Specs in one track edit the same code, so they run in sequence. The tracks still share the CLI,
`harmonize_table` and the schema version. Merge one branch at a time, and rebase the others.
Tracks A and B both change longitudinal output. After the second of them merges, rerun the
acceptance tests of both.

## Smaller findings without a spec

`refactor-shared-paths` and `refactor-stage-structure` cover the first five of these.
Open issues are in the [backlog](backlog.md).

- `estimator.py` is 2,928 lines. `transform`, `inverse_transform` and `adapt_unseen_site` each
  repeat the residualization steps. The stage constructor call occurs three times, and each copy
  must list every parameter by hand. A list of stage objects with `forward` and `inverse` would remove this.
- `fit_federated` sets about 45 fitted attributes by hand. A new attribute in `fit` can be missed there.
- `TohoHarmonizer(BaseEstimator, TransformerMixin)` has the base classes in the wrong order for
  scikit-learn tags. `__sklearn_tags__().transformer_tags` is `None`. Swap them.
- `QuantileBarycenterMap.adapt_site` does not shrink the knot spread, but `fit` does. The same
  site gets a different map from each route.
- There is no CI. Tests, lint and strict typing pass only when someone runs them locally.
- The README says "zero test leakage" and "guarantees zero attenuation". Specs 2 and 3 show the
  first is conditional. The second holds only on training rows, before out-of-distribution damping.

## Checked, no problem found

- With no label in `covar_cols`, held-out AUC on noise is 0.50.
- Partial confounding (up to 95% / 5%) leaves the covariate effect unbiased, with more variance.
- `robust="auto"` activates on ordinary heavy-tailed data (t with 5 degrees of freedom), not only
  on gross outliers. It did not increase the residual site gap in the two cases tested.

## Limits

The evidence is synthetic, with 15 to 60 seeds for most results. The candidate fixes were
prototyped outside the package in one scenario each. `plotting.py` and `simulation.py` were not reviewed.
