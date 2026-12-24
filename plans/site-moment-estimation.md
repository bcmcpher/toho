# Site mean and covariance estimation

Status: implemented

## Problem

1. **The pooled covariance includes site offsets.** In flat mode, `BuresWassersteinMap.fit` computes
   `cov_glob` on residuals that still contain the site means. Small sites are shrunk toward this
   inflated matrix, so their maps compress them. The hierarchical path already centers within site.
2. **Site means are not shrunk.** A small site is moved by its full sample mean. A site with one
   row lands on the target mean, so its residual signal is lost. No warning is given with
   `quantile_pre=False`.

Held-out within-site variance (truth 1.0), 20 features, site-offset SD 3, 20 seeds:

| Site n | 200 | 200 | 200 | 20 | 10 | 4 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Current | 1.08 | 1.10 | 1.08 | 0.82 | 0.84 | 0.85 |
| Centered within site | 1.02 | 1.03 | 1.02 | 0.97 | 1.02 | 1.05 |

Mean squared error for the small site, current / prototype with empirical-Bayes means, 60 seeds:

| Site-offset SD | n = 1 | n = 3 | n = 10 |
| :-- | :-- | :-- | :-- |
| 0 | 1.11 / 0.00 | 0.34 / 0.00 | 0.10 / 0.00 |
| 0.3 | 1.11 / 0.10 | 0.34 / 0.08 | 0.10 / 0.05 |
| 1 | 1.11 / 0.63 | 0.39 / 0.28 | 0.13 / 0.09 |
| 3 | 1.11 / 1.10 | 0.53 / 0.34 | 0.27 / 0.10 |

The prototype corrects the mean only. The current column also includes the covariance map, so this
is a comparison of outcomes, not of the mean estimator alone.

## Requirements

- Compute `cov_glob` on within-site centered residuals, with the degrees-of-freedom correction
  that the hierarchical path uses. Do this for robust and standard estimation.
- Shrink each site mean toward the target by `tau2 / (tau2 + sigma2 / n_s)` per feature. Estimate
  `tau2` between sites and `sigma2` within sites, on training data.
- Do not shrink the reference site.
- Store `tau2` and `sigma2`, and use them in `adapt_unseen_site`.
- Warn when a site has fewer than 5 rows.
- Make the same changes in `aggregate_round2_stats`. The Ledoit-Wolf fourth-order term must be
  computed about the site mean, so the Round 2 payload changes.
- Increase the model schema version. Old models must load and give their old output.

## Acceptance tests

- Within-site variance in the first test is between 0.95 and 1.06 for every site.
- Small-site error is not larger than the current error in every cell of the second test.
- Pooled and federated fits agree to 1e-6.
- The benchmark suite is rerun, and changes in `true_R2` and site AUC are reported.

## Decisions

- 2026-12-23: changes to default numerical output are accepted at this stage.
- 2026-12-24: a lower error is worth a higher site eta² for small sites. `mean_shrinkage="none"`
  gives the old site means.
- 2026-12-24: no mean shrinkage below 3 sites, and `tau2` pooled across features below 5.

## As built

- `tau2` comes from an unbalanced one-way ANOVA. The features share the ratio `tau2 / sigma2`, not
  `tau2`, because the residuals are standardized by a variance that contains the site offsets.
- From 5 sites on, each feature has its own ratio, moderated toward the shared one with 4 prior
  degrees of freedom. Unmoderated ratios raised the error when all features had large offsets.
- With a pinned reference site, the other means shrink toward the pooled mean and not toward the
  reference. An outlying reference would otherwise pull them away from their likely true values.
- In a nested model, a site shrinks toward its finest parent. `adapt_unseen_site` does the same for a
  known parent, and does not shrink when the parent is unknown.
- A site with one row is left out of the pooled within-site covariance.
- Files use schema 0.4.0. Models of earlier versions (`.toho` and `.joblib`) give identical output.
- With `mean_shrinkage="none"`, a nested or crossed fit with large sites is identical to the earlier
  version, except for the stored pooled covariance.

Within-site variance in the first test, 20 seeds: 1.02, 1.04, 1.03, 0.97, 1.01, 1.05.

Mean squared error for the small site, before / after. Five other sites have 200 rows; 60 seeds:

| Site-offset SD | n = 1 | n = 3 | n = 10 |
| :-- | :-- | :-- | :-- |
| 0 | 0.98 / 0.00 | 0.33 / 0.00 | 0.11 / 0.00 |
| 0.3 | 0.92 / 0.09 | 0.31 / 0.08 | 0.10 / 0.06 |
| 1 | 0.90 / 0.53 | 0.33 / 0.27 | 0.13 / 0.11 |
| 3 | 0.97 / 0.91 | 0.42 / 0.34 | 0.23 / 0.11 |

Change in the benchmarks (`run_benchmarks --suite all --quick` and `triage_toho --part all`):

| Metric | Mean change | Range |
| :-- | :-- | :-- |
| `true_R2`, 21 simulated results | +0.002 | -0.001 to +0.012 |
| Site eta², 58 triage results | +0.005 | -0.005 to +0.024 (ABIDE thickness, 0.130 to 0.154) |
| Site random-forest AUC, 58 triage results | +0.010 | -0.015 to +0.080 (IXI, 0.426 to 0.505) |

The means cover only the results that changed.

## Limits

- `heteroscedastic=True` and the quantile stage remove the full sample offset of a site before this
  step, so shrinkage has almost no effect there.
