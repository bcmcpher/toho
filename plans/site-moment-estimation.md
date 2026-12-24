# Site mean and covariance estimation

Status: proposed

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

## Open decisions

1. Shrunk means leave part of a small site's offset in place, so its site eta² can rise. Is the
   lower error worth this? Recommended: yes, with `mean_shrinkage="none"` for the old behavior.
2. With fewer than about 5 sites, `tau2` is poorly estimated. Recommended: use the unshrunk mean
   below 3 sites and pool `tau2` across features below 5.
