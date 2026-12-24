# Unseen-subject harmonization in longitudinal mode

Status: implemented on `plan/unseen-subject-harmonization`, 2026-12-24

## Problem

With `subject_col`, the covariance maps are estimated on residuals after subject effects are
removed. For a subject that was not in training, `transform` sets the subject effect to zero. The
map for within-subject noise is then applied to between-subject biology.

Test: 120 subjects with 3 visits, 80 for training. Between-subject SD is 1. Site noise SD is 0.2,
0.4 and 0.8. R² against the truth, mean of 15 seeds:

| Design | Mode | Training subjects | Unseen subjects |
| :-- | :-- | :-- | :-- |
| nested in site | `ridge_blup` | 0.73 | 0.26 |
| nested in site | `reml` | 0.73 | 0.12 |
| nested in site | no `subject_col` | 0.69 | 0.66 |
| crossed | `ridge_blup` | 0.77 | 0.69 |
| crossed | no `subject_col` | 0.75 | 0.73 |

In the nested case, unseen-subject variance is 3.86 at the quietest site and 0.61 at the noisiest.
The training and test features therefore have different distributions in cross-validation.

## Requirements

- For an unseen subject, predict the random effect from that subject's own rows. Use the frozen
  variance components, slopes and site effects. No test information enters the fitted state.
- Support random slopes and one-visit subjects.
- `inverse_transform` must recover the input. The predicted effect depends on the raw rows, so
  define how it is recovered. Solve this before other work, because it can change the design.
- Correct the docstrings that present `u = 0` as a safety property.

## Evidence for the approach

A prototype with REML variance components raised nested unseen-subject R² from 0.12 to 0.70. A
mean-only correction gave 0.67. The crossed design and random slopes were not prototyped.

## Acceptance tests

- Nested unseen-subject R² is at least that of the cross-sectional mode in the test above.
- Crossed unseen-subject R² does not decrease.
- Results for one subject do not depend on which other subjects are in the call.
- Training-subject output does not change.

## Decisions

1. Accepted: the output of a new subject depends on which of its visits are in the call. The
   documentation tells users to pass all visits together.
2. `ridge_blup` stays the default. Both solvers give the same result in the test above. `reml` is
   better by up to 0.02 in R² when subjects differ little. `ridge_blup` is better by 0.07 to 0.08 when
   a new site is calibrated with one visit per subject. A different default would also change the
   output of training subjects.

## As built

- The effect of a new subject is the same prediction that `fit()` makes for a training subject. It uses
  the frozen variance ratio, slopes and site effects. Training rows under new subject names thus give
  the training output.
- Inverse: with residual `r`, a harmonized row is `h = map(r) + Z u`, and `u` is a function of `r` and
  `u`. This gives one equation in `u` for each subject. Newton's method solves it. One step is exact
  without a quantile stage. The inverse raises an error if a subject does not converge. It needs the
  same visits as the `transform()` call. With many tied values and a quantile stage, 2,400 simulated
  fits gave no failure, and the largest error was 6e-8. Without ties, it is about 1e-12.
- A visit at an unknown site passes through unchanged. It is not used to predict the effect of the
  subject, because its site offset is unknown. In a nested model, a new site with a known parent uses
  the mean site effect of that parent. In a multi-batch model, this holds for an unknown level in any
  batch column. If a subject has no other visits, the later stages do use these visits.
- `adapt_unseen_site()` estimates the site effect and the new subjects' effects together. Residuals of
  calibration subjects are rescaled to the variance that the training design implies. Without this, one
  visit per subject gave very small residuals, and the map enlarged the noise.
- Without subject IDs, each row is a subject with one visit. With random slopes, slope values are now
  also necessary for new subjects.
- Files use schema 0.5.0. A model of an earlier version gives its earlier output, and a warning if a
  subject is new.

## Results

R² against the truth, 15 seeds, before / after. This is a new simulation with the design above and 6
features, so the values differ from the first table. Results of training subjects are unchanged.

| Design | No `subject_col` | `ridge_blup`, new subjects | `reml`, new subjects |
| :-- | :-- | :-- | :-- |
| nested | 0.695 | 0.386 / 0.744 | 0.258 / 0.742 |
| crossed | 0.758 | 0.718 / 0.777 | 0.719 / 0.777 |
| nested, random slopes | 0.750 | 0.564 / 0.785 | 0.605 / 0.788 |
| crossed, random slopes | 0.796 | 0.669 / 0.800 | 0.745 / 0.793 |
| nested, half of subjects with one visit | 0.674 | 0.619 / 0.729 | 0.468 / 0.727 |
| nested, new subjects with one visit | 0.697 | 0.393 / 0.690 | 0.266 / 0.691 |
| crossed, new subjects with one visit | 0.748 | 0.709 / 0.736 | 0.710 / 0.733 |

In the nested design, the variance of new subjects is 1.38 at the quietest site and 1.27 at the
noisiest (`ridge_blup`). Before, it was 3.94 and 0.63.

R² after calibration of a new site, 20 seeds, before / after:

| Design | Calibration subjects | No `subject_col` | `ridge_blup` | `reml` |
| :-- | :-- | :-- | :-- | :-- |
| nested | 5 | 0.673 | 0.643 / 0.795 | 0.612 / 0.791 |
| nested | 20 | 0.870 | 0.768 / 0.890 | 0.732 / 0.889 |
| crossed, one visit each | 5 | 0.645 | 0.738 / 0.715 | 0.722 / 0.648 |
| crossed, one visit each | 20 | 0.736 | 0.702 / 0.811 | 0.684 / 0.727 |

## Limits

- With one visit per new subject, results are 0.01 below the mode without `subject_col`.
- When subjects differ little (between-subject SD 0.1, within-subject SD 0.5), results are 0.108 without
  `subject_col`, 0.100 / 0.078 with `ridge_blup` and 0.106 / 0.102 with `reml` (nested, before / after).
- With 5 calibration subjects of one visit in a crossed design, results are lower than before.
- One visit cannot separate noise from the subject effect. Such calibration data do not show whether a
  new site is noisier than the others.
