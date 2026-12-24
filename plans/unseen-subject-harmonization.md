# Unseen-subject harmonization in longitudinal mode

Status: proposed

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

## Open decisions

1. A subject's output will depend on which of their visits are in the call. Accept this?
   The alternative is a second set of maps for total variance, which is row-independent but was
   not prototyped. Recommended: accept, with a documented requirement to pass all visits together.
2. Should `ridge_blup` stay the default? Its variance components are approximate, and this change
   relies on them more. Recommended: decide after comparing both solvers.
