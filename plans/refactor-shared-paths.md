# Refactor 1: shared residualization and parameter paths

Status: implemented on branch `plan/refactor-shared-paths`. See [As built](#as-built).

## Problem

The next specs add parameters and change how covariate and subject effects are removed. Today each
such change must be repeated by hand:

- `_transform_single_site_array`, `_inverse_transform_single_site_array` and `adapt_unseen_site`
  each contain the residualization steps. The two fitting paths contain a version of them too.
- `_fit_multibatch` builds internal stages in three places. Each lists its parameters by hand.
- A new parameter must be added to the constructor, `_to_state`, `_from_state`, `harmonize_table`
  (three signatures) and the CLI.

## Requirements

- One helper removes covariate, subject and nuisance effects, and one helper restores them.
  `transform`, `inverse_transform` and `adapt_unseen_site` use them.
- One method builds an internal stage. It copies parameters from `get_params()` and accepts
  overrides, so a new parameter reaches every stage without an edit.
- The site-free stage currently omits some parameters. Record each omission, and keep it only if
  it changes output.
- One table defines how each parameter is written and read, with its default for older files.
- Add CI: ruff, strict mypy and pytest, on the oldest and newest supported Python versions.
- Make no change to numerical output, warnings, error messages or the file format.

## Acceptance tests

- Reference outputs are saved before the first edit, for these modes: single, hierarchical,
  crossed, sequential, longitudinal (both solvers), nuisance, site-free, heteroscedastic,
  quantile, domain link and federated. They cover `transform`, `inverse_transform` and
  `adapt_unseen_site`. The refactored code matches them to 1e-12.
- A test compares constructor parameters with the serialization table, and fails if one is missing.
- Models saved before the refactor load and give the same output.

Generate the reference arrays from a fixed seed in the test session, or compare against the old
revision in a worktree. Do not commit result files.

## As built

- `_row_effects()` and `_nuisance_effect()` predict the effects of each row. `_remove_effects()` and
  `_restore_effects()` apply them. `transform`, `inverse_transform` and `adapt_unseen_site` use them.
- `_fit_effects()` holds the covariate and subject fit that the site and site-free paths repeated.
- `_new_stage()` builds every internal stage from `get_params()`.
- `_PARAM_SPECS` defines how a `.toho` file stores each parameter.
- `tests/test_shared_paths.py` fails if a parameter is missing from the table or from a stage.
- `benchmarks/compare_revisions.py` compares two revisions. Use it again for the later specs that
  must not change a mode, and for `refactor-stage-structure`.

### Parameters that internal stages omitted

No omission changed the output, so none is kept. Stages now get the value of the outer model. The
only visible effect is that a saved multi-batch model records these values for its stages.

| Stage | Omitted before | Why the output does not change |
| :-- | :-- | :-- |
| All | `batch_order`, `batch_min_eta2`, `batch_min_cov_relevance`, `on_confounded` | Only the outer model uses them |
| Sequential | `multibatch_strategy` | The stage has one batch column |
| Site-free | The four parameters above, `multibatch_strategy`, and all quantile, covariance, barycenter and log-scale parameters | The stage removes only nuisance effects |

A stage still does not get `reference_site`, `nuisance_cv_groups` and `domain_mode` from the outer
model. The caller passes the first two in another form. The outer model applies the domain link.

### Differences from the requirements

- CI runs mypy on the newest Python only. On Python 3.10, the last supported numpy has incomplete
  type stubs, and mypy reported about 500 errors before this change too. The mypy setting
  `python_version = "3.10"` still checks the code against Python 3.10.
- CI installs the newest dependencies and does not use `uv.lock`, which is out of date: it lacks
  `matplotlib`.
- A new parameter still needs an edit in `harmonize_table` and the CLI. The requirements do not
  cover these two.
