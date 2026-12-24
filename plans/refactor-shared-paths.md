# Refactor 1: shared residualization and parameter paths

Status: proposed. Do this after `identifiability-and-input-checks` and before all other specs.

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
