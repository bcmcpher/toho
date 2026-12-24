# Refactor 2: stage structure

Status: planned on `plan/refactor-stage-structure`, 2026-12-24. Waits for sign-off on the
[decisions](#decisions).

## Problem

`estimator.py` holds input handling, fitting, transport, serialization and the table API in 3,487
lines. Measured on `4c45148`:

- `transform` and `inverse_transform` list the same steps in opposite order. `adapt_unseen_site`
  lists them a third time, and `_unmap_jacobian` a fourth time. These lists can drift apart.
- The loop over the stages of a multi-batch model occurs three times.
- `fit_federated`, `_from_state` and the three paths of `fit` each set about 49 fitted attributes by
  hand. Two are already missed: a federated model and a loaded model have no `fit_only_encoder_` and
  `fit_only_beta_` of their own. A class default hides this.
- `TohoHarmonizer().__sklearn_tags__().transformer_tags` is `None`.

## Decisions

Each line gives the recommended answer. The first one changes a requirement of the first version of
this spec.

1. **Steps are views and are not stored.** The first version asked for stage objects with `to_state`
   and `from_state`, stored in the model. The recommended design builds the list of steps from the
   fitted attributes at each call. The attributes (`bw_map_`, `beta_` and others) stay the only copy
   of the fitted values. Plots, diagnostics, `extract_site_harmonizer` and `adapt_unseen_site` read or
   change them. Stored steps would be a second copy, and current `.joblib` files do not have them.
   The component classes already have `to_state` and `from_state`, so the file format does not change.
2. **Import `harmonize_table` from `toho`, not from `toho.estimator`.** It moves to `table.py`, which
   imports the estimator. All names in `toho.__all__` stay.
3. **Fix two calibration errors after the refactor, each in its own commit.** See
   [Behavior corrections](#behavior-corrections). The second one is new.

## Design

### Modules

| Module | Content |
| :-- | :-- |
| `estimator.py` | `TohoHarmonizer`: parameters, fitting, public methods |
| `inputs.py` | Input resolution, label checks, batch topology. A `ResolvedInputs` dataclass replaces the tuple of eight values |
| `steps.py` | The steps, the function that lists them, and the inverse Jacobian |
| `serialization.py` | `_PARAM_SPECS`, schema version, model to state and state to model |
| `table.py` | `harmonize_table` |
| `_warnings.py` | `TohoRegimeWarning`, which several of these modules need |

`toho.estimator` still exports `TohoRegimeWarning` and `TohoHarmonizer`. Warning filters and
`.joblib` files refer to these paths. `save` and `load` stay methods and call `serialization.py`.

### Steps

A step has `forward(values, rows)` and `inverse(values, rows)`. `rows` holds the context of each row:
labels, parent labels, covariate design, covariate and subject effects, and nuisance effect.
`Undo(step)` swaps the two methods. A model with one site column has this list:

1. Remove covariate and subject effects.
2. Remove the nuisance effect.
3. Remove site offsets and divide by the predicted scale (heteroscedastic models).
4. Quantile map.
5. Standardize.
6. Bures-Wasserstein map.
7. `Undo` of step 5.
8. Multiply by the predicted scale. The site offsets stay removed.
9. `Undo` of step 1. The nuisance effect stays removed.

`transform` runs the list forward. `inverse_transform` runs it in reverse. A multi-batch model has an
outer list: the joint mean model, then one step per internal harmonizer.

Two parts do not fit a plain list:

- **New subjects.** Their effect depends on all their rows. The inverse finds it by solving through
  steps 2 to 8. So the context is complete before the list runs, and the solver receives steps 2 to 8.
- **The Jacobian.** The solver needs it in the form diagonal, matrix, diagonal. It stays one function
  in `steps.py`, next to the steps. A new test compares it with finite differences of the list.

`adapt_unseen_site` uses the same steps. It registers the new site in a step, then runs that step
forward before it calibrates the next one.

### Fitted attributes

One function sets every fitted attribute to a neutral value. `fit`, `fit_federated` and the loader
call it first, then set only what differs. A new attribute then needs one entry.

## Work order

Commit after each task. Run the comparison, ruff, mypy and pytest before each commit.

1. **Extend `benchmarks/compare_revisions.py`, then record the reference from `main`.** Add these
   cases, which it does not cover now: `fit_only_covar_cols`; files saved without subjects; site
   exports; small sites; `overwrite=True` for a site of 25 rows or more. Also record the file name to
   which each warning points. Code that moves to another function changes the stack level.
2. Move code without other changes: `_warnings.py`, `table.py`, `serialization.py`, `inputs.py`.
3. Add the function for fitted attributes. Use it in `fit`, `fit_federated` and the loader.
4. Add `steps.py`. Use it in `transform` and `inverse_transform`, then in `adapt_unseen_site`.
5. Join the repeated stage code of the crossed and sequential paths in `_fit_multibatch`.
6. Swap the base classes. Remove code that is no longer used.
7. Run the code review and fix the findings.
8. Make the two behavior corrections.
9. Update `Status` lines of finished specs, and add "As built" here.

Do not rewrite the methods in `transport.py` or `longitudinal.py`.

## Behavior corrections

These change output on purpose, so they come after the refactor is shown to change nothing.

1. **Knot spread.** `QuantileBarycenterMap.adapt_site` does not shrink the knot spread, but `fit`
   does. Use one function for both. With a reference site, `fit` shrinks toward the barycenter and
   `adapt_site` toward the reference. The model does not store the barycenter, so this stays.
2. **Old knots after `overwrite=True`.** If a site is calibrated again with fewer than
   `quantile_auto_min_n` rows, or with `allow_quantile=False`, its old quantile knots stay active. The
   new covariance map assumes that there are none. In a simulated case with 20 rows, output differed
   by up to 6.2 feature units from the same calibration under a new name. Feature means were off by
   about 2. Remove the old knots in these cases.

## Acceptance tests

- `compare_revisions check` reports no difference from `main` above 1e-12 for every mode after tasks
  2 to 7. Messages, warning locations and saved metadata are also the same.
- A model file from each older schema version (0.1.0, 0.1.1, 0.2.0, 0.2.1, 0.3.0, 0.3.1, 0.4.0, 0.5.0)
  gives the same output as with `main`. Write the files with the old revisions in worktrees. Do this
  once, and do not commit the files.
- A `.joblib` file from `main` loads and gives the same output.
- Models from `fit`, `fit_federated` and `load` have the same set of fitted attributes, in every mode.
- `transformer_tags` is not `None` (scikit-learn 1.6 or later). `set_output` and `clone` still work.
- Every step passes a forward and inverse round trip.
- A site calibrated twice gives the same output as the same data under a new name.

## Risks

- Floating-point order can change when steps are regrouped. The 1e-12 limit shows this. If a mode
  fails, restore the old order of operations. Do not raise the limit.
- Warnings from `fit` about small sites point to `estimator.py`, not to the line of the user. The
  refactor keeps this, because it must change nothing. It can be fixed later.
