# Refactor 2: stage structure

Status: proposed. Do this last, after the other specs are merged.

## Problem

`estimator.py` holds input handling, fitting, transport, serialization and the table API in one
class of about 2,500 lines. `transform` and `inverse_transform` list the same steps in opposite
order, so they can drift apart. `fit_federated` sets about 45 fitted attributes by hand, so a new
attribute in `fit` can be missed there.

## Requirements

- Represent each step as a stage object with `forward`, `inverse`, `to_state` and `from_state`.
  The fitted model is a list of stages. `inverse_transform` runs the list in reverse.
- Pooled and federated fitting both build the model through one assembly function.
- Move input resolution, serialization and `harmonize_table` to their own modules. Keep the
  public imports from `toho` unchanged.
- Swap the base classes of `TohoHarmonizer`, so scikit-learn reports transformer tags.
- Remove code that the earlier specs made redundant.
- Do not rewrite the methods in `transport.py` or `longitudinal.py`.

One behavior correction is related but separate: `QuantileBarycenterMap.adapt_site` does not
shrink the knot spread, but `fit` does. Fix it in its own commit, with its own test.

## Acceptance tests

- The mode list and the 1e-12 limit from [refactor-shared-paths](refactor-shared-paths.md) apply.
  Take new reference outputs first, because `site-moment-estimation` changes them on purpose.
- Models saved with every released schema version load and give their old output.
- `TohoHarmonizer().__sklearn_tags__().transformer_tags` is not `None`.
- A pooled model and a federated model have the same set of fitted attributes.
