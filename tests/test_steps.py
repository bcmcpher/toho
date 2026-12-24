"""Tests of the step list that `transform()`, `inverse_transform()` and calibration share."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from toho import TohoHarmonizer
from toho.inputs import ResolvedInputs, resolve_inputs
from toho.steps import batch_steps, inverse_jacobian, model_steps, run_forward, run_inverse, site_steps

FEATURES = ["f0", "f1", "f2"]
MODES: dict[str, dict[str, Any]] = {
    "plain": {},
    "quantile": {"quantile_pre": True},
    "heteroscedastic": {"heteroscedastic": True, "covar_cols": ["age"]},
    "everything": {
        "site_col": ["vendor", "site_id"],
        "heteroscedastic": True,
        "quantile_pre": True,
        "covar_cols": ["age"],
        "nuisance_cols": ["iqm"],
        "subject_col": "subject_id",
    },
    "site_free": {"site_col": None, "nuisance_cols": ["iqm"]},
}


def _table(seed: int = 0, n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    site, coil = rng.integers(0, 4, size=n), rng.integers(0, 2, size=n)
    age, iqm = rng.uniform(20, 80, n), rng.normal(size=n)
    x = (rng.gamma(2.0, 1.0, size=(n, 3)) - 2.0) * np.exp(0.01 * (age - 50.0))[:, None]
    x = x @ (np.eye(3) + 0.3 * rng.normal(size=(3, 3))) * (1.0 + 0.3 * site[:, None])
    df = pd.DataFrame(x + site[:, None] - 2.0 * coil[:, None] + 0.4 * iqm[:, None], columns=FEATURES)
    df["site_id"], df["coil"] = [f"S{i}" for i in site], [f"C{i}" for i in coil]
    df["vendor"] = [f"V{i // 2}" for i in site]
    df["subject_id"] = [f"P{i}" for i in rng.integers(0, 60, size=n)]
    df["age"], df["iqm"] = age, iqm
    return df


def _resolve(model: TohoHarmonizer, table: pd.DataFrame) -> ResolvedInputs:
    return resolve_inputs(
        model, table, sites=None, covars=None, nuisance=None, subjects=None, random_slopes=None, is_fit=False
    )


@pytest.mark.parametrize("mode", list(MODES))
def test_each_step_and_the_list_invert(mode: str) -> None:
    table = _table()
    model = TohoHarmonizer(feature_cols=FEATURES, **MODES[mode]).fit(table)
    inputs = _resolve(model, table)
    rows, steps = model._rows(inputs), model_steps(model)
    values = inputs.x
    for step in steps:
        after = step.forward(values, rows)
        np.testing.assert_allclose(step.inverse(after, rows), values, atol=1e-8)
        values = after
    np.testing.assert_allclose(run_inverse(steps, values, rows), inputs.x, atol=1e-8)
    np.testing.assert_allclose(values, model.transform(table)[FEATURES].to_numpy(), atol=1e-12)


@pytest.mark.parametrize("strategy", ["auto", "sequential"])
def test_each_outer_step_inverts(strategy: Any) -> None:
    table = _table()
    model = TohoHarmonizer(
        feature_cols=FEATURES, site_col=["site_id", "coil"], multibatch_strategy=strategy, covar_cols=["age"]
    ).fit(table)
    inputs = _resolve(model, table)
    rows, steps = model._batch_rows(inputs), batch_steps(model)
    assert len(steps) == len(model.batch_stages_) + (strategy == "auto")
    values = run_forward(steps, inputs.x, rows)
    np.testing.assert_allclose(run_inverse(steps, values, rows), inputs.x, atol=1e-8)


@pytest.mark.parametrize("mode", list(MODES))
def test_jacobian_agrees_with_finite_differences_of_the_steps(mode: str) -> None:
    model = TohoHarmonizer(feature_cols=FEATURES, **MODES[mode]).fit(_table())
    inputs = _resolve(model, _table(seed=1, n=40))
    rows, steps = model._rows(inputs), site_steps(model)
    values = run_forward(steps, model_steps(model)[0].forward(inputs.x, rows), rows)
    got = inverse_jacobian(model, values, rows).of_rows(np.arange(len(values)))
    size = 1e-7
    for j in range(len(FEATURES)):
        change = size * np.eye(len(FEATURES))[j]
        high, low = (run_inverse(steps, values + sign * change, rows) for sign in (1.0, -1.0))
        slope = (high - low) / (2.0 * size)
        # A knot of the quantile map between the two points makes the difference quotient useless
        smooth = np.abs(slope - got[:, :, j]).max(axis=1) < 1e-4
        assert np.mean(smooth) > 0.95


def test_scikit_learn_sees_a_transformer() -> None:
    table = _table()
    model = TohoHarmonizer(feature_cols=FEATURES, covar_cols=["age"], return_features_only=True)
    if hasattr(model, "__sklearn_tags__"):  # scikit-learn 1.6 or later
        assert model.__sklearn_tags__().transformer_tags is not None
    copied = clone(model).set_output(transform="pandas").fit(table)
    out = copied.transform(table)
    assert list(out.columns) == FEATURES
    np.testing.assert_array_equal(out.to_numpy(), model.fit(table).transform(table))
