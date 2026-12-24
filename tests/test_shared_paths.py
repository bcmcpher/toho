"""Tests that a new constructor parameter cannot be missed by serialization or internal stages."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from toho import TohoHarmonizer, fit_federated
from toho.serialization import PARAM_SPECS, REQUIRED, model_to_state, read_params

FEATURES = ["f0", "f1", "f2"]

# A value for each parameter that differs from its default
NON_DEFAULT: dict[str, Any] = {
    "feature_cols": FEATURES,
    "site_col": ["site_id", "coil"],
    "covar_cols": ["sex"],
    "spline_cols": ["age"],
    "nuisance_cols": ["software"],
    "nuisance_spline_cols": ["iqm"],
    "nuisance_ridge_alpha": 3.0,
    "orthogonalize_nuisance": False,
    "nuisance_clip_quantiles": (0.05, 0.9),
    "nuisance_cv_groups": "coil",
    "batch_order": "given",
    "batch_min_eta2": 0.0001,
    "multibatch_strategy": "sequential",
    "batch_min_cov_relevance": 0.01,
    "subject_col": "subject_id",
    "random_slope_col": "visit",
    "lme_solver": "reml",
    "quantile_pre": True,
    "quantile_auto_min_n": 12,
    "quantile_auto_min_skew": 0.01,
    "n_quantiles": 41,
    "quantile_shrinkage_n0": 7.0,
    "cov_shrinkage": "lw",
    "mean_shrinkage": "none",
    "reference_site": {"site_id": "S1"},
    "n_knots": 5,
    "ridge_alpha": 2.0,
    "barycenter_iter": 3,
    "heteroscedastic": True,
    "scale_ridge_alpha": 4.0,
    "scale_log_clip": 0.3,
    "robust": True,
    "robust_huber_k": 1.1,
    "domain_mode": {"f0": "none"},
    "return_features_only": True,
    "on_confounded": "warn",
    "fit_only_covar_cols": ["dx"],
}

# Parameters that an internal stage gets from its caller and not from the outer model
STAGE_SPECIFIC = {"feature_cols", "site_col", "reference_site", "nuisance_cv_groups", "domain_mode"}


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 150
    site, coil = rng.integers(0, 3, size=n), rng.integers(0, 2, size=n)
    df = pd.DataFrame(rng.normal(size=(n, 3)) + 2.0 * site[:, None] - 3.0 * coil[:, None], columns=FEATURES)
    df["site_id"], df["coil"] = [f"S{i}" for i in site], [f"C{i}" for i in coil]
    df["subject_id"] = [f"P{i}" for i in rng.integers(0, 40, size=n)]
    df["age"], df["visit"], df["iqm"] = rng.uniform(20, 80, n), rng.uniform(0, 3, n), rng.normal(size=n)
    df["sex"], df["software"] = rng.choice(["F", "M"], n), rng.choice(["v1", "v2"], n)
    df["dx"] = rng.choice(["HC", "PT"], n)
    return df


def test_serialization_table_and_this_test_cover_every_constructor_parameter() -> None:
    defaults = {
        k: p.default for k, p in inspect.signature(TohoHarmonizer.__init__).parameters.items() if k != "self"
    }
    assert set(PARAM_SPECS) == set(defaults), "add the parameter to PARAM_SPECS"
    assert set(NON_DEFAULT) == set(defaults), "add the parameter to NON_DEFAULT"
    assert [k for k, v in NON_DEFAULT.items() if v == defaults[k]] == []


def test_every_parameter_survives_the_file_format() -> None:
    model = TohoHarmonizer(**NON_DEFAULT)
    written = {name: spec.write(getattr(model, name)) for name, spec in PARAM_SPECS.items()}
    assert read_params(json.loads(json.dumps(written))) == NON_DEFAULT


def test_file_without_later_parameters_gets_the_behavior_of_its_version() -> None:
    required = {k: NON_DEFAULT[k] for k, spec in PARAM_SPECS.items() if spec.if_missing is REQUIRED}
    params = read_params(required)
    assert set(params) == set(NON_DEFAULT)
    # These four differ from the constructor defaults, which are newer than the first file version
    assert params["robust"] is False
    assert params["quantile_auto_min_skew"] == 0.0
    assert params["nuisance_clip_quantiles"] is None
    assert params["mean_shrinkage"] == "none"
    with pytest.raises(KeyError, match="ridge_alpha"):
        read_params({k: v for k, v in required.items() if k != "ridge_alpha"})


@pytest.mark.parametrize("skip_all", [False, True])
def test_every_parameter_reaches_the_internal_stages(skip_all: bool) -> None:
    params = NON_DEFAULT | ({"batch_min_eta2": 1.0} if skip_all else {})
    model = TohoHarmonizer(**params).fit(_table())
    assert model.batch_stage_cols_ == ([None] if skip_all else ["site_id", "coil"])
    for idx, stage in enumerate(model.batch_stages_):
        got = stage.get_params(deep=False)
        expected = {k: v for k, v in params.items() if k not in STAGE_SPECIFIC}
        if idx > 0:  # the first stage removes the nuisance effect
            expected |= {"nuisance_cols": None, "nuisance_spline_cols": None}
        assert {k: got[k] for k in expected} == expected
        assert got["domain_mode"] == "none"
        assert got["reference_site"] == (None if skip_all else {"site_id": "S1"}.get(got["site_col"]))


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"site_col": None, "nuisance_cols": ["iqm"]},
        {"site_col": ["site_id", "coil"]},
        {"site_col": ["site_id", "coil"], "multibatch_strategy": "sequential"},
        {"subject_col": "subject_id", "fit_only_covar_cols": ["dx"], "heteroscedastic": True, "covar_cols": ["age"]},
    ],
)
def test_every_fitted_attribute_is_set_after_fit_and_load(params: dict[str, Any], tmp_path: Path) -> None:
    declared = {name for name in TohoHarmonizer.__annotations__ if name.endswith("_")}
    model = TohoHarmonizer(feature_cols=FEATURES, **params).fit(_table())
    loaded = TohoHarmonizer.load(model.save(tmp_path / "model.toho", include_subjects=True))
    for fitted in (model, loaded, *model.batch_stages_, *loaded.batch_stages_):
        assert {name for name in vars(fitted) if name.endswith("_")} == declared


def test_every_fitted_attribute_is_set_after_a_federated_fit() -> None:
    declared = {name for name in TohoHarmonizer.__annotations__ if name.endswith("_")}
    tables = {str(s): t for s, t in _table().groupby("site_id")}
    model, _ = fit_federated(tables, feature_cols=FEATURES)
    assert {name for name in vars(model) if name.endswith("_")} == declared


def test_a_refit_keeps_nothing_of_the_earlier_fit() -> None:
    table = _table()
    first = {"site_col": ["site_id", "coil"], "nuisance_cols": ["iqm"], "covar_cols": ["age"]}
    model = TohoHarmonizer(feature_cols=FEATURES, **first).fit(table)
    model.set_params(site_col="site_id", nuisance_cols=None).fit(table)
    fresh = TohoHarmonizer(feature_cols=FEATURES, covar_cols=["age"]).fit(table)
    meta, arrays = model_to_state(model)
    fresh_meta, fresh_arrays = model_to_state(fresh)
    assert meta == fresh_meta
    assert arrays.keys() == fresh_arrays.keys()
    assert all(np.array_equal(arrays[k], fresh_arrays[k]) for k in arrays)
