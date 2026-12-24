"""Tests that a new constructor parameter cannot be missed by serialization or internal stages."""

from __future__ import annotations

import inspect
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from toho import TohoHarmonizer
from toho.estimator import _PARAM_SPECS, _REQUIRED, _read_params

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
    assert set(_PARAM_SPECS) == set(defaults), "add the parameter to _PARAM_SPECS"
    assert set(NON_DEFAULT) == set(defaults), "add the parameter to NON_DEFAULT"
    assert [k for k, v in NON_DEFAULT.items() if v == defaults[k]] == []


def test_every_parameter_survives_the_file_format() -> None:
    model = TohoHarmonizer(**NON_DEFAULT)
    written = {name: spec.write(getattr(model, name)) for name, spec in _PARAM_SPECS.items()}
    assert _read_params(json.loads(json.dumps(written))) == NON_DEFAULT


def test_file_without_later_parameters_gets_the_behavior_of_its_version() -> None:
    required = {k: NON_DEFAULT[k] for k, spec in _PARAM_SPECS.items() if spec.if_missing is _REQUIRED}
    params = _read_params(required)
    assert set(params) == set(NON_DEFAULT)
    # These four differ from the constructor defaults, which are newer than the first file version
    assert params["robust"] is False
    assert params["quantile_auto_min_skew"] == 0.0
    assert params["nuisance_clip_quantiles"] is None
    assert params["mean_shrinkage"] == "none"
    with pytest.raises(KeyError, match="ridge_alpha"):
        _read_params({k: v for k, v in required.items() if k != "ridge_alpha"})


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
