"""Unit tests for TohoHarmonizer sklearn estimator, covariates, guardrails, and serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from toho import BWOTHarmonizer, CovariateDesignEncoder, TohoHarmonizer, TohoRegimeWarning


def _make_synthetic_cohort(
    n_per_site: int = 60,
    n_sites: int = 3,
    n_features: int = 6,
    seed: int = 123,
) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []
    fcols = [f"roi_{j}" for j in range(n_features)]
    w_age = rng.normal(0.0, 0.35, size=n_features)
    w_age2 = rng.normal(0.0, 0.25, size=n_features)
    w_sex = rng.normal(0.0, 0.5, size=n_features)
    w_dx = rng.normal(0.0, 0.6, size=n_features)

    for s_idx in range(n_sites):
        age = rng.uniform(10.0, 70.0, size=n_per_site)
        age_z = (age - 40.0) / 15.0
        sex = rng.choice(["F", "M"], size=n_per_site)
        sex_num = (sex == "M").astype(np.float64)
        dx = rng.binomial(1, 0.45, size=n_per_site)

        # Site-specific mean, scale, skewness, and covariance rotation
        rot = rng.normal(size=(n_features, n_features))
        cov_factor = 0.5 * np.eye(n_features) + 0.35 * (rot @ rot.T) / n_features
        noise = rng.normal(size=(n_per_site, n_features)) @ cov_factor
        if s_idx == 1:
            noise = np.sign(noise) * (np.abs(noise) ** 1.25)
        site_shift = rng.normal(loc=s_idx * 1.5, scale=0.6, size=n_features)

        bio = (
            age_z[:, None] * w_age[None, :]
            + (age_z**2)[:, None] * w_age2[None, :]
            + sex_num[:, None] * w_sex[None, :]
            + dx[:, None] * w_dx[None, :]
        )
        x = bio + noise * (1.0 + 0.3 * s_idx) + site_shift[None, :]
        df_s = pd.DataFrame(x, columns=fcols)
        df_s["site_id"] = f"Site_{s_idx}"
        df_s["age"] = age
        df_s["sex"] = sex
        df_s["diagnosis"] = dx
        rows.append(df_s)

    return (pd.concat(rows, ignore_index=True), fcols)


def test_bspline_encoder_matches_sklearn_spline_transformer() -> None:
    rng = np.random.default_rng(5)
    df_tr = pd.DataFrame({"age": rng.uniform(10.0, 60.0, size=80), "sex": rng.choice(["F", "M"], size=80)})
    # Include out-of-range ages to test linear extrapolation parity
    df_te = pd.DataFrame({"age": np.array([2.0, 15.0, 35.0, 58.0, 75.0]), "sex": ["F", "M", "F", "X", "M"]})

    enc = CovariateDesignEncoder(covar_cols=["age", "sex"], spline_cols=["age"], n_knots=4).fit(df_tr)
    c_tr = enc.transform(df_tr)
    c_te = enc.transform(df_te)
    assert c_tr is not None and c_te is not None

    # Compare spline block directly against sklearn SplineTransformer + StandardScaler
    st = SplineTransformer(n_knots=4, degree=3, include_bias=False, extrapolation="linear")
    sc = StandardScaler()
    sk_tr = sc.fit_transform(st.fit_transform(df_tr[["age"]].to_numpy()))
    sk_te = sc.transform(st.transform(df_te[["age"]].to_numpy()))

    # First column of c_tr is categorical sex ("M" vs "F"), remaining columns are spline basis
    assert np.allclose(c_tr[:, 1:], sk_tr, atol=1e-11)
    assert np.allclose(c_te[:, 1:], sk_te, atol=1e-11)


def test_auto_quantile_guardrail_and_small_n_warning() -> None:
    df_large, fcols = _make_synthetic_cohort(n_per_site=40, n_sites=3, seed=10)
    harm_large = TohoHarmonizer(
        feature_cols=fcols, site_col="site_id", covar_cols=["age", "sex"], spline_cols=["age"]
    ).fit(df_large)
    assert harm_large.quantile_active_ is True
    assert harm_large.fit_warnings_ == []

    df_small, _ = _make_synthetic_cohort(n_per_site=12, n_sites=3, seed=11)
    with pytest.warns(TohoRegimeWarning, match="disabled marginal quantile"):
        harm_small = TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", covar_cols=["age", "sex"], quantile_pre="auto"
        ).fit(df_small)
    assert harm_small.quantile_active_ is False
    assert len(harm_small.fit_warnings_) == 1


def test_sklearn_pipeline_cross_val_and_clone() -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=50, n_sites=3, seed=21)
    y = df["diagnosis"].to_numpy()
    x_df = df.drop(columns=["diagnosis"])

    harm = BWOTHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        quantile_pre="auto",
        return_features_only=True,
    )
    cloned = clone(harm)
    assert isinstance(cloned, TohoHarmonizer)

    pipe = Pipeline(
        [
            ("toho", harm),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    scores = cross_val_score(pipe, x_df, y, cv=3, scoring="roc_auc")
    assert len(scores) == 3
    assert float(np.mean(scores)) > 0.70


def test_numpy_api_inverse_transform_and_unseen_site_passthrough() -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=40, n_sites=3, seed=31)
    x = df[fcols].to_numpy()
    sites = df["site_id"].to_numpy()
    covs = df[["age"]].to_numpy()

    harm = TohoHarmonizer(quantile_pre=True, quantile_shrinkage_n0=25.0).fit(x, sites=sites, covars=covs)
    x_h = harm.transform(x, sites=sites, covars=covs)
    assert isinstance(x_h, np.ndarray)
    x_rec = harm.inverse_transform(x_h, sites=sites, covars=covs)
    assert np.allclose(x_rec, x, atol=1e-9)

    # Unseen site must pass through without error or modification
    x_new = np.ones((5, len(fcols))) * 3.14
    s_new = np.full(5, "UnseenHospital")
    c_new = np.full((5, 1), 40.0)
    out_new = harm.transform(x_new, sites=s_new, covars=c_new)
    assert np.allclose(out_new, x_new, atol=1e-10)


@pytest.mark.parametrize("suffix", [".toho", ".npz", ".joblib"])
def test_serialization_bit_identical_round_trip(tmp_path: Path, suffix: str) -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=45, n_sites=3, seed=55)
    train_df = df.iloc[::2].reset_index(drop=True)
    test_df = df.iloc[1::2].reset_index(drop=True)

    # Also test auto-detection of feature_cols (feature_cols=None)
    harm = TohoHarmonizer(
        feature_cols=None,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        quantile_pre=True,
        quantile_shrinkage_n0=25.0,
    ).fit(train_df.drop(columns=["diagnosis"]))

    pred_orig = harm.transform(test_df.drop(columns=["diagnosis"]))
    assert isinstance(pred_orig, pd.DataFrame)

    model_path = tmp_path / f"model{suffix}"
    harm.save(model_path)
    reloaded = TohoHarmonizer.load(model_path)

    pred_reloaded = reloaded.transform(test_df.drop(columns=["diagnosis"]))
    assert isinstance(pred_reloaded, pd.DataFrame)
    assert reloaded.feature_cols_ == fcols
    assert np.allclose(pred_orig[fcols].to_numpy(), pred_reloaded[fcols].to_numpy(), atol=1e-12)
