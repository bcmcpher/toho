"""Unit tests for TohoHarmonizer sklearn estimator, covariates, guardrails, and serialization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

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
    # 1. Large-N symmetric/Gaussian residuals: skewness-aware auto stays cleanly affine
    df_gauss, fcols = _make_synthetic_cohort(n_per_site=50, n_sites=3, seed=10)
    harm_gauss = TohoHarmonizer(
        feature_cols=fcols, site_col="site_id", covar_cols=["age", "sex"], spline_cols=["age"]
    ).fit(df_gauss)
    assert harm_gauss.quantile_active_ is False
    assert harm_gauss.fit_warnings_ == []

    # 2. Large-N skewed residuals: skewness-aware auto enables Shrink-Quantile automatically
    rng = np.random.default_rng(12)
    df_skew = df_gauss.copy()
    skew_mask = df_skew["site_id"] == "Site_1"
    df_skew.loc[skew_mask, fcols] = df_skew.loc[skew_mask, fcols].to_numpy() + rng.exponential(
        scale=1.8, size=(int(skew_mask.sum()), len(fcols))
    )
    harm_skew = TohoHarmonizer(
        feature_cols=fcols, site_col="site_id", covar_cols=["age", "sex"], spline_cols=["age"]
    ).fit(df_skew)
    assert harm_skew.quantile_active_ is True
    assert harm_skew.quantile_skew_excess_ >= 0.35
    assert harm_skew.fit_warnings_ == []

    # 3. Small-N sites: disabled with TohoRegimeWarning regardless of skewness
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


def test_not_fitted_error_and_sklearn_is_fitted(tmp_path: Path) -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=15, n_sites=2, seed=60)
    harm = TohoHarmonizer(feature_cols=fcols, site_col="site_id", quantile_pre=False)

    with pytest.raises(NotFittedError):
        check_is_fitted(harm)
    with pytest.raises(NotFittedError):
        harm.transform(df)
    with pytest.raises(NotFittedError):
        harm.inverse_transform(df)
    with pytest.raises(NotFittedError):
        harm.get_feature_names_out()
    with pytest.raises(NotFittedError):
        harm.save(tmp_path / "unfitted.toho")

    harm.fit(df)
    check_is_fitted(harm)
    assert list(harm.get_feature_names_out()) == fcols


def test_input_validation_nan_missing_columns_and_empty_inputs() -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=20, n_sites=2, seed=61)

    # Empty fit raises ValueError
    with pytest.raises(ValueError, match="at least one sample"):
        TohoHarmonizer(feature_cols=fcols, site_col="site_id", quantile_pre=False).fit(df.iloc[:0])

    # Misspelled covar_cols / spline_cols / subject_col fail fast in fit
    with pytest.raises(ValueError, match="Missing covariate/spline"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", covar_cols=["Age_TYPO"], quantile_pre=False
        ).fit(df)
    with pytest.raises(ValueError, match="Missing covariate/spline"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", spline_cols=["age_typo"], quantile_pre=False
        ).fit(df)
    with pytest.raises(ValueError, match="subject_col"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", subject_col="missing_sub", quantile_pre=False
        ).fit(df)

    # Missing values in site_col, numeric covar, spline covar, categorical covar fail fast in fit
    df_nan_site = df.copy()
    df_nan_site.loc[0, "site_id"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        TohoHarmonizer(feature_cols=fcols, site_col="site_id", quantile_pre=False).fit(df_nan_site)

    df_nan_num = df.copy()
    df_nan_num.loc[1, "age"] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", covar_cols=["age"], quantile_pre=False
        ).fit(df_nan_num)
    with pytest.raises(ValueError, match="NaN or Inf"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", spline_cols=["age"], quantile_pre=False
        ).fit(df_nan_num)

    df_nan_cat = df.copy()
    df_nan_cat.loc[2, "sex"] = None
    with pytest.raises(ValueError, match="missing"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", covar_cols=["sex"], quantile_pre=False
        ).fit(df_nan_cat)

    # Fit cleanly, then test transform & inverse_transform validation + 0-row passthrough
    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        quantile_pre=False,
    ).fit(df)

    df_bad_x = df.copy()
    df_bad_x.loc[0, fcols[0]] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        harm.transform(df_bad_x)
    with pytest.raises(ValueError, match="NaN or Inf"):
        harm.inverse_transform(df_bad_x)

    with pytest.raises(ValueError, match="NaN or Inf"):
        harm.transform(df_nan_num)
    with pytest.raises(ValueError, match="missing"):
        harm.transform(df_nan_cat)
    with pytest.raises(ValueError, match="missing"):
        harm.transform(df_nan_site)

    # 0-row DataFrame transform and inverse_transform return empty DataFrame cleanly
    empty_out = harm.transform(df.iloc[:0])
    assert isinstance(empty_out, pd.DataFrame)
    assert len(empty_out) == 0
    empty_inv = harm.inverse_transform(empty_out)
    assert isinstance(empty_inv, pd.DataFrame)
    assert len(empty_inv) == 0

    # NumPy array covariate column mismatch & NaN checks
    x_np = df[fcols].to_numpy()
    s_np = df["site_id"].to_numpy()
    c_np = df[["age"]].to_numpy()
    harm_np = TohoHarmonizer(quantile_pre=False).fit(x_np, sites=s_np, covars=c_np)
    with pytest.raises(ValueError, match="Expected 1 covariate"):
        harm_np.transform(x_np, sites=s_np, covars=np.zeros((len(x_np), 2)))
    with pytest.raises(ValueError, match="Expected"):
        harm_np.inverse_transform(x_np[:, :-1], sites=s_np, covars=c_np)


def test_schema_version_validation_on_load(tmp_path: Path) -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=20, n_sites=2, seed=62)
    harm = TohoHarmonizer(feature_cols=fcols, site_col="site_id", quantile_pre=False).fit(df)
    model_path = tmp_path / "valid.toho"
    harm.save(model_path)

    # Corrupted archive missing metadata
    bad_empty = tmp_path / "missing_meta.toho"
    with bad_empty.open("wb") as fh:
        np.savez_compressed(fh, dummy=np.array([1.0]))
    with pytest.raises(ValueError, match="missing metadata"):
        TohoHarmonizer.load(bad_empty)

    # Load raw arrays and tamper schema_version
    with np.load(model_path, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}
    meta = json.loads(bytes(arrays["__toho_meta_json__"].tolist()).decode("utf-8"))

    # Backward compatibility: 0.1.0 must load cleanly
    meta_v010 = dict(meta, schema_version="0.1.0")
    arrays_v010 = dict(arrays)
    arrays_v010["__toho_meta_json__"] = np.frombuffer(
        json.dumps(meta_v010).encode("utf-8"), dtype=np.uint8
    )
    p_v010 = tmp_path / "v010.toho"
    with p_v010.open("wb") as fh:
        np.savez_compressed(fh, **arrays_v010)  # type: ignore[arg-type]
    reloaded_v010 = TohoHarmonizer.load(p_v010)
    assert reloaded_v010.feature_cols_ == fcols

    # Unsupported future version must fail fast
    for bad_ver in ("0.3.0", "1.0.0", "not-a-semver"):
        meta_bad = dict(meta, schema_version=bad_ver)
        arrays_bad = dict(arrays)
        arrays_bad["__toho_meta_json__"] = np.frombuffer(
            json.dumps(meta_bad).encode("utf-8"), dtype=np.uint8
        )
        p_bad = tmp_path / f"bad_{bad_ver}.toho"
        with p_bad.open("wb") as fh:
            np.savez_compressed(fh, **arrays_bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="schema_version"):
            TohoHarmonizer.load(p_bad)


def test_edge_regimes_single_feature_single_site_constant_and_collinear() -> None:
    rng = np.random.default_rng(63)

    # 1. Single feature (P=1) with quantile_pre=True
    df_1d = pd.DataFrame(
        {
            "roi_0": np.concatenate([rng.normal(0.0, 1.0, 30), rng.normal(3.0, 2.0, 30)]),
            "site_id": ["A"] * 30 + ["B"] * 30,
            "age": rng.uniform(20.0, 60.0, 60),
        }
    )
    h1 = TohoHarmonizer(feature_cols=["roi_0"], site_col="site_id", covar_cols=["age"], quantile_pre=True)
    out_1d = h1.fit_transform(df_1d)
    assert isinstance(out_1d, pd.DataFrame)
    assert np.all(np.isfinite(out_1d["roi_0"].to_numpy()))
    rec_1d = h1.inverse_transform(out_1d)
    assert isinstance(rec_1d, pd.DataFrame)
    assert np.allclose(rec_1d["roi_0"].to_numpy(), df_1d["roi_0"].to_numpy(), atol=1e-9)

    # 2. Single site (n_sites=1): transform is identity
    df_1s = df_1d[df_1d["site_id"] == "A"].reset_index(drop=True)
    h_1s = TohoHarmonizer(feature_cols=["roi_0"], site_col="site_id", quantile_pre=True)
    out_1s = h_1s.fit_transform(df_1s)
    assert isinstance(out_1s, pd.DataFrame)
    assert np.allclose(out_1s["roi_0"].to_numpy(), df_1s["roi_0"].to_numpy(), atol=1e-10)

    # 3. Ultra-small sites (n_s=1 and n_s=2) + constant feature + perfectly site-collinear categorical
    df_edge = pd.DataFrame(
        {
            "f0": np.concatenate([rng.normal(0.0, 1.0, 20), [5.0], [2.0, 2.5]]),
            "f_const": np.full(23, 7.0),
            "site_id": ["Big"] * 20 + ["Tiny1"] + ["Tiny2", "Tiny2"],
            # Perfectly confounded with site_id ("Big" -> F, tiny sites -> M)
            "sex": ["F"] * 20 + ["M"] * 3,
        }
    )
    with pytest.warns(TohoRegimeWarning):
        h_edge = TohoHarmonizer(
            feature_cols=["f0", "f_const"],
            site_col="site_id",
            covar_cols=["sex"],
            quantile_pre="auto",
        ).fit(df_edge)
    out_edge = h_edge.transform(df_edge)
    assert isinstance(out_edge, pd.DataFrame)
    assert np.all(np.isfinite(out_edge[["f0", "f_const"]].to_numpy()))
    rec_edge = h_edge.inverse_transform(out_edge)
    assert isinstance(rec_edge, pd.DataFrame)
    assert np.allclose(rec_edge[["f0", "f_const"]].to_numpy(), df_edge[["f0", "f_const"]].to_numpy(), atol=1e-9)


def test_bw_ot_ls_heteroscedastic_scale_preservation_inverse_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)
    n_per = 100
    fcols = [f"roi_{j}" for j in range(4)]
    s_sex = np.array([0.45, -0.40, 0.35, -0.35])
    s_age = np.array([0.35, 0.30, 0.25, 0.30])
    frames = []
    for s_idx in range(3):
        age = rng.uniform(20.0, 75.0, size=n_per)
        age_z = (age - 47.5) / 16.0
        sex = rng.choice(["F", "M"], size=n_per, p=[0.65 - 0.15 * s_idx, 0.35 + 0.15 * s_idx])
        sex_num = (sex == "M").astype(np.float64)
        sigma_bio = np.exp((sex_num - 0.5)[:, None] * s_sex + age_z[:, None] * s_age)
        eps = rng.normal(0.0, 0.6, size=(n_per, 4))
        x = (
            age_z[:, None] * 0.5
            + sex_num[:, None] * 0.4
            + (sigma_bio * eps) * (0.8 + 0.35 * s_idx)
            + (s_idx - 1) * 2.0
        )
        d = pd.DataFrame(x, columns=fcols)
        d["site_id"] = f"Site_{s_idx}"
        d["age"] = age
        d["sex"] = sex
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    harm_ls = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        quantile_pre="auto",
        heteroscedastic=True,
        scale_ridge_alpha=1.0,
    ).fit(df)
    assert harm_ls.heteroscedastic_active_ is True
    assert harm_ls.scale_beta_ is not None

    out = harm_ls.transform(df)
    assert isinstance(out, pd.DataFrame)
    # Exact analytical inverse
    rec = harm_ls.inverse_transform(out)
    assert isinstance(rec, pd.DataFrame)
    assert np.allclose(rec[fcols].to_numpy(), df[fcols].to_numpy(), atol=1e-9)

    # Unseen site strictly passes through unchanged
    unseen_df = df.iloc[:10].copy()
    unseen_df["site_id"] = "BrandNewSite"
    unseen_out = harm_ls.transform(unseen_df)
    assert isinstance(unseen_out, pd.DataFrame)
    assert np.allclose(unseen_out[fcols].to_numpy(), unseen_df[fcols].to_numpy(), atol=1e-10)

    # Reference site strictly invariant under heteroscedastic=True
    harm_ref = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        reference_site="Site_1",
        heteroscedastic=True,
    ).fit(df)
    out_ref = harm_ref.transform(df)
    assert isinstance(out_ref, pd.DataFrame)
    ref_mask = df["site_id"] == "Site_1"
    assert np.allclose(out_ref.loc[ref_mask, fcols].to_numpy(), df.loc[ref_mask, fcols].to_numpy(), atol=1e-10)

    # Pickle-free .toho save/load bit-identical round-trip
    p = tmp_path / "bw_ot_ls.toho"
    harm_ls.save(p)
    reloaded = TohoHarmonizer.load(p)
    assert reloaded.heteroscedastic_active_ is True
    out_re = reloaded.transform(df)
    assert isinstance(out_re, pd.DataFrame)
    assert np.allclose(out_re[fcols].to_numpy(), out[fcols].to_numpy(), atol=1e-12)


def test_adapt_unseen_site_small_and_large_cal_exact_inverse_and_zero_drift(tmp_path: Path) -> None:
    df, fcols = _make_synthetic_cohort(n_per_site=60, n_sites=4, seed=808)
    seen_df = df[df["site_id"] != "Site_3"].reset_index(drop=True)
    unseen_df = df[df["site_id"] == "Site_3"].reset_index(drop=True)
    cal_small = unseen_df.iloc[:8].reset_index(drop=True)
    cal_large = unseen_df.iloc[:30].reset_index(drop=True)
    eval_unseen = unseen_df.iloc[30:].reset_index(drop=True)

    base = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        quantile_pre=True,
        heteroscedastic=True,
    ).fit(seen_df)

    seen_before = base.transform(seen_df)
    assert isinstance(seen_before, pd.DataFrame)

    # Small calibration batch (n=8 < 25): registers BW-OT map, skips quantile knots safely
    adapted_small = base.adapt_unseen_site(cal_small)
    assert "Site_3" not in base.bw_map_.site_maps_  # inplace=False did not mutate base
    assert "Site_3" in adapted_small.bw_map_.site_maps_
    assert adapted_small.quantile_map_ is not None
    assert "Site_3" not in adapted_small.quantile_map_.site_knots_

    # Existing seen sites remain bit-identical
    seen_after = adapted_small.transform(seen_df)
    assert isinstance(seen_after, pd.DataFrame)
    assert np.allclose(seen_after[fcols].to_numpy(), seen_before[fcols].to_numpy(), atol=1e-12)

    # Adapted site has exact analytical inverse and sharply reduced shift vs seen sites
    eval_h_small = adapted_small.transform(eval_unseen)
    assert isinstance(eval_h_small, pd.DataFrame)
    eval_rec = adapted_small.inverse_transform(eval_h_small)
    assert isinstance(eval_rec, pd.DataFrame)
    assert np.allclose(eval_rec[fcols].to_numpy(), eval_unseen[fcols].to_numpy(), atol=1e-9)

    raw_mean_gap = float(
        np.linalg.norm(
            np.mean(eval_unseen[fcols].to_numpy(), axis=0) - np.mean(seen_before[fcols].to_numpy(), axis=0)
        )
    )
    adapted_mean_gap = float(
        np.linalg.norm(
            np.mean(eval_h_small[fcols].to_numpy(), axis=0) - np.mean(seen_before[fcols].to_numpy(), axis=0)
        )
    )
    assert adapted_mean_gap < raw_mean_gap * 0.35

    # Re-adapting an existing site without overwrite=True raises ValueError
    with pytest.raises(ValueError, match="already registered"):
        adapted_small.adapt_unseen_site(cal_large, overwrite=False)

    # Large calibration batch (n=30 >= 25) with overwrite=True registers quantile knots too
    adapted_large = adapted_small.adapt_unseen_site(cal_large, overwrite=True)
    assert adapted_large.quantile_map_ is not None
    assert "Site_3" in adapted_large.quantile_map_.site_knots_
    eval_h_large = adapted_large.transform(eval_unseen)
    assert isinstance(eval_h_large, pd.DataFrame)
    eval_rec_large = adapted_large.inverse_transform(eval_h_large)
    assert isinstance(eval_rec_large, pd.DataFrame)
    assert np.allclose(eval_rec_large[fcols].to_numpy(), eval_unseen[fcols].to_numpy(), atol=1e-9)

    # Adapted model round-trips bit-identically through .toho save/load
    p = tmp_path / "adapted.toho"
    adapted_large.save(p)
    reloaded = TohoHarmonizer.load(p)
    re_out = reloaded.transform(eval_unseen)
    assert isinstance(re_out, pd.DataFrame)
    assert np.allclose(re_out[fcols].to_numpy(), eval_h_large[fcols].to_numpy(), atol=1e-12)
