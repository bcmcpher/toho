"""Tests for Phase 3 (v0.3.0): Continuous nuisance / IQM conditioning (P3.1) and sequential multi-batch harmonization (P3.2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toho import TohoHarmonizer, audit_harmonization, harmonize_table, simulate_cohort
from toho.cli import main as cli_main
from toho.diagnostics import _mean_site_eta2, _oos_covariate_score


def _make_iqm_cohort(
    seed: int = 42,
    n_train_sites: int = 6,
    n_unseen_sites: int = 3,
    n_per_site: int = 60,
    n_features: int = 12,
    n_clean_features: int = 4,
    bio_iqm_corr: float = 0.55,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Synthetic multi-site cohort with linear + nonlinear IQM physics, clean features, and unseen sites.

    The first `n_features - n_clean_features` features depend nonlinearly on `iqm_snr` and linearly on
    `iqm_cnr` / `iqm_motion`, plus a residual site-specific shift/scale. The last `n_clean_features`
    features have ZERO nuisance dependence (testing SVD-GCV null-feature immunity).
    `iqm_motion` correlates with biological `age` and `sex` (`bio_iqm_corr`) to test biological
    orthogonalization.
    """
    rng = np.random.default_rng(seed)
    total_sites = n_train_sites + n_unseen_sites
    fcols = [f"f{j}" for j in range(n_features)]
    n_aff = n_features - n_clean_features

    # True biological effects
    beta_age = rng.normal(0.0, 0.7, size=n_features)
    beta_sex = rng.normal(0.0, 0.9, size=n_features)

    # True continuous IQM effects (zero on clean features!)
    w_snr_lin = np.zeros(n_features)
    w_snr_nl = np.zeros(n_features)
    w_cnr = np.zeros(n_features)
    w_motion = np.zeros(n_features)
    w_snr_lin[:n_aff] = rng.normal(0.0, 0.9, size=n_aff)
    w_snr_nl[:n_aff] = rng.uniform(0.5, 1.0, size=n_aff) * rng.choice([-1.0, 1.0], size=n_aff)
    w_cnr[:n_aff] = rng.normal(0.0, 0.8, size=n_aff)
    w_motion[:n_aff] = rng.normal(0.0, 0.7, size=n_aff)

    rows: list[pd.DataFrame] = []
    for s_idx in range(total_sites):
        sname = f"Site_{s_idx}"
        age = rng.normal(45.0 + 1.5 * (s_idx - total_sites / 2.0), 12.0, size=n_per_site)
        age_z = (age - 45.0) / 12.0
        sex_bin = rng.binomial(1, 0.5, size=n_per_site)
        sex = np.where(sex_bin == 1, "M", "F")

        # Site-driven acquisition physics + within-site drift + biological correlation on motion
        snr_site = rng.normal(0.0, 1.3)
        cnr_site = rng.normal(0.0, 1.2)
        iqm_snr = snr_site + rng.normal(0.0, 0.5, size=n_per_site)
        iqm_cnr = cnr_site + rng.normal(0.0, 0.5, size=n_per_site)
        iqm_motion = (
            rng.normal(0.0, 0.7)
            + bio_iqm_corr * (0.6 * age_z + 0.8 * (sex_bin - 0.5))
            + rng.normal(0.0, 0.5, size=n_per_site)
        )

        # Latent biology + noise
        x = (
            age_z[:, None] * beta_age[None, :]
            + (sex_bin - 0.5)[:, None] * beta_sex[None, :]
            + rng.normal(0.0, 0.65, size=(n_per_site, n_features))
        )
        # Add continuous physics (nonlinear quadratic in snr + linear in cnr/motion)
        x += (
            iqm_snr[:, None] * w_snr_lin[None, :]
            + (iqm_snr**2 - 1.0)[:, None] * w_snr_nl[None, :]
            + iqm_cnr[:, None] * w_cnr[None, :]
            + iqm_motion[:, None] * w_motion[None, :]
        )
        # Add modest residual categorical site mean & scale shift (not captured by IQMs)
        site_shift = rng.normal(0.0, 0.20, size=n_features)
        site_scale = rng.uniform(0.9, 1.12, size=n_features)
        x = x * site_scale[None, :] + site_shift[None, :]

        df_s = pd.DataFrame(x, columns=fcols)
        df_s["site_id"] = sname
        df_s["age"] = age
        df_s["sex"] = sex
        df_s["iqm_snr"] = iqm_snr
        df_s["iqm_cnr"] = iqm_cnr
        df_s["iqm_motion"] = iqm_motion
        rows.append(df_s)

    train_df = pd.concat(rows[:n_train_sites], ignore_index=True)
    unseen_df = (
        pd.concat(rows[n_train_sites:], ignore_index=True)
        if n_unseen_sites > 0
        else train_df.iloc[:0].copy()
    )
    return (train_df, unseen_df, fcols)


def _make_multibatch_cohort(
    seed: int = 123,
    n_samples: int = 480,
    n_features: int = 10,
    nested: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Synthetic multi-batch cohort with either crossed (`vendor` x `coil` x `hospital`) or nested (`site ⊂ vendor`) factors."""
    rng = np.random.default_rng(seed)
    fcols = [f"f{j}" for j in range(n_features)]

    age = rng.normal(50.0, 10.0, size=n_samples)
    age_z = (age - 50.0) / 10.0
    sex_bin = rng.binomial(1, 0.5, size=n_samples)
    sex = np.where(sex_bin == 1, "M", "F")

    beta_age = rng.normal(0.0, 0.8, size=n_features)
    beta_sex = rng.normal(0.0, 0.8, size=n_features)
    bio = (
        age_z[:, None] * beta_age[None, :]
        + (sex_bin - 0.5)[:, None] * beta_sex[None, :]
    )
    eps = rng.normal(0.0, 0.85, size=(n_samples, n_features))
    x = bio + eps

    if nested:
        # 6 sites strictly nested inside 2 vendors (Site_0..2 -> Siemens, Site_3..5 -> GE)
        site_idx = rng.integers(0, 6, size=n_samples)
        site_id = np.array([f"Site_{i}" for i in site_idx])
        vendor = np.where(site_idx < 3, "Siemens", "GE")
        vendor_shifts = {"Siemens": rng.normal(0.8, 0.3, n_features), "GE": rng.normal(-0.8, 0.3, n_features)}
        site_shifts = {f"Site_{i}": rng.normal(0.0, 0.6, n_features) for i in range(6)}
        for i in range(n_samples):
            x[i] += vendor_shifts[str(vendor[i])] + site_shifts[str(site_id[i])]
        df = pd.DataFrame(x, columns=fcols)
        df["vendor"] = vendor
        df["site_id"] = site_id
        df["age"] = age
        df["sex"] = sex
        return (df, fcols)

    # Crossed: 3 vendors x 2 coils x 4 hospitals (each carries mean and residual covariance effects)
    vendors = rng.choice(["Siemens", "GE", "Philips"], size=n_samples)
    coils = rng.choice(["Coil32", "Coil64"], size=n_samples)
    hospitals = rng.choice(["HospA", "HospB", "HospC", "HospD"], size=n_samples)

    v_mean = {v: rng.normal(0.0, 1.1, n_features) for v in ["Siemens", "GE", "Philips"]}
    v_scale = {
        "Siemens": np.linspace(0.50, 1.85, n_features),
        "GE": np.linspace(1.85, 0.50, n_features),
        "Philips": np.ones(n_features),
    }
    c_mean = {c: rng.normal(0.0, 0.75, n_features) for c in ["Coil32", "Coil64"]}
    c_scale = {c: rng.uniform(0.85, 1.25, n_features) for c in ["Coil32", "Coil64"]}
    h_mean = {h: rng.normal(0.0, 0.55, n_features) for h in ["HospA", "HospB", "HospC", "HospD"]}

    for i in range(n_samples):
        x[i] = (
            bio[i]
            + eps[i] * v_scale[str(vendors[i])] * c_scale[str(coils[i])]
            + v_mean[str(vendors[i])]
            + c_mean[str(coils[i])]
            + h_mean[str(hospitals[i])]
        )

    df = pd.DataFrame(x, columns=fcols)
    df["vendor"] = vendors
    df["coil"] = coils
    df["hospital"] = hospitals
    df["age"] = age
    df["sex"] = sex
    return (df, fcols)


# ---------------------------------------------------------------------------
# P3.1: Continuous Nuisance / IQM-Conditioned Harmonization
# ---------------------------------------------------------------------------


def test_p31_site_id_free_zero_shot_unseen_sites_and_bio_preservation() -> None:
    """Site-ID-free continuous IQM mode removes >50% of unseen-site eta^2 zero-shot while preserving biology."""
    train_df, unseen_df, fcols = _make_iqm_cohort(seed=7, bio_iqm_corr=0.6)

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col=None,
        covar_cols=["age", "sex"],
        nuisance_cols=["iqm_cnr", "iqm_motion"],
        nuisance_spline_cols=["iqm_snr"],
        nuisance_ridge_alpha="gcv",
        orthogonalize_nuisance=True,
    )
    harm.fit(train_df)
    assert harm.nuisance_active_ is True
    assert harm.has_site_ is False
    assert harm.nuisance_alphas_ is not None

    unseen_harm = harm.transform(unseen_df)
    assert isinstance(unseen_harm, pd.DataFrame)

    # Zero-shot unseen-site variance reduction across affected features
    aff_cols = fcols[:8]
    raw_eta2 = _mean_site_eta2(
        unseen_df[aff_cols].to_numpy(dtype=np.float64),
        unseen_df["site_id"].astype(str).to_numpy(),
    )
    harm_eta2 = _mean_site_eta2(
        unseen_harm[aff_cols].to_numpy(dtype=np.float64),
        unseen_df["site_id"].astype(str).to_numpy(),
    )
    assert raw_eta2 > 0.25
    assert harm_eta2 < 0.45 * raw_eta2

    # Protected biological signals preserved (or improved!) on unseen sites despite strong bio-IQM correlation
    _, age_raw = _oos_covariate_score(unseen_df[fcols].to_numpy(dtype=np.float64), unseen_df["age"])
    _, age_harm = _oos_covariate_score(unseen_harm[fcols].to_numpy(dtype=np.float64), unseen_harm["age"])
    _, sex_raw = _oos_covariate_score(unseen_df[fcols].to_numpy(dtype=np.float64), unseen_df["sex"])
    _, sex_harm = _oos_covariate_score(unseen_harm[fcols].to_numpy(dtype=np.float64), unseen_harm["sex"])
    assert age_raw is not None and age_harm is not None
    assert sex_raw is not None and sex_harm is not None
    assert age_harm >= age_raw - 0.03
    assert sex_harm >= sex_raw - 0.03

    # Exact analytical inverse_transform round-trip
    rec = harm.inverse_transform(unseen_harm)
    assert isinstance(rec, pd.DataFrame)
    np.testing.assert_allclose(
        rec[fcols].to_numpy(dtype=np.float64),
        unseen_df[fcols].to_numpy(dtype=np.float64),
        atol=1e-11,
    )


def test_p31_gcv_null_feature_immunity_prevents_overfitting() -> None:
    """SVD-GCV shrinks irrelevant nuisance features to near-zero instead of overfitting noise."""
    rng = np.random.default_rng(99)
    n = 300
    iqms = rng.normal(0.0, 1.0, size=(n, 15))
    # First 3 features driven strongly by IQM[:, 0]; last 5 features are pure i.i.d. noise
    x = rng.normal(0.0, 1.0, size=(n, 8))
    x[:, :3] += 2.0 * iqms[:, [0]]

    harm = TohoHarmonizer(
        site_col=None,
        nuisance_ridge_alpha="gcv",
    )
    harm.fit(x, nuisance=iqms)
    x_harm = harm.transform(x, nuisance=iqms)
    assert isinstance(x_harm, np.ndarray)

    # Affected features strongly corrected; clean features virtually untouched
    aff_delta = np.mean(np.abs(x[:, :3] - x_harm[:, :3]))
    clean_delta = np.mean(np.abs(x[:, 3:] - x_harm[:, 3:]))
    assert aff_delta > 1.0
    assert clean_delta < 0.08
    # At least some clean features hit exact null model (alpha = inf)
    assert harm.nuisance_alphas_ is not None
    assert np.any(np.isinf(harm.nuisance_alphas_[3:]))


def test_p31_hybrid_mode_seen_and_unseen_sites_plus_adapt_and_save(tmp_path: Path) -> None:
    """Hybrid mode (`site_col` + `nuisance_cols`) aligns seen sites via BW-OT, unseen sites zero-shot, and supports adapt + save/load."""
    train_df, unseen_df, fcols = _make_iqm_cohort(seed=19)

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        nuisance_cols=["iqm_cnr", "iqm_motion"],
        nuisance_spline_cols=["iqm_snr"],
        heteroscedastic=True,
        quantile_pre=False,
    )
    harm.fit(train_df)
    assert harm.has_site_ is True
    assert harm.nuisance_active_ is True
    assert harm.heteroscedastic_active_ is True

    # Seen sites: near-zero residual site eta^2
    train_harm = harm.transform(train_df)
    assert isinstance(train_harm, pd.DataFrame)
    seen_eta2_raw = _mean_site_eta2(
        train_df[fcols].to_numpy(dtype=np.float64),
        train_df["site_id"].astype(str).to_numpy(),
    )
    seen_eta2_harm = _mean_site_eta2(
        train_harm[fcols].to_numpy(dtype=np.float64),
        train_df["site_id"].astype(str).to_numpy(),
    )
    assert seen_eta2_harm < 0.1 * seen_eta2_raw

    # Unseen sites: zero-shot continuous physics reduction BEFORE calibration
    unseen_zs = harm.transform(unseen_df)
    assert isinstance(unseen_zs, pd.DataFrame)
    unseen_raw_eta2 = _mean_site_eta2(
        unseen_df[fcols[:8]].to_numpy(dtype=np.float64),
        unseen_df["site_id"].astype(str).to_numpy(),
    )
    unseen_zs_eta2 = _mean_site_eta2(
        unseen_zs[fcols[:8]].to_numpy(dtype=np.float64),
        unseen_df["site_id"].astype(str).to_numpy(),
    )
    assert unseen_zs_eta2 < 0.5 * unseen_raw_eta2

    # Calibrating unseen sites via adapt_unseen_site removes remaining site-specific shift
    cal_df = unseen_df.groupby("site_id", group_keys=False).head(15).reset_index(drop=True)
    eval_df = unseen_df.groupby("site_id", group_keys=False).tail(45).reset_index(drop=True)
    adapted = harm.adapt_unseen_site(cal_df)
    eval_zs = harm.transform(eval_df)
    eval_ad = adapted.transform(eval_df)
    assert isinstance(eval_zs, pd.DataFrame) and isinstance(eval_ad, pd.DataFrame)
    eta2_zs_eval = _mean_site_eta2(
        eval_zs[fcols].to_numpy(dtype=np.float64), eval_df["site_id"].astype(str).to_numpy()
    )
    eta2_ad_eval = _mean_site_eta2(
        eval_ad[fcols].to_numpy(dtype=np.float64), eval_df["site_id"].astype(str).to_numpy()
    )
    assert eta2_ad_eval < eta2_zs_eval

    # Exact analytical inverse on seen sites
    rec_train = harm.inverse_transform(train_harm)
    assert isinstance(rec_train, pd.DataFrame)
    np.testing.assert_allclose(
        rec_train[fcols].to_numpy(dtype=np.float64),
        train_df[fcols].to_numpy(dtype=np.float64),
        atol=1e-10,
    )

    # Pickle-free save/load bit-identical round-trip
    model_path = tmp_path / "hybrid.toho"
    harm.save(model_path)
    loaded = TohoHarmonizer.load(model_path)
    assert loaded.nuisance_active_ is True
    loaded_out = loaded.transform(unseen_df)
    assert isinstance(loaded_out, pd.DataFrame)
    np.testing.assert_allclose(
        loaded_out[fcols].to_numpy(dtype=np.float64),
        unseen_zs[fcols].to_numpy(dtype=np.float64),
        atol=1e-12,
    )


def test_p31_validation_errors() -> None:
    """Site-ID-free without nuisance and overlapping covar/nuisance columns raise clear ValueErrors."""
    train_df, _, fcols = _make_iqm_cohort(seed=5, n_train_sites=2, n_unseen_sites=0, n_per_site=20)
    with pytest.raises(ValueError, match="Site-ID-free mode"):
        TohoHarmonizer(feature_cols=fcols, site_col=None).fit(train_df)

    with pytest.raises(ValueError, match="cannot appear in both"):
        TohoHarmonizer(
            feature_cols=fcols,
            site_col="site_id",
            covar_cols=["age", "iqm_snr"],
            nuisance_cols=["iqm_snr"],
        ).fit(train_df)


# ---------------------------------------------------------------------------
# P3.2: Sequential Multi-Batch Harmonization
# ---------------------------------------------------------------------------


def test_p32_crossed_multibatch_reduces_all_levels_and_preserves_biology(tmp_path: Path) -> None:
    """Crossed multi-batch harmonization reduces eta^2 and CovFrob across vendor, coil, and hospital with zero test leakage."""
    df, fcols = _make_multibatch_cohort(seed=101, n_samples=600, n_features=8, nested=False)
    train_df = df.iloc[:420].reset_index(drop=True)
    test_df = df.iloc[420:].reset_index(drop=True)

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col=["vendor", "coil", "hospital"],
        covar_cols=["age", "sex"],
        batch_order="auto",
        batch_min_eta2=0.005,
        quantile_pre=False,
    )
    harm.fit(train_df)

    assert harm.is_multibatch_ is True
    assert harm.multibatch_topology_ == "crossed_joint_mean"
    assert harm.joint_batch_mean_model_ is not None
    assert "vendor" in harm.batch_order_
    # hospital had pure mean shift -> joint mean removes it and covariance gating skips unnecessary OT pass
    assert "hospital" in harm.batch_skipped_

    # Strict OOS transform on held-out test set
    test_harm = harm.transform(test_df)
    assert isinstance(test_harm, pd.DataFrame)

    audit = audit_harmonization(
        test_df,
        test_harm,
        feature_cols=fcols,
        site_col=["vendor", "coil", "hospital"],
        covar_cols=["age", "sex"],
        run_classifiers=False,
    )
    assert set(audit.batch_audits.keys()) == {"vendor", "coil", "hospital"}
    for bcol, binfo in audit.batch_audits.items():
        # Joint additive mean eliminates stage-order bounce-back across every crossed factor
        assert harm.batch_variance_history_[-1][bcol] < 0.008
        assert harm.batch_variance_history_[-1][bcol] < 0.08 * harm.batch_variance_history_[0][bcol]
        assert binfo["eta2_harmonized"] < 0.45 * binfo["eta2_raw"], f"{bcol} eta2 did not drop enough"
        assert binfo["eta2_adjusted_harmonized"] < 0.45 * binfo["eta2_adjusted_raw"]
    # Vendor carried strong covariance anisotropy -> pairwise CovFrob strictly improves OOS
    assert audit.batch_audits["vendor"]["cov_frob_harmonized"] < audit.batch_audits["vendor"]["cov_frob_raw"]

    # Biology preserved on OOS test set
    assert audit.covar_preservation["age"]["harmonized"] >= audit.covar_preservation["age"]["raw"] - 0.02
    assert audit.covar_preservation["sex"]["harmonized"] >= audit.covar_preservation["sex"]["raw"] - 0.02

    # Exact reverse analytical inverse_transform
    rec_test = harm.inverse_transform(test_harm)
    assert isinstance(rec_test, pd.DataFrame)
    np.testing.assert_allclose(
        rec_test[fcols].to_numpy(dtype=np.float64),
        test_df[fcols].to_numpy(dtype=np.float64),
        atol=1e-10,
    )

    # Pickle-free single-archive save/load round-trip
    model_path = tmp_path / "multibatch.toho"
    harm.save(model_path)
    loaded = TohoHarmonizer.load(model_path)
    assert loaded.is_multibatch_ is True
    assert loaded.multibatch_topology_ == "crossed_joint_mean"
    assert loaded.batch_order_ == harm.batch_order_
    loaded_test = loaded.transform(test_df)
    assert isinstance(loaded_test, pd.DataFrame)
    np.testing.assert_allclose(
        loaded_test[fcols].to_numpy(dtype=np.float64),
        test_harm[fcols].to_numpy(dtype=np.float64),
        atol=1e-12,
    )


def test_p32_nested_batch_auto_hierarchical_vs_sequential() -> None:
    """Nested site_id ⊂ vendor auto-selects single-pass Hierarchical BW-OT; sequential mode skips redundant vendor pass."""
    df, fcols = _make_multibatch_cohort(seed=55, n_samples=420, n_features=6, nested=True)

    # Default auto strategy -> single-pass Hierarchical BW-OT
    harm_hier = TohoHarmonizer(
        feature_cols=fcols,
        site_col=["vendor", "site_id"],
        covar_cols=["age", "sex"],
        quantile_pre=False,
    ).fit(df)
    assert harm_hier.multibatch_topology_ == "nested_hierarchical"
    assert harm_hier.parent_cols_ == ["vendor"]
    assert harm_hier.leaf_site_col_ == "site_id"
    assert harm_hier.batch_order_ == ["site_id"]
    assert harm_hier.batch_variance_history_[-1]["vendor"] < 0.005
    assert harm_hier.batch_variance_history_[-1]["site_id"] < 0.005

    # Explicit sequential strategy -> runs site_id and skips redundant parent vendor
    harm_seq = TohoHarmonizer(
        feature_cols=fcols,
        site_col=["vendor", "site_id"],
        covar_cols=["age", "sex"],
        multibatch_strategy="sequential",
        batch_order="auto",
        batch_min_eta2=0.005,
        quantile_pre=False,
    ).fit(df)
    assert harm_seq.multibatch_topology_ == "sequential"
    assert harm_seq.batch_order_ == ["site_id"]
    assert harm_seq.batch_skipped_ == ["vendor"]
    assert harm_seq.batch_variance_history_[-1]["vendor"] < 0.005
    assert harm_seq.batch_variance_history_[-1]["site_id"] < 0.005


def test_p32_given_order_reference_site_and_numpy_api() -> None:
    """batch_order='given' obeys user sequence, reference_site mapping pins targets, and NumPy 2D/dict sites work."""
    df, fcols = _make_multibatch_cohort(seed=77, n_samples=360, n_features=6, nested=False)
    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col=["hospital", "coil", "vendor"],
        covar_cols=["age"],
        batch_order="given",
        batch_min_eta2=0.0,
        reference_site={"vendor": "Siemens", "coil": "Coil32"},
        quantile_pre=False,
    )
    out = harm.fit_transform(df)
    assert isinstance(out, pd.DataFrame)
    assert harm.batch_order_ == ["hospital", "coil", "vendor"]

    # NumPy array API with mapping of batch arrays
    x_np = df[fcols].to_numpy(dtype=np.float64)
    sites_map = {
        "vendor": df["vendor"].to_numpy(),
        "coil": df["coil"].to_numpy(),
    }
    harm_np = TohoHarmonizer(site_col=["vendor", "coil"], quantile_pre=False)
    out_np = harm_np.fit_transform(x_np, sites=sites_map, covars=df[["age"]].to_numpy())
    assert isinstance(out_np, np.ndarray)
    rec_np = harm_np.inverse_transform(out_np, sites=sites_map, covars=df[["age"]].to_numpy())
    assert isinstance(rec_np, np.ndarray)
    np.testing.assert_allclose(rec_np, x_np, atol=1e-10)


def test_phase3_harmonize_table_and_cli_smoke(tmp_path: Path) -> None:
    """harmonize_table() and CLI support site-ID-free IQM mode and comma-separated multi-batch mode."""
    # Functional API: multi-batch with diagnostics
    df_mb, fcols_mb = _make_multibatch_cohort(seed=13, n_samples=300, n_features=5, nested=False)
    harm_mb, audit_mb = harmonize_table(
        df_mb,
        feature_cols=fcols_mb,
        site_col=["vendor", "coil", "hospital"],
        covar_cols=["age", "sex"],
        return_diagnostics=True,
        run_audit_classifiers=False,
    )
    assert isinstance(harm_mb, pd.DataFrame)
    assert set(audit_mb.batch_audits.keys()) == {"vendor", "coil", "hospital"}
    assert "Batch vendor" in audit_mb.summary()

    # CLI: site-ID-free IQM mode + transform + audit
    train_iqm, unseen_iqm, fcols_iqm = _make_iqm_cohort(seed=21, n_train_sites=4, n_unseen_sites=2, n_per_site=35)
    tr_tsv = tmp_path / "train.tsv"
    te_tsv = tmp_path / "unseen.tsv"
    out_tr = tmp_path / "train_harm.tsv"
    out_te = tmp_path / "unseen_harm.tsv"
    model_p = tmp_path / "iqm.toho"
    audit_p = tmp_path / "audit.json"
    train_iqm.to_csv(tr_tsv, sep="\t", index=False)
    unseen_iqm.to_csv(te_tsv, sep="\t", index=False)

    rc = cli_main(
        [
            "fit-transform",
            "--input",
            str(tr_tsv),
            "--out",
            str(out_tr),
            "--features",
            ",".join(fcols_iqm),
            "--site-col",
            "none",
            "--covar-cols",
            "age,sex",
            "--nuisance-cols",
            "iqm_cnr,iqm_motion",
            "--nuisance-spline-cols",
            "iqm_snr",
            "--save-model",
            str(model_p),
            "--audit-json",
            str(audit_p),
            "--no-classifiers",
        ]
    )
    assert rc == 0
    assert model_p.exists()
    audit_data = json.loads(audit_p.read_text(encoding="utf-8"))
    assert "iqm_snr" in audit_data["nuisance_attenuation"]
    assert audit_data["nuisance_attenuation"]["iqm_snr"]["harmonized"] < audit_data["nuisance_attenuation"]["iqm_snr"]["raw"]

    rc_tr = cli_main(["transform", "--model", str(model_p), "--input", str(te_tsv), "--out", str(out_te)])
    assert rc_tr == 0
    assert out_te.exists()


# ---------------------------------------------------------------------------
# Phase 3 Unified Topology-Aware Verification on New Simulation Presets
# ---------------------------------------------------------------------------


def test_p32_hierarchical_small_n_preset_beats_flat_and_zero_shot_unseen(tmp_path: Path) -> None:
    """Hierarchical BW-OT borrows vendor covariance for tiny sites, generalizes zero-shot to unseen sites, and round-trips."""
    coh = simulate_cohort("hierarchical_small_n", seed=42)
    assert coh.unseen_df is not None and coh.x_true_unseen is not None

    # Flat BW-OT (site_id only)
    flat = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col="site_id",
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=False,
    ).fit(coh.train_df)

    # Hierarchical BW-OT (auto-detected from site_col=["vendor", "site_id"])
    hier = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col=["vendor", "site_id"],
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=False,
    ).fit(coh.train_df)

    assert hier.multibatch_topology_ == "nested_hierarchical"
    assert hier.parent_cols_ == ["vendor"]
    assert hier.parent_cov_weights_["vendor"] > 0.50

    # 1. Tiny sites (Site_6, Site_7, Site_8 had n_train=6): Hierarchical beats Flat on ground-truth MSE
    tiny_mask = coh.test_df["site_id"].isin(["Site_6", "Site_7", "Site_8"]).to_numpy()
    flat_te = flat.transform(coh.test_df)
    hier_te = hier.transform(coh.test_df)
    assert isinstance(flat_te, pd.DataFrame) and isinstance(hier_te, pd.DataFrame)

    def _centered_mse(x_pred: np.ndarray, x_true: np.ndarray) -> float:
        p_c = x_pred - np.mean(x_pred, axis=0, keepdims=True)
        t_c = x_true - np.mean(x_true, axis=0, keepdims=True)
        return float(np.mean((p_c - t_c) ** 2))

    mse_flat_tiny = _centered_mse(
        flat_te.loc[tiny_mask, coh.feature_cols].to_numpy(), coh.x_true_test[tiny_mask]
    )
    mse_hier_tiny = _centered_mse(
        hier_te.loc[tiny_mask, coh.feature_cols].to_numpy(), coh.x_true_test[tiny_mask]
    )
    assert mse_hier_tiny < mse_flat_tiny

    # 2. Unseen sites from known vendors: Hierarchical zero-shot parent fallback beats Flat dramatically
    flat_un = flat.transform(coh.unseen_df)
    hier_un = hier.transform(coh.unseen_df)
    assert isinstance(flat_un, pd.DataFrame) and isinstance(hier_un, pd.DataFrame)
    mse_flat_un = _centered_mse(flat_un[coh.feature_cols].to_numpy(), coh.x_true_unseen)
    mse_hier_un = _centered_mse(hier_un[coh.feature_cols].to_numpy(), coh.x_true_unseen)
    assert mse_hier_un < 0.45 * mse_flat_un

    # 3. Exact analytical inverse on BOTH seen test sites AND zero-shot parent-fallback unseen sites
    rec_te = hier.inverse_transform(hier_te)
    rec_un = hier.inverse_transform(hier_un)
    assert isinstance(rec_te, pd.DataFrame) and isinstance(rec_un, pd.DataFrame)
    np.testing.assert_allclose(
        rec_te[coh.feature_cols].to_numpy(), coh.test_df[coh.feature_cols].to_numpy(), atol=1e-10
    )
    np.testing.assert_allclose(
        rec_un[coh.feature_cols].to_numpy(), coh.unseen_df[coh.feature_cols].to_numpy(), atol=1e-10
    )

    # 4. Save / load preserves parent maps & zero-shot unseen fallback bit-identically
    model_p = tmp_path / "hier.toho"
    hier.save(model_p)
    reloaded = TohoHarmonizer.load(model_p)
    assert reloaded.multibatch_topology_ == "nested_hierarchical"
    assert reloaded.parent_cols_ == ["vendor"]
    reloaded_un = reloaded.transform(coh.unseen_df)
    assert isinstance(reloaded_un, pd.DataFrame)
    np.testing.assert_allclose(
        reloaded_un[coh.feature_cols].to_numpy(), hier_un[coh.feature_cols].to_numpy(), atol=1e-12
    )

    # 5. adapt_unseen_site uses parent prior and reduces unseen MSE even further
    cal_un = coh.unseen_df.groupby("site_id", group_keys=False).head(15).reset_index(drop=True)
    eval_idx = coh.unseen_df.groupby("site_id", group_keys=False).tail(35).index.to_numpy()
    eval_un = coh.unseen_df.loc[eval_idx].reset_index(drop=True)
    adapted = hier.adapt_unseen_site(cal_un)
    eval_ad = adapted.transform(eval_un)
    assert isinstance(eval_ad, pd.DataFrame)
    mse_ad_un = _centered_mse(eval_ad[coh.feature_cols].to_numpy(), coh.x_true_unseen[eval_idx])
    assert mse_ad_un < mse_hier_un


def test_p32_hierarchical_noise_parent_auto_falls_back_to_global() -> None:
    """When parent labels carry zero real covariance structure, EB relevance gamma shrinks toward 0."""
    coh = simulate_cohort("balanced_gaussian", n_sites=6, n_features=10, n_train_per_site=50, seed=11)
    df = coh.train_df.copy()
    # Assign a meaningless parent grouping with no shared vendor covariance
    df["dummy_parent"] = np.where(df["site_id"].isin(["Site_0", "Site_1", "Site_2"]), "P0", "P1")
    hier = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col=["dummy_parent", "site_id"],
        covar_cols=coh.covar_cols,
        quantile_pre=False,
    ).fit(df)
    assert hier.multibatch_topology_ == "nested_hierarchical"
    assert hier.parent_cov_weights_["dummy_parent"] < 0.35


def test_p32_crossed_multibatch_preset_joint_mean_vs_sequential() -> None:
    """Crossed preset (`vendor x coil x site_id`): joint-mean + cov-gated OT eliminates bounce-back & skips mean-only site_id OT."""
    coh = simulate_cohort("crossed_multibatch", seed=42)
    bcols = ["vendor", "coil", "site_id"]

    harm_auto = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col=bcols,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=False,
    ).fit(coh.train_df)

    assert harm_auto.multibatch_topology_ == "crossed_joint_mean"
    assert "vendor" in harm_auto.batch_order_
    assert "coil" in harm_auto.batch_order_
    # site_id was pure mean-only -> joint mean removed it and Wishart gating skipped redundant OT
    assert "site_id" in harm_auto.batch_skipped_
    assert harm_auto.batch_cov_relevances_["vendor"] > 0.50
    assert harm_auto.batch_cov_relevances_["site_id"] < 0.15

    # Every crossed batch level has near-zero residual training eta^2 (no sequential bounce-back!)
    for col in bcols:
        assert harm_auto.batch_variance_history_[-1][col] < 0.005

    # Explicit hierarchical strategy on crossed columns raises clear ValueError
    with pytest.raises(ValueError, match="strictly nested"):
        TohoHarmonizer(
            feature_cols=coh.feature_cols,
            site_col=bcols,
            multibatch_strategy="hierarchical",
        ).fit(coh.train_df)


def test_p31_unseen_iqm_sparse_preset_zero_shot_and_gcv_immunity() -> None:
    """unseen_iqm_sparse preset validates zero-shot unseen IQM removal, FWL bio preservation, and GCV null-feature immunity."""
    coh = simulate_cohort("unseen_iqm_sparse", seed=42)
    assert coh.unseen_df is not None and coh.x_true_unseen is not None
    assert len(coh.nuisance_cols) == 5

    aff_cols = list(coh.metadata["affected_feature_cols"])
    clean_cols = list(coh.metadata["clean_feature_cols"])

    harm = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col="site_id",
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        nuisance_spline_cols=coh.nuisance_cols,
        nuisance_ridge_alpha="gcv",
        orthogonalize_nuisance=True,
        quantile_pre=False,
    ).fit(coh.train_df)

    un_harm = harm.transform(coh.unseen_df)
    assert isinstance(un_harm, pd.DataFrame)

    # Zero-shot unseen-site variance drops strongly on IQM-affected features
    raw_eta2 = _mean_site_eta2(
        coh.unseen_df[aff_cols].to_numpy(), coh.unseen_df["site_id"].to_numpy()
    )
    harm_eta2 = _mean_site_eta2(
        un_harm[aff_cols].to_numpy(), coh.unseen_df["site_id"].to_numpy()
    )
    assert harm_eta2 < 0.55 * raw_eta2

    # Clean features receive virtually zero nuisance distortion thanks to SVD-GCV null shrinkage
    clean_delta = float(
        np.mean(np.abs(un_harm[clean_cols].to_numpy() - coh.unseen_df[clean_cols].to_numpy()))
    )
    aff_delta = float(
        np.mean(np.abs(un_harm[aff_cols].to_numpy() - coh.unseen_df[aff_cols].to_numpy()))
    )
    assert aff_delta > 5.0 * clean_delta
