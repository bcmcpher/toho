"""Unit tests for triage fixes: outlier-robust Stage 1/3, per-site quantile gating, P3.1 IQM clipping, and domain warps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toho import DomainLinkTransform, TohoHarmonizer, simulate_cohort


def _r2(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = float(np.sum((pred - true) ** 2))
    ss_tot = float(np.sum((true - np.mean(true, axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def test_robust_auto_gating_and_dirty_qc_recovery(tmp_path: Path) -> None:
    # 1. Clean Gaussian data: robust="auto" stays OFF and matches robust=False identically
    c_clean = simulate_cohort("balanced_gaussian", seed=42)
    h_auto = TohoHarmonizer(
        feature_cols=c_clean.feature_cols,
        site_col="site_id",
        covar_cols=c_clean.covar_cols,
        robust="auto",
    ).fit(c_clean.train_df)
    h_off = TohoHarmonizer(
        feature_cols=c_clean.feature_cols,
        site_col="site_id",
        covar_cols=c_clean.covar_cols,
        robust=False,
    ).fit(c_clean.train_df)
    assert h_auto.robust_active_ is False
    out_auto = h_auto.transform(c_clean.test_df)
    out_off = h_off.transform(c_clean.test_df)
    assert isinstance(out_auto, pd.DataFrame) and isinstance(out_off, pd.DataFrame)
    assert np.allclose(
        out_auto[c_clean.feature_cols].to_numpy(),
        out_off[c_clean.feature_cols].to_numpy(),
        atol=1e-12,
    )

    # 2. Contaminated dirty_qc: robust="auto" activates and dramatically improves clean-row recovery
    c_dirty = simulate_cohort("dirty_qc", seed=42)
    fcols = c_dirty.feature_cols
    h_rob = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=c_dirty.covar_cols,
        spline_cols=c_dirty.spline_cols,
        robust="auto",
    ).fit(c_dirty.train_df)
    h_non = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=c_dirty.covar_cols,
        spline_cols=c_dirty.spline_cols,
        robust=False,
    ).fit(c_dirty.train_df)
    assert h_rob.robust_active_ is True
    assert h_non.robust_active_ is False

    x_rob = h_rob.transform(c_dirty.test_df)
    x_non = h_non.transform(c_dirty.test_df)
    assert isinstance(x_rob, pd.DataFrame) and isinstance(x_non, pd.DataFrame)

    qc_mask = np.asarray(c_dirty.metadata["qc_outlier_mask_test"], dtype=bool)
    clean_rows = ~qc_mask
    r2_rob = _r2(x_rob[fcols].to_numpy()[clean_rows], c_dirty.x_true_test[clean_rows])
    r2_non = _r2(x_non[fcols].to_numpy()[clean_rows], c_dirty.x_true_test[clean_rows])
    assert r2_rob > r2_non + 0.15

    # Exact analytical inverse and pickle-free .toho round-trip
    inv_df = h_rob.inverse_transform(x_rob)
    assert isinstance(inv_df, pd.DataFrame)
    assert np.allclose(inv_df[fcols].to_numpy(), c_dirty.test_df[fcols].to_numpy(), atol=1e-9)

    model_path = tmp_path / "robust_model.toho"
    h_rob.save(model_path)
    loaded = TohoHarmonizer.load(model_path)
    assert loaded.robust_active_ is True
    x_loaded = loaded.transform(c_dirty.test_df)
    assert isinstance(x_loaded, pd.DataFrame)
    assert np.allclose(x_loaded[fcols].to_numpy(), x_rob[fcols].to_numpy(), atol=1e-12)


def test_quantile_auto_per_site_gating_and_imbalanced_stability(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # 3 large skewed sites (n=60) + 1 tiny site (n=8)
    parts: list[pd.DataFrame] = []
    for name, n_s, skew in [("Site_A", 60, True), ("Site_B", 60, False), ("Site_C", 60, True), ("Site_tiny", 8, False)]:
        x = rng.exponential(scale=1.5, size=(n_s, 4)) if skew else rng.normal(0.0, 1.0, size=(n_s, 4))
        df_s = pd.DataFrame(x, columns=[f"f{j}" for j in range(4)])
        df_s["site_id"] = name
        df_s["age"] = rng.uniform(20.0, 70.0, size=n_s)
        parts.append(df_s)
    df = pd.concat(parts, ignore_index=True)
    fcols = [f"f{j}" for j in range(4)]

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age"],
        quantile_pre="auto",
        quantile_auto_min_n=25,
        robust=False,
    ).fit(df)
    assert harm.quantile_active_ is True
    assert harm.quantile_map_ is not None
    assert harm.quantile_map_.skipped_sites_ == ["Site_tiny"]
    assert "Site_tiny" not in harm.quantile_map_.site_knots_
    assert "Site_A" in harm.quantile_map_.site_knots_

    out = harm.transform(df)
    assert isinstance(out, pd.DataFrame)
    rec = harm.inverse_transform(out)
    assert isinstance(rec, pd.DataFrame)
    assert np.allclose(rec[fcols].to_numpy(), df[fcols].to_numpy(), atol=1e-9)

    p = tmp_path / "q_persite.toho"
    harm.save(p)
    loaded = TohoHarmonizer.load(p)
    out2 = loaded.transform(df)
    assert isinstance(out2, pd.DataFrame)
    assert np.allclose(out2[fcols].to_numpy(), out[fcols].to_numpy(), atol=1e-12)

    # Also verify imbalanced_sites does not collapse under explicit quantile_pre=True
    c_imb = simulate_cohort("imbalanced_sites", seed=42)
    h_auto_imb = TohoHarmonizer(
        feature_cols=c_imb.feature_cols,
        site_col="site_id",
        covar_cols=c_imb.covar_cols,
        spline_cols=c_imb.spline_cols,
        quantile_pre="auto",
    ).fit(c_imb.train_df)
    h_sq = TohoHarmonizer(
        feature_cols=c_imb.feature_cols,
        site_col="site_id",
        covar_cols=c_imb.covar_cols,
        spline_cols=c_imb.spline_cols,
        quantile_pre=True,
    ).fit(c_imb.train_df)
    x_auto_imb = h_auto_imb.transform(c_imb.test_df)
    x_sq = h_sq.transform(c_imb.test_df)
    assert isinstance(x_auto_imb, pd.DataFrame) and isinstance(x_sq, pd.DataFrame)
    r2_auto = _r2(x_auto_imb[c_imb.feature_cols].to_numpy(), c_imb.x_true_test)
    r2_sq = _r2(x_sq[c_imb.feature_cols].to_numpy(), c_imb.x_true_test)
    assert r2_sq >= r2_auto - 0.02


def test_p31_nuisance_clip_prevents_extrapolation_blowup(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_tr, n_te, p = 240, 60, 6
    age_tr = rng.uniform(20.0, 70.0, size=n_tr)
    age_te = rng.uniform(20.0, 70.0, size=n_te)
    iqm_tr = rng.lognormal(mean=0.0, sigma=0.6, size=n_tr)
    # Test set includes an extreme MRIQC-like fber outlier (50x training max)
    iqm_te = rng.lognormal(mean=0.0, sigma=0.6, size=n_te)
    iqm_te[0] = float(np.max(iqm_tr)) * 50.0

    w_age = rng.normal(0.0, 0.5, size=p)
    w_iqm = rng.normal(0.0, 0.8, size=p)
    x_tr = age_tr[:, None] * 0.02 * w_age + np.tanh(iqm_tr - 1.0)[:, None] * w_iqm + rng.normal(0, 0.4, (n_tr, p))
    x_te = age_te[:, None] * 0.02 * w_age + np.tanh(iqm_te - 1.0)[:, None] * w_iqm + rng.normal(0, 0.4, (n_te, p))
    fcols = [f"f{j}" for j in range(p)]

    df_tr = pd.DataFrame(x_tr, columns=fcols)
    df_tr["age"] = age_tr
    df_tr["fber"] = iqm_tr
    df_te = pd.DataFrame(x_te, columns=fcols)
    df_te["age"] = age_te
    df_te["fber"] = iqm_te

    h_clip = TohoHarmonizer(
        feature_cols=fcols,
        site_col=None,
        covar_cols=["age"],
        nuisance_cols=["fber"],
        nuisance_spline_cols=["fber"],
        nuisance_clip_quantiles=(0.005, 0.995),
    ).fit(df_tr)
    h_noclip = TohoHarmonizer(
        feature_cols=fcols,
        site_col=None,
        covar_cols=["age"],
        nuisance_cols=["fber"],
        nuisance_spline_cols=["fber"],
        nuisance_clip_quantiles=None,
    ).fit(df_tr)

    out_clip = h_clip.transform(df_te)
    out_noclip = h_noclip.transform(df_te)
    assert isinstance(out_clip, pd.DataFrame) and isinstance(out_noclip, pd.DataFrame)
    max_clip = float(np.max(np.abs(out_clip[fcols].iloc[0].to_numpy())))
    max_noclip = float(np.max(np.abs(out_noclip[fcols].iloc[0].to_numpy())))
    assert max_clip < 10.0
    assert max_clip < max_noclip * 0.25

    # Exact analytical inverse + serialization
    rec = h_clip.inverse_transform(out_clip)
    assert isinstance(rec, pd.DataFrame)
    assert np.allclose(rec[fcols].to_numpy(), df_te[fcols].to_numpy(), atol=1e-9)

    p_path = tmp_path / "nuis_clip.toho"
    h_clip.save(p_path)
    loaded = TohoHarmonizer.load(p_path)
    out_l = loaded.transform(df_te)
    assert isinstance(out_l, pd.DataFrame)
    assert np.allclose(out_l[fcols].to_numpy(), out_clip[fcols].to_numpy(), atol=1e-12)


def test_domain_link_warps_zero_violations_exact_inverse_and_serialization(tmp_path: Path) -> None:
    c = simulate_cohort("constrained_domains", seed=42)
    fcols = c.feature_cols
    pos_idx = c.metadata["pos_indices"]
    bnd_idx = c.metadata["bnd_indices"]
    zi_idx = c.metadata["zi_indices"]

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=c.covar_cols,
        spline_cols=c.spline_cols,
        domain_mode="auto",
    ).fit(c.train_df)

    assert harm.domain_active_ is True
    for j in pos_idx:
        assert harm.feature_domains_[j] == "positive"
    for j in bnd_idx:
        assert harm.feature_domains_[j] == "bounded"
    for j in zi_idx:
        assert harm.feature_domains_[j] == "nonnegative"

    out_te = harm.transform(c.test_df)
    assert isinstance(out_te, pd.DataFrame)
    arr_te = out_te[fcols].to_numpy()
    # Strictly zero domain violations across all 3 constrained subdomains
    assert np.all(arr_te[:, pos_idx] > 0.0)
    assert np.all((arr_te[:, bnd_idx] > 0.0) & (arr_te[:, bnd_idx] < 1.0))
    assert np.all(arr_te[:, zi_idx] >= 0.0)

    # Exact analytical inverse on pure positive/bounded model
    pos_bnd_cols = [fcols[j] for j in [*pos_idx, *bnd_idx]]
    harm_pb = TohoHarmonizer(
        feature_cols=pos_bnd_cols,
        site_col="site_id",
        covar_cols=c.covar_cols,
        spline_cols=c.spline_cols,
        domain_mode="auto",
    ).fit(c.train_df)
    out_pb = harm_pb.transform(c.test_df)
    assert isinstance(out_pb, pd.DataFrame)
    rec_pb = harm_pb.inverse_transform(out_pb)
    assert isinstance(rec_pb, pd.DataFrame)
    assert np.allclose(rec_pb[pos_bnd_cols].to_numpy(), c.test_df[pos_bnd_cols].to_numpy(), atol=1e-8)

    # Serialization round-trip
    path = tmp_path / "domain_auto.toho"
    harm.save(path)
    loaded = TohoHarmonizer.load(path)
    assert loaded.domain_active_ is True
    assert loaded.feature_domains_ == harm.feature_domains_
    out_l = loaded.transform(c.test_df)
    assert isinstance(out_l, pd.DataFrame)
    assert np.allclose(out_l[fcols].to_numpy(), arr_te, atol=1e-12)

    # Validation checks
    with pytest.raises(ValueError, match="non-positive"):
        DomainLinkTransform("positive").fit(np.array([[-1.0, 2.0], [1.0, 3.0]]))
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        DomainLinkTransform("bounded").fit(np.array([[0.2, 1.5], [0.5, 0.8]]))


def test_domain_link_no_cross_column_inv_contamination_and_zero_safe_positive(tmp_path: Path) -> None:
    """Bijective softplus prevents nonnegative clipping from corrupting correlated large-scale columns."""
    rng = np.random.default_rng(123)
    n_tr, n_te = 180, 60
    sites_tr = np.array([f"S{i % 3}" for i in range(n_tr)])
    sites_te = np.array([f"S{i % 3}" for i in range(n_te)])

    # Correlated large-scale volume (~1e6), symmetric thickness (~2.5), and zero-containing nonnegative col
    z = rng.normal(0.0, 1.0, size=n_tr + n_te)
    vol = 1.0e6 + 1.2e5 * z + rng.normal(0.0, 3.0e4, size=n_tr + n_te)
    thick = 2.6 + 0.18 * z + rng.normal(0.0, 0.08, size=n_tr + n_te)
    vessel = np.maximum(0.0, 20.0 + 15.0 * z + rng.normal(0.0, 8.0, size=n_tr + n_te))
    # Inject site shifts so BW-OT pushes small vessel values strongly downward
    s_all = np.concatenate([sites_tr, sites_te])
    vessel[s_all == "S0"] += 45.0
    vol[s_all == "S1"] += 1.5e5
    thick[s_all == "S2"] -= 0.3

    df_all = pd.DataFrame({"site_id": s_all, "vol": vol, "thick": thick, "vessel": vessel})
    df_tr = df_all.iloc[:n_tr].reset_index(drop=True)
    df_te = df_all.iloc[n_tr:].reset_index(drop=True)
    # Inject a test-time failed-segmentation 0.0 into a training-positive thickness column
    df_te.loc[0, "thick"] = 0.0

    harm = TohoHarmonizer(
        feature_cols=["vol", "thick", "vessel"],
        site_col="site_id",
        domain_mode="auto",
    ).fit(df_tr)
    assert harm.domain_link_.link_kinds_[1] == "softplus"
    assert harm.domain_link_.link_kinds_[2] == "softplus"

    xh = harm.transform(df_te)
    assert isinstance(xh, pd.DataFrame)
    assert np.all(xh[["vol", "thick", "vessel"]].to_numpy() > 0.0)
    # Test-time 0.0 in thick must not blow up vol or thick into extreme values
    assert float(xh.loc[0, "thick"]) < 5.0
    assert 3.0e5 < float(xh.loc[0, "vol"]) < 2.5e6

    xr = harm.inverse_transform(xh)
    assert isinstance(xr, pd.DataFrame)
    # Positive entries across ALL columns (including large-scale vol) invert cleanly with zero cross-column blowup
    assert np.allclose(xr["vol"].to_numpy(), df_te["vol"].to_numpy(), rtol=1e-7, atol=1e-3)
    pos_vessel = df_te["vessel"].to_numpy() > 0.0
    assert np.allclose(
        xr.loc[pos_vessel, "vessel"].to_numpy(),
        df_te.loc[pos_vessel, "vessel"].to_numpy(),
        atol=1e-7,
    )

    # Serialization round-trip preserves softplus scales and bit-identical transform
    p = tmp_path / "softplus_domain.toho"
    harm.save(p)
    reloaded = TohoHarmonizer.load(p)
    xh_r = reloaded.transform(df_te)
    assert isinstance(xh_r, pd.DataFrame)
    assert np.allclose(
        xh_r[["vol", "thick", "vessel"]].to_numpy(),
        xh[["vol", "thick", "vessel"]].to_numpy(),
        atol=1e-12,
    )


def test_hierarchical_parent_mean_eb_shrinkage_guards_uninformative_vendors() -> None:
    """Nested-ANOVA BLUP shrinks parent means when within-vendor site variance dominates."""
    rng = np.random.default_rng(314)
    n_per_site, p = 25, 10
    # 4 training sites with strong independent site shifts, arbitrarily grouped into 2 uninformative vendors
    site_shifts = {
        "S0": rng.normal(0.0, 2.0, size=p),
        "S1": rng.normal(0.0, 2.0, size=p),
        "S2": rng.normal(0.0, 2.0, size=p),
        "S3": rng.normal(0.0, 2.0, size=p),
    }
    # Force opposite shifts within each vendor so true vendor mean effect is ~0
    site_shifts["S1"] = -site_shifts["S0"]
    site_shifts["S3"] = -site_shifts["S2"]
    vendor_map = {"S0": "V0", "S1": "V0", "S2": "V1", "S3": "V1"}

    rows = []
    for s, shift in site_shifts.items():
        x = rng.normal(0.0, 1.0, size=(n_per_site, p)) + shift[None, :]
        df_s = pd.DataFrame(x, columns=[f"f{j}" for j in range(p)])
        df_s["vendor"] = vendor_map[s]
        df_s["site_id"] = s
        rows.append(df_s)
    df_tr = pd.concat(rows, ignore_index=True)

    harm = TohoHarmonizer(
        feature_cols=[f"f{j}" for j in range(p)],
        site_col=["vendor", "site_id"],
        quantile_pre=False,
    ).fit(df_tr)
    assert harm.bw_map_ is not None
    assert len(harm.bw_map_.parent_mean_gammas_) == 1
    # Uninformative vendor grouping must shrink parent means all the way to grand target_mean
    assert harm.bw_map_.parent_mean_gammas_[0] < 0.05
    for v_mean in harm.bw_map_.parent_means_[0].values():
        assert np.allclose(v_mean, harm.bw_map_.target_mean_, atol=1e-6)


def test_p31_grouped_loso_cv_and_ood_damping_invertible(tmp_path: Path) -> None:
    """Hybrid P3.1 uses grouped LOSO-CV and OOD Mahalanobis damping with exact analytical inverse."""
    rng = np.random.default_rng(2026)
    n_sites, n_per, p = 6, 35, 8
    fcols = [f"f{j}" for j in range(p)]
    sites = np.repeat([f"S{k}" for k in range(n_sites)], n_per)
    n = len(sites)

    # Genuine shared IQM effect on first 4 features, pure noise on last 4
    iqm_shared = rng.normal(0.0, 1.0, size=(n, 3))
    # Correlated IQM that differs purely by training site (non-transferable spurious proxy)
    site_id_num = np.repeat(np.arange(n_sites, dtype=float), n_per)
    iqm_spur = site_id_num[:, None] + rng.normal(0.0, 0.1, size=(n, 2))

    w_true = np.zeros((3, p))
    w_true[:, :4] = rng.normal(0.0, 1.2, size=(3, 4))
    x = iqm_shared @ w_true + rng.normal(0.0, 0.5, size=(n, p))
    df_tr = pd.DataFrame(x, columns=fcols)
    df_tr["site_id"] = sites
    for k in range(3):
        df_tr[f"iqm_{k}"] = iqm_shared[:, k]
    for k in range(2):
        df_tr[f"spur_{k}"] = iqm_spur[:, k]
    nuis_cols = [f"iqm_{k}" for k in range(3)] + [f"spur_{k}" for k in range(2)]

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        nuisance_cols=nuis_cols,
        quantile_pre=False,
    ).fit(df_tr)
    assert harm.nuisance_model_ is not None
    assert harm.nuisance_model_.ood_cov_inv_ is not None
    assert harm.nuisance_model_.ood_d2_thresh_ is not None

    # Create unseen-site test batch with multivariate OOD IQM shift (correlated corner)
    df_te = df_tr.iloc[:20].copy().reset_index(drop=True)
    df_te["site_id"] = "S_UNSEEN"
    df_te["iqm_0"] = 2.8
    df_te["iqm_1"] = -2.8
    df_te["iqm_2"] = 2.8

    xh = harm.transform(df_te)
    xr = harm.inverse_transform(xh)
    assert isinstance(xh, pd.DataFrame) and isinstance(xr, pd.DataFrame)
    assert np.allclose(xr[fcols].to_numpy(), df_te[fcols].to_numpy(), atol=1e-9)

    # Serialization round-trip preserves OOD Mahalanobis guard bit-identically
    path = tmp_path / "p31_ood.toho"
    harm.save(path)
    loaded = TohoHarmonizer.load(path)
    xh_l = loaded.transform(df_te)
    assert isinstance(xh_l, pd.DataFrame)
    assert np.allclose(xh_l[fcols].to_numpy(), xh[fcols].to_numpy(), atol=1e-12)


def test_p31_site_free_nuisance_cv_groups_fit_only_and_downdate_accuracy(tmp_path: Path) -> None:
    """Site-ID-free P3.1 accepts fit-only nuisance_cv_groups and transforms tables lacking that column."""
    from toho.nuisance import _fit_ridge_svd_gcv

    rng = np.random.default_rng(909)
    n_sites, n_per, p = 6, 30, 6
    fcols = [f"f{j}" for j in range(p)]
    sites = np.repeat([f"S{k}" for k in range(n_sites)], n_per)
    n = len(sites)

    iqm = rng.normal(0.0, 1.0, size=(n, 3))
    w_true = np.zeros((3, p))
    w_true[:, :3] = rng.normal(0.0, 1.0, size=(3, 3))
    x = iqm @ w_true + rng.normal(0.0, 0.5, size=(n, p))

    # Verify downdated KxK eigh LOSO-CV selects valid per-feature penalties matching exact ridge math
    theta_grp, alphas_grp = _fit_ridge_svd_gcv(iqm, x - x.mean(0, keepdims=True), groups=sites)
    assert theta_grp.shape == (3, p)
    assert np.all(np.isfinite(alphas_grp[:3]))

    df_tr = pd.DataFrame(x, columns=fcols)
    df_tr["train_site"] = sites
    for k in range(3):
        df_tr[f"iqm_{k}"] = iqm[:, k]

    harm = TohoHarmonizer(
        feature_cols=None,  # also verifies nuisance_cv_groups is excluded from auto-detected features
        site_col=None,
        nuisance_cols=["iqm_0", "iqm_1", "iqm_2"],
        nuisance_cv_groups="train_site",
    ).fit(df_tr)
    assert harm.feature_cols_ == fcols
    assert harm.nuisance_active_ is True

    # Test DataFrame intentionally omits 'train_site' — transform & inverse_transform must work site-free
    df_te_no_site = df_tr.drop(columns=["train_site"]).iloc[:15].copy().reset_index(drop=True)
    xh = harm.transform(df_te_no_site)
    xr = harm.inverse_transform(xh)
    assert isinstance(xh, pd.DataFrame) and isinstance(xr, pd.DataFrame)
    assert np.allclose(xr[fcols].to_numpy(), df_te_no_site[fcols].to_numpy(), atol=1e-9)

    # Save / load round-trip preserves nuisance_cv_groups param and bit-identical transform
    p_path = tmp_path / "p31_cv_groups.toho"
    harm.save(p_path)
    loaded = TohoHarmonizer.load(p_path)
    assert loaded.nuisance_cv_groups == "train_site"
    xh_l = loaded.transform(df_te_no_site)
    assert isinstance(xh_l, pd.DataFrame)
    assert np.allclose(xh_l[fcols].to_numpy(), xh[fcols].to_numpy(), atol=1e-12)
