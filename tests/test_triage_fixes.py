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
