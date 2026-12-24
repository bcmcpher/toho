"""Unit tests for Longitudinal BW-OT (crossed & nested designs, new subjects)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize, minimize_scalar

from toho import TohoHarmonizer
from toho.diagnostics import _mean_site_eta2
from toho.longitudinal import LongitudinalLMEEffects


def test_longitudinal_crossed_oos_isolation_and_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_subjects = 40
    n_sites = 3
    n_features = 5
    fcols = [f"f_{j}" for j in range(n_features)]

    subj_traits = rng.normal(0.0, 2.0, size=(n_subjects, n_features))
    site_shifts = np.array(
        [
            [-2.0, 1.5, -1.0, 0.8, 1.2],
            [0.2, -1.2, 1.4, -0.9, -0.5],
            [1.8, -0.3, -0.4, 0.1, -0.7],
        ],
        dtype=np.float64,
    )
    site_scales = np.array([0.8, 1.3, 1.1], dtype=np.float64)

    rows = []
    for i in range(n_subjects):
        for s_idx in range(n_sites):
            noise = rng.normal(0.0, 0.25, size=n_features)
            x = subj_traits[i] + site_shifts[s_idx] + site_scales[s_idx] * noise
            row = {fcols[j]: float(x[j]) for j in range(n_features)}
            row["subject_id"] = f"sub_{i:02d}"
            row["site_id"] = f"Site_{s_idx}"
            row["age"] = 30.0 + float(i) * 0.5
            rows.append(row)

    df = pd.DataFrame(rows)
    # Hold out last 10 subjects completely unseen during training
    train_df = df[df["subject_id"] < "sub_30"].reset_index(drop=True)
    test_df = df[df["subject_id"] >= "sub_30"].reset_index(drop=True)

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age"],
        subject_col="subject_id",
        quantile_pre="auto",
    ).fit(train_df)

    tr_h = harm.transform(train_df)
    te_h = harm.transform(test_df)
    assert isinstance(tr_h, pd.DataFrame) and isinstance(te_h, pd.DataFrame)

    # Site variance should drop sharply on held-out unseen subjects
    raw_eta2 = _mean_site_eta2(test_df[fcols].to_numpy(), test_df["site_id"].to_numpy())
    harm_eta2 = _mean_site_eta2(te_h[fcols].to_numpy(), te_h["site_id"].to_numpy())
    assert harm_eta2 < raw_eta2 * 0.15

    # The name of a new subject has no influence
    test_renamed = test_df.copy()
    test_renamed["subject_id"] = "brand_new_" + test_renamed["subject_id"]
    te_h_renamed = harm.transform(test_renamed)
    assert isinstance(te_h_renamed, pd.DataFrame)
    assert np.allclose(te_h[fcols].to_numpy(), te_h_renamed[fcols].to_numpy(), atol=1e-12)

    # Exact inverse on both train and test
    te_rec = harm.inverse_transform(te_h)
    assert isinstance(te_rec, pd.DataFrame)
    assert np.allclose(te_rec[fcols].to_numpy(), test_df[fcols].to_numpy(), atol=1e-9)

    # Pickle-free longitudinal serialization round-trip
    p = tmp_path / "long_model.toho"
    harm.save(p)
    reloaded = TohoHarmonizer.load(p)
    tr_re = reloaded.transform(train_df)
    assert isinstance(tr_re, pd.DataFrame)
    assert np.allclose(tr_re[fcols].to_numpy(), tr_h[fcols].to_numpy(), atol=1e-12)


def test_longitudinal_nested_preserves_within_subject_slopes() -> None:
    rng = np.random.default_rng(99)
    n_subjects = 60
    visits_per_subj = 3
    fcols = ["vol_0", "vol_1", "vol_2"]
    true_slopes = np.array([-0.4, -0.25, 0.15])

    rows = []
    for i in range(n_subjects):
        site = f"Site_{i % 3}"
        site_offset = (i % 3 - 1) * 1.5
        subj_int = rng.normal(0.0, 1.0, size=3)
        subj_slope_var = rng.normal(0.0, 0.08, size=3)
        for v in range(visits_per_subj):
            t = float(v)
            vals = subj_int + (true_slopes + subj_slope_var) * t + site_offset + rng.normal(0.0, 0.05, size=3)
            rows.append(
                {
                    "subject_id": f"S{i:03d}",
                    "site_id": site,
                    "time": t,
                    "vol_0": vals[0],
                    "vol_1": vals[1],
                    "vol_2": vals[2],
                }
            )
    df = pd.DataFrame(rows)
    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["time"],
        subject_col="subject_id",
        quantile_pre=False,
    )
    out = harm.fit_transform(df)
    assert isinstance(out, pd.DataFrame)

    # Check mean within-subject slope for vol_0 is closely preserved
    raw_slopes = []
    harm_slopes = []
    for _, grp in df.groupby("subject_id"):
        raw_slopes.append((grp["vol_0"].iloc[-1] - grp["vol_0"].iloc[0]) / 2.0)
    for _, grp in out.groupby("subject_id"):
        harm_slopes.append((grp["vol_0"].iloc[-1] - grp["vol_0"].iloc[0]) / 2.0)

    assert abs(float(np.mean(harm_slopes)) - float(np.mean(raw_slopes))) < 0.05
    assert float(np.corrcoef(raw_slopes, harm_slopes)[0, 1]) > 0.95


def _dense_lme_reference(
    z_tr: np.ndarray,
    sites_tr: np.ndarray,
    subjects_tr: np.ndarray,
    c_tr: np.ndarray | None,
    *,
    n_passes: int = 2,
    ridge_alpha: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference dense normal-equations implementation matching LongitudinalLMEEffects."""
    uniq_sites = sorted(np.unique(sites_tr).tolist())
    site_to_idx = {s: i for i, s in enumerate(uniq_sites)}
    uniq_subjs = sorted(np.unique(subjects_tr).tolist())
    subj_to_idx = {u: i for i, u in enumerate(uniq_subjs)}

    n_tr, n_p = z_tr.shape
    s_mat = np.zeros((n_tr, len(uniq_sites)), dtype=np.float64)
    for i, s in enumerate(sites_tr):
        s_mat[i, site_to_idx[s]] = 1.0
    u_mat = np.zeros((n_tr, len(uniq_subjs)), dtype=np.float64)
    for i, u in enumerate(subjects_tr):
        u_mat[i, subj_to_idx[u]] = 1.0

    n_s = s_mat.shape[1]
    n_c = c_tr.shape[1] if c_tr is not None else 0
    n_u = u_mat.shape[1]
    design = np.hstack([s_mat, c_tr, u_mat]) if (c_tr is not None and n_c > 0) else np.hstack([s_mat, u_mat])

    lambda_u = np.full(n_p, 1.0, dtype=np.float64)
    gamma_hat = np.zeros((n_s, n_p), dtype=np.float64)
    beta_hat = np.zeros((n_c, n_p), dtype=np.float64)
    u_hat = np.zeros((n_u, n_p), dtype=np.float64)
    var_e = np.ones(n_p, dtype=np.float64)
    var_u = np.ones(n_p, dtype=np.float64)

    xtx = design.T @ design
    xty = design.T @ z_tr
    for _ in range(n_passes):
        for j in range(n_p):
            reg = np.zeros(n_s + n_c + n_u, dtype=np.float64)
            reg[:n_s] = 1e-4
            if n_c > 0:
                reg[n_s : n_s + n_c] = ridge_alpha
            reg[n_s + n_c :] = float(np.clip(lambda_u[j], 0.1, 50.0))
            sol = np.linalg.solve(xtx + np.diag(reg), xty[:, j])
            gamma_hat[:, j] = sol[:n_s]
            if n_c > 0:
                beta_hat[:, j] = sol[n_s : n_s + n_c]
            u_hat[:, j] = sol[n_s + n_c :]
        counts_s = np.sum(s_mat, axis=0)[:, None]
        g_mean = np.sum(gamma_hat * counts_s, axis=0, keepdims=True) / max(float(n_tr), 1.0)
        gamma_hat = gamma_hat - g_mean
        cov_part = c_tr @ beta_hat if (c_tr is not None and n_c > 0) else 0.0
        resid_tr = z_tr - s_mat @ gamma_hat - u_mat @ u_hat - cov_part
        var_e = np.var(resid_tr, axis=0) + 1e-4
        var_u = np.var(u_hat, axis=0) + 1e-4
        lambda_u = var_e / var_u

    return (beta_hat, u_hat, lambda_u, var_e, var_u)


def test_schur_complement_lme_matches_dense_reference_and_ridge_alpha(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n_subjects = 35
    n_features = 7
    rows_z: list[np.ndarray] = []
    rows_c: list[np.ndarray] = []
    sites_list: list[str] = []
    subjs_list: list[str] = []

    for i in range(n_subjects):
        # Mix crossed and nested visits
        n_visits = int(rng.integers(2, 5))
        u_i = rng.normal(0.0, 1.2, size=n_features)
        for v in range(n_visits):
            s_idx = (i + v) % 4 if i < 20 else i % 4
            c_row = np.array([float(v), rng.normal()], dtype=np.float64)
            z_row = u_i + (s_idx - 1.5) * 0.6 + c_row[0] * 0.3 - c_row[1] * 0.2 + rng.normal(0.0, 0.3, size=n_features)
            rows_z.append(z_row)
            rows_c.append(c_row)
            sites_list.append(f"S{s_idx}")
            subjs_list.append(f"sub_{i:03d}")

    z_tr = np.vstack(rows_z)
    c_tr = np.vstack(rows_c)
    sites_tr = np.array(sites_list)
    subjs_tr = np.array(subjs_list)

    for ridge_alpha in (1e-3, 0.25):
        lme = LongitudinalLMEEffects(n_passes=3, ridge_alpha=ridge_alpha).fit(z_tr, sites_tr, subjs_tr, c_tr)
        ref_beta, ref_u, ref_lam, ref_ve, ref_vu = _dense_lme_reference(
            z_tr, sites_tr, subjs_tr, c_tr, n_passes=3, ridge_alpha=ridge_alpha
        )
        assert lme.beta_ is not None and lme.subject_intercepts_ is not None
        assert lme.lambda_u_ is not None and lme.var_e_ is not None and lme.var_u_ is not None
        assert np.allclose(lme.beta_, ref_beta, atol=1e-10)
        assert np.allclose(lme.subject_intercepts_, ref_u, atol=1e-10)
        assert np.allclose(lme.lambda_u_, ref_lam, atol=1e-10)
        assert np.allclose(lme.var_e_, ref_ve, atol=1e-10)
        assert np.allclose(lme.var_u_, ref_vu, atol=1e-10)

    # Verify ridge_alpha flows from TohoHarmonizer and survives save/load
    fcols = [f"f_{j}" for j in range(n_features)]
    df = pd.DataFrame(z_tr, columns=fcols)
    df["site_id"] = sites_tr
    df["subject_id"] = subjs_tr
    df["time"] = c_tr[:, 0]

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["time"],
        subject_col="subject_id",
        ridge_alpha=0.5,
        quantile_pre=False,
    ).fit(df)
    assert harm.lme_ is not None
    assert harm.lme_.ridge_alpha == 0.5

    p = tmp_path / "lme_ridge.toho"
    harm.save(p)
    reloaded = TohoHarmonizer.load(p)
    assert reloaded.lme_ is not None
    assert reloaded.lme_.ridge_alpha == 0.5


def test_longitudinal_large_subject_count_scales_cleanly() -> None:
    rng = np.random.default_rng(314)
    n_subjects = 400
    visits = 3
    n_features = 20
    n_rows = n_subjects * visits
    sites_tr = np.array([f"Site_{i % 5}" for i in range(n_rows)])
    subjs_tr = np.repeat([f"S{i:04d}" for i in range(n_subjects)], visits)
    c_tr = rng.normal(size=(n_rows, 3))
    z_tr = rng.normal(size=(n_rows, n_features))

    lme = LongitudinalLMEEffects(n_passes=2, ridge_alpha=1e-2).fit(z_tr, sites_tr, subjs_tr, c_tr)
    assert lme.subject_intercepts_ is not None
    assert lme.subject_intercepts_.shape == (n_subjects, n_features)
    assert np.all(np.isfinite(lme.subject_intercepts_))
    # Empty subject prediction returns (0, P)
    empty_pred = lme.predict_subject_effects(np.array([], dtype=str), n_features)
    assert empty_pred.shape == (0, n_features)


def _dense_reml_reference_single_feature(
    y: np.ndarray,
    f_mat: np.ndarray,
    subjs: np.ndarray,
    t_std: np.ndarray | None,
    reg_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Brute-force dense N x N Profile REML reference verifying block-diagonal Woodbury math."""
    n = len(y)
    p_f = f_mat.shape[1]
    dof = float(n - p_f)
    uniq = sorted(np.unique(subjs).tolist())
    q = 2 if t_std is not None else 1

    # Build explicit dense Z (N, M*q)
    z_full = np.zeros((n, len(uniq) * q), dtype=np.float64)
    for k, u in enumerate(uniq):
        m = subjs == u
        if q == 1:
            z_full[m, k] = 1.0
        else:
            assert t_std is not None
            z_full[m, 2 * k] = 1.0
            z_full[m, 2 * k + 1] = t_std[m]

    def _eval(l_mat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
        g_blk = l_mat @ l_mat.T
        g_full = np.kron(np.eye(len(uniq)), g_blk)
        v_mat = np.eye(n) + z_full @ g_full @ z_full.T
        _, ldv = np.linalg.slogdet(v_mat)
        v_inv_f = np.linalg.solve(v_mat, f_mat)
        v_inv_y = np.linalg.solve(v_mat, y)
        ftvf = f_mat.T @ v_inv_f
        ftvf_reg = ftvf + np.diag(reg_f)
        _, ldf = np.linalg.slogdet(ftvf_reg)
        theta = np.linalg.solve(ftvf_reg, f_mat.T @ v_inv_y)
        r = y - f_mat @ theta
        rss = float(r @ np.linalg.solve(v_mat, r))
        nll = float(ldv + ldf + dof * np.log(rss / dof))
        b_flat = g_full @ (z_full.T @ np.linalg.solve(v_mat, r))
        return (nll, theta, b_flat.reshape(len(uniq), q), rss / dof)

    if q == 1:
        res1 = minimize_scalar(
            lambda lt: _eval(np.array([[np.exp(lt)]]))[0],
            bounds=(-7.0, 4.5),
            method="bounded",
        )
        l_opt = np.array([[np.exp(float(res1.x))]])
    else:
        res2 = minimize(
            lambda p: _eval(np.array([[np.exp(p[0]), 0.0], [p[2], np.exp(p[1])]]))[0],
            x0=np.array([0.0, -1.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(-7.0, 4.5), (-7.0, 4.5), (-4.0, 4.0)],
        )
        po = res2.x
        l_opt = np.array([[np.exp(po[0]), 0.0], [po[2], np.exp(po[1])]])

    _, theta_opt, b_opt, sig_e2 = _eval(l_opt)
    psi = sig_e2 * (l_opt @ l_opt.T)
    return (theta_opt, b_opt, sig_e2, psi)


def test_block_diagonal_reml_matches_dense_nxn_reference_intercept_and_slope() -> None:
    rng = np.random.default_rng(222)
    n_subjects = 24
    n_features = 2
    rows_z, rows_c, sites_list, subjs_list, times_list = [], [], [], [], []

    for i in range(n_subjects):
        s_idx = i % 3
        u_int = rng.normal(0.0, 1.3, size=n_features)
        u_slp = 0.4 * u_int + rng.normal(0.0, 0.45, size=n_features)
        for v in range(3):
            t = float(v) + rng.uniform(-0.15, 0.15)
            c_val = rng.normal()
            y = (s_idx - 1.0) * 0.9 + 0.5 * t - 0.3 * c_val + u_int + u_slp * t + rng.normal(0.0, 0.25, size=n_features)
            rows_z.append(y)
            rows_c.append([t, c_val])
            sites_list.append(f"S{s_idx}")
            subjs_list.append(f"sub_{i:02d}")
            times_list.append(t)

    z_tr = np.vstack(rows_z)
    c_tr = np.vstack(rows_c)
    sites_tr = np.array(sites_list)
    subjs_tr = np.array(subjs_list)
    times_tr = np.array(times_list)

    uniq_sites = sorted(np.unique(sites_tr).tolist())
    s_oh = np.column_stack([(sites_tr == s).astype(np.float64) for s in uniq_sites])
    f_mat = np.hstack([s_oh, c_tr])
    reg_f = np.array([1e-8, 1e-8, 1e-8, 1e-2, 1e-2], dtype=np.float64)

    # 1. Random-intercept REML (q=1)
    lme_int = LongitudinalLMEEffects(solver="reml", ridge_alpha=1e-2).fit(z_tr, sites_tr, subjs_tr, c_tr)
    assert lme_int.beta_ is not None and lme_int.subject_intercepts_ is not None
    assert lme_int.var_e_ is not None and lme_int.var_u_ is not None
    for j in range(n_features):
        th_ref, b_ref, se2_ref, psi_ref = _dense_reml_reference_single_feature(
            z_tr[:, j], f_mat, subjs_tr, None, reg_f
        )
        assert np.allclose(lme_int.beta_[:, j], th_ref[3:], atol=1e-6)
        assert np.allclose(lme_int.subject_intercepts_[:, j], b_ref[:, 0], atol=1e-6)
        assert np.isclose(lme_int.var_e_[j], se2_ref, rtol=1e-5)
        assert np.isclose(lme_int.var_u_[j], psi_ref[0, 0], rtol=1e-5)

    # 2. Correlated random-intercept + random-slope REML (q=2)
    lme_slp = LongitudinalLMEEffects(solver="reml", ridge_alpha=1e-2).fit(
        z_tr, sites_tr, subjs_tr, c_tr, slope_tr=times_tr
    )
    t_std = (times_tr - float(np.mean(times_tr))) / float(np.std(times_tr))
    assert lme_slp.beta_ is not None and lme_slp.subject_intercepts_ is not None
    assert lme_slp.subject_slopes_ is not None and lme_slp.var_e_ is not None
    assert lme_slp.var_u_ is not None and lme_slp.var_slope_ is not None and lme_slp.cov_u_slope_ is not None
    for j in range(n_features):
        th_ref, b_ref, se2_ref, psi_ref = _dense_reml_reference_single_feature(
            z_tr[:, j], f_mat, subjs_tr, t_std, reg_f
        )
        assert np.allclose(lme_slp.beta_[:, j], th_ref[3:], atol=1e-5)
        assert np.allclose(lme_slp.subject_intercepts_[:, j], b_ref[:, 0], atol=1e-5)
        assert np.allclose(lme_slp.subject_slopes_[:, j], b_ref[:, 1], atol=1e-5)
        assert np.isclose(lme_slp.var_e_[j], se2_ref, rtol=1e-4)
        assert np.isclose(lme_slp.var_u_[j], psi_ref[0, 0], rtol=1e-4)
        assert np.isclose(lme_slp.var_slope_[j], psi_ref[1, 1], rtol=1e-4)
        assert np.isclose(lme_slp.cov_u_slope_[j], psi_ref[1, 0], atol=1e-4)


def test_toho_reml_random_slopes_oos_isolation_inverse_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(333)
    n_subjects = 48
    fcols = ["vol_0", "vol_1", "vol_2"]
    rows = []
    for i in range(n_subjects):
        s_idx = i % 3
        subj_int = rng.normal(0.0, 1.2, size=3)
        subj_slp = rng.normal(0.0, 0.25, size=3)
        for v in range(3):
            t = float(v)
            vals = (
                subj_int
                + (-0.3 + subj_slp) * t
                + (s_idx - 1) * 1.8
                + rng.normal(0.0, 0.08, size=3) * (0.8 + 0.3 * s_idx)
            )
            rows.append(
                {
                    "subject_id": f"S{i:03d}",
                    "site_id": f"Site_{s_idx}",
                    "time": t,
                    "vol_0": vals[0],
                    "vol_1": vals[1],
                    "vol_2": vals[2],
                }
            )
    df = pd.DataFrame(rows)
    tr_df = df[df["subject_id"] < "S036"].reset_index(drop=True)
    te_df = df[df["subject_id"] >= "S036"].reset_index(drop=True)

    # Validation: random_slope_col without subject_col fails fast
    with pytest.raises(ValueError, match="requires subject_col"):
        TohoHarmonizer(
            feature_cols=fcols, site_col="site_id", covar_cols=["time"], random_slope_col="time"
        ).fit(tr_df)

    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["time"],
        subject_col="subject_id",
        random_slope_col="time",
        lme_solver="reml",
        quantile_pre=False,
    ).fit(tr_df)

    tr_h = harm.transform(tr_df)
    te_h = harm.transform(te_df)
    assert isinstance(tr_h, pd.DataFrame) and isinstance(te_h, pd.DataFrame)

    # The site shifts are removed for new subjects. With four subjects per site, their own means also
    # differ between sites, so compare the shift that is left with the simulated one.
    shift = te_df["site_id"].map({"Site_0": -1.8, "Site_1": 0.0, "Site_2": 1.8}).to_numpy()[:, None]
    left = (te_h[fcols].to_numpy() - (te_df[fcols].to_numpy() - shift))
    left_by_site = np.stack([left[te_df["site_id"] == s].mean(axis=0) for s in ("Site_0", "Site_1", "Site_2")])
    assert np.max(np.ptp(left_by_site, axis=0)) < 0.35 * 3.6

    # The name of a new subject has no influence
    te_renamed = te_df.copy()
    te_renamed["subject_id"] = "unseen_" + te_renamed["subject_id"]
    te_h_renamed = harm.transform(te_renamed)
    assert isinstance(te_h_renamed, pd.DataFrame)
    assert np.allclose(te_h[fcols].to_numpy(), te_h_renamed[fcols].to_numpy(), atol=1e-12)

    # Exact analytical inverse on both returning train subjects and unseen test subjects
    tr_rec = harm.inverse_transform(tr_h)
    te_rec = harm.inverse_transform(te_h)
    assert isinstance(tr_rec, pd.DataFrame) and isinstance(te_rec, pd.DataFrame)
    assert np.allclose(tr_rec[fcols].to_numpy(), tr_df[fcols].to_numpy(), atol=1e-9)
    assert np.allclose(te_rec[fcols].to_numpy(), te_df[fcols].to_numpy(), atol=1e-9)

    # Within-subject slopes preserved accurately on returning subjects
    raw_slopes = [(g["vol_0"].iloc[-1] - g["vol_0"].iloc[0]) / 2.0 for _, g in tr_df.groupby("subject_id")]
    harm_slopes = [(g["vol_0"].iloc[-1] - g["vol_0"].iloc[0]) / 2.0 for _, g in tr_h.groupby("subject_id")]
    assert float(np.corrcoef(raw_slopes, harm_slopes)[0, 1]) > 0.99

    # Bit-identical pickle-free .toho save/load round-trip
    p = tmp_path / "reml_slope.toho"
    harm.save(p)
    reloaded = TohoHarmonizer.load(p)
    assert reloaded.lme_solver == "reml"
    assert reloaded.random_slope_col == "time"
    tr_re = reloaded.transform(tr_df)
    assert isinstance(tr_re, pd.DataFrame)
    assert np.allclose(tr_re[fcols].to_numpy(), tr_h[fcols].to_numpy(), atol=1e-12)
