"""Unit tests for Longitudinal BW-OT (crossed & nested designs, strict OOS subject isolation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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

    # Strict OOS subject isolation: renaming unseen subjects must yield identical output (u = 0)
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
