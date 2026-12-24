"""Out-of-sample, heteroscedastic, and longitudinal evaluation metrics for `toho` benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from toho._scoring import class_probabilities, class_splits, macro_auc, make_folds
from toho.covariates import CovariateDesignEncoder
from toho.diagnostics import audit_harmonization

_EPS = 1e-8


def centered_truth_r2(x_pred: np.ndarray, x_true: np.ndarray) -> float:
    """Mean per-feature R^2 against centered ground truth (invariant to arbitrary global offset)."""
    p_c = x_pred - np.mean(x_pred, axis=0, keepdims=True)
    t_c = x_true - np.mean(x_true, axis=0, keepdims=True)
    ss_res = np.sum((p_c - t_c) ** 2, axis=0)
    ss_tot = np.sum(t_c**2, axis=0)
    valid = ss_tot > _EPS
    if not np.any(valid):
        return 0.0
    return float(np.mean(1.0 - ss_res[valid] / ss_tot[valid]))


def small_site_error(x_harm: np.ndarray, x_true: np.ndarray, sites: np.ndarray, small_site: str) -> float:
    """Mean squared offset left at `small_site`, relative to the mean of the other sites.

    The offset of a site is the mean of `x_harm - x_true` over its rows, one value per feature. An offset
    that is the same at all sites is not an error.
    """
    offsets = pd.DataFrame(np.asarray(x_harm) - np.asarray(x_true)).groupby(np.asarray(sites)).mean()
    if small_site not in offsets.index or len(offsets) < 2:
        raise ValueError(f"Need rows of {small_site!r} and of at least one other site.")
    others = offsets.drop(index=small_site).mean()
    return float(np.mean((offsets.loc[small_site] - others) ** 2))


def batch_effect_kept(
    x_harm: np.ndarray, x_true: np.ndarray, levels: np.ndarray, true_shifts: pd.DataFrame
) -> float:
    """Share of the true differences between batch levels that is left in `x_harm`.

    The result is 0 if the effect is removed and 1 if it is unchanged. `true_shifts` has one row per level,
    as in `cohort.metadata["coil_shifts"]`. Pass the rows of one site to measure the effect at that site.
    """
    left = pd.DataFrame(np.asarray(x_harm) - np.asarray(x_true)).groupby(np.asarray(levels)).mean()
    if len(left) < 2:
        raise ValueError("Need rows of at least two batch levels.")
    left_c = left.to_numpy() - left.to_numpy().mean(axis=0)
    true = true_shifts.loc[left.index].to_numpy(dtype=np.float64)
    true_c = true - true.mean(axis=0)
    return float(np.sum(left_c * true_c) / max(float(np.sum(true_c**2)), _EPS))


def evaluate_cross_sectional_oos(
    raw_test_df: pd.DataFrame,
    harm_test_df: pd.DataFrame,
    x_true_test: np.ndarray,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    run_classifiers: bool = True,
) -> dict[str, Any]:
    """Compute strict out-of-sample site-removal and biological preservation metrics."""
    fcols = list(feature_cols)
    audit = audit_harmonization(
        raw_test_df,
        harm_test_df,
        feature_cols=fcols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        run_classifiers=run_classifiers,
    )
    x_h = harm_test_df[fcols].to_numpy(dtype=np.float64)
    metrics: dict[str, Any] = {
        "site_eta2": audit.mean_site_eta2_harmonized,
        "adj_site_eta2": audit.mean_site_eta2_adjusted_harmonized,
        "cov_frob": audit.cov_frob_harmonized,
        "site_lr_auc": audit.oos_site_lr_auc_harmonized,
        "site_rf_auc": audit.oos_site_rf_auc_harmonized,
        "truth_r2": centered_truth_r2(x_h, x_true_test),
    }
    for col, info in audit.covar_preservation.items():
        metrics[f"{col}_{info['metric']}"] = info["harmonized"]
    return metrics


def _residualize_bio_mean(
    x: np.ndarray,
    df: pd.DataFrame,
    *,
    covar_cols: Sequence[str],
    spline_cols: Sequence[str],
) -> np.ndarray:
    """Remove smooth biological mean trends so variance metrics isolate true scale/heteroscedasticity."""
    enc = CovariateDesignEncoder(covar_cols=covar_cols, spline_cols=spline_cols)
    c_mat = enc.fit_transform(df)
    if c_mat is None or c_mat.shape[1] == 0:
        return x - np.mean(x, axis=0, keepdims=True)
    design = np.hstack([np.ones((len(df), 1), dtype=np.float64), c_mat])
    reg = np.eye(design.shape[1], dtype=np.float64) * 1e-2
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ x)
    return np.asarray(x - design @ coef, dtype=np.float64)


def evaluate_heteroscedastic_fidelity(
    df: pd.DataFrame,
    harm_df: pd.DataFrame,
    x_true: np.ndarray,
    feature_cols: Sequence[str],
    *,
    sex_col: str = "sex",
    age_col: str = "age",
    n_age_bins: int = 4,
) -> dict[str, float]:
    """Measure sex and lifespan log-variance preservation relative to biological ground truth."""
    fcols = list(feature_cols)
    x_h = harm_df[fcols].to_numpy(dtype=np.float64)
    r_h = _residualize_bio_mean(x_h, df, covar_cols=[age_col, sex_col], spline_cols=[age_col])
    r_t = _residualize_bio_mean(x_true, df, covar_cols=[age_col, sex_col], spline_cols=[age_col])

    # Sex log-variance ratio MAE: |log(Var(M)/Var(F))_harm - log(Var(M)/Var(F))_true|
    sex_vals = df[sex_col].astype(str).to_numpy()
    uniq_sex = sorted(np.unique(sex_vals).tolist())
    m0 = sex_vals == uniq_sex[0]
    m1 = sex_vals == uniq_sex[1]
    lvr_h = np.log((np.var(r_h[m1], axis=0) + _EPS) / (np.var(r_h[m0], axis=0) + _EPS))
    lvr_t = np.log((np.var(r_t[m1], axis=0) + _EPS) / (np.var(r_t[m0], axis=0) + _EPS))
    sex_log_var_mae = float(np.mean(np.abs(lvr_h - lvr_t)))

    # Age-bin log-variance ratio MAE across age quartiles
    age = df[age_col].to_numpy(dtype=np.float64)
    edges = np.quantile(age, np.linspace(0.0, 1.0, n_age_bins + 1))
    var_h_all = np.var(r_h, axis=0) + _EPS
    var_t_all = np.var(r_t, axis=0) + _EPS
    bin_errs: list[float] = []
    for b in range(n_age_bins):
        mask = (age >= edges[b]) & (age <= edges[b + 1] if b == n_age_bins - 1 else age < edges[b + 1])
        if int(np.sum(mask)) < 4:
            continue
        lv_h = np.log((np.var(r_h[mask], axis=0) + _EPS) / var_h_all)
        lv_t = np.log((np.var(r_t[mask], axis=0) + _EPS) / var_t_all)
        bin_errs.append(float(np.mean(np.abs(lv_h - lv_t))))
    age_het_log_var_mae = float(np.mean(bin_errs)) if bin_errs else 0.0

    return {
        "sex_log_var_mae": sex_log_var_mae,
        "age_het_log_var_mae": age_het_log_var_mae,
    }


def cross_scanner_fingerprinting_1nn(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    subject_col: str = "subject_id",
) -> float:
    """Fraction of scans whose nearest cross-site neighbor belongs to the same subject."""
    x = df[list(feature_cols)].to_numpy(dtype=np.float64)
    sd = np.std(x, axis=0)
    z = (x - np.mean(x, axis=0)) / np.where(sd > _EPS, sd, 1.0)
    sites = df[site_col].astype(str).to_numpy()
    subjs = df[subject_col].astype(str).to_numpy()

    diff = z[:, None, :] - z[None, :, :]
    dists = np.sum(diff**2, axis=2)
    same_site = sites[:, None] == sites[None, :]
    dists = np.where(same_site, np.inf, dists)
    nn_idx = np.argmin(dists, axis=1)
    return float(np.mean(subjs[nn_idx] == subjs))


def _subject_slopes(
    x: np.ndarray,
    subjects: np.ndarray,
    times: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Compute per-subject OLS slope vs. time across all features."""
    uniq = sorted(np.unique(subjects).tolist())
    slopes: list[np.ndarray] = []
    kept: list[str] = []
    for sub in uniq:
        m = subjects == sub
        t_s = times[m]
        if len(t_s) < 2:
            continue
        t_c = t_s - np.mean(t_s)
        denom = float(np.sum(t_c**2))
        if denom <= _EPS:
            continue
        y_s = x[m]
        y_c = y_s - np.mean(y_s, axis=0, keepdims=True)
        slopes.append((t_c @ y_c) / denom)
        kept.append(sub)
    return (kept, np.vstack(slopes))


def _cohens_d_mean(x: np.ndarray, is_case: np.ndarray) -> float:
    """Mean signed Cohen's d (case - control) across features."""
    x1 = x[is_case]
    x0 = x[~is_case]
    mu1 = np.mean(x1, axis=0)
    mu0 = np.mean(x0, axis=0)
    v1 = np.var(x1, axis=0, ddof=1)
    v0 = np.var(x0, axis=0, ddof=1)
    n1, n0 = len(x1), len(x0)
    pooled_sd = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / max(n1 + n0 - 2, 1))
    pooled_sd = np.where(pooled_sd > _EPS, pooled_sd, 1.0)
    return float(np.mean((mu1 - mu0) / pooled_sd))


def evaluate_longitudinal_nested(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    x_true: np.ndarray,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    subject_col: str = "subject_id",
    time_col: str = "time",
    group_col: str = "dx",
    case_label: str = "AD",
) -> dict[str, float]:
    """Evaluate nested longitudinal slope preservation, group Cohen's d fidelity, and site removal."""
    fcols = list(feature_cols)
    x_h = harm_df[fcols].to_numpy(dtype=np.float64)
    subjs = raw_df[subject_col].astype(str).to_numpy()
    times = raw_df[time_col].to_numpy(dtype=np.float64)
    groups = raw_df[group_col].astype(str).to_numpy()

    _, slopes_h = _subject_slopes(x_h, subjs, times)
    _, slopes_t = _subject_slopes(x_true, subjs, times)
    slope_mae = float(np.mean(np.abs(slopes_h - slopes_t)))
    rhos = [float(spearmanr(slopes_h[:, j], slopes_t[:, j]).statistic) for j in range(x_h.shape[1])]
    slope_spearman = float(np.mean(rhos))

    # Subject-level mean values for group Cohen's d (AD vs CN)
    uniq_subjs = sorted(np.unique(subjs).tolist())
    sub_h = np.vstack([np.mean(x_h[subjs == u], axis=0) for u in uniq_subjs])
    sub_t = np.vstack([np.mean(x_true[subjs == u], axis=0) for u in uniq_subjs])
    sub_case = np.array([groups[subjs == u][0] == case_label for u in uniq_subjs], dtype=bool)
    d_true = _cohens_d_mean(sub_t, sub_case)
    d_harm = _cohens_d_mean(sub_h, sub_case)

    audit = audit_harmonization(
        raw_df,
        harm_df,
        feature_cols=fcols,
        site_col=site_col,
        covar_cols=[time_col, group_col],
        run_classifiers=False,
    )
    return {
        "adj_site_eta2": float(audit.mean_site_eta2_adjusted_harmonized or 0.0),
        "cov_frob": audit.cov_frob_harmonized,
        "slope_mae": slope_mae,
        "slope_spearman": slope_spearman,
        "group_d_true": d_true,
        "group_d_harm": d_harm,
        "group_d_abs_err": abs(d_harm - d_true),
    }


def grouped_oos_site_rf_auc(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    group_col: str = "subject_id",
    n_splits: int = 5,
    random_state: int = 42,
) -> float | None:
    """Subject-grouped OOS RF macro-OVR Site AUC (prevents traveling-subject fold leakage)."""
    x = df[list(feature_cols)].to_numpy(dtype=np.float64)
    sites = df[site_col].astype(str).to_numpy()
    groups = df[group_col].astype(str).to_numpy()
    y = np.asarray(pd.Categorical(sites).codes, dtype=np.int64)
    splits = class_splits(y, groups=groups, min_count=2, n_splits=n_splits, random_state=random_state)
    if splits is None:
        return None
    probs = class_probabilities(
        make_folds(x, splits),
        y,
        lambda: RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state, n_jobs=1),
    )
    return macro_auc(y, probs)


def evaluate_cov_drift_preservation(
    df: pd.DataFrame,
    harm_df: pd.DataFrame,
    x_true: np.ndarray,
    feature_cols: Sequence[str],
    *,
    age_col: str = "age",
    sex_col: str = "sex",
) -> dict[str, float]:
    """Measure preservation of young-vs-old biological correlation matrix shift (S2)."""
    fcols = list(feature_cols)
    x_h = harm_df[fcols].to_numpy(dtype=np.float64)
    r_h = _residualize_bio_mean(x_h, df, covar_cols=[age_col, sex_col], spline_cols=[age_col])
    r_t = _residualize_bio_mean(x_true, df, covar_cols=[age_col, sex_col], spline_cols=[age_col])

    age = df[age_col].to_numpy(dtype=np.float64)
    q_lo, q_hi = np.quantile(age, [0.35, 0.65])
    m_young = age <= q_lo
    m_old = age >= q_hi

    p = len(fcols)
    triu = np.triu_indices(p, k=1)
    c_hy = np.corrcoef(r_h[m_young], rowvar=False)[triu]
    c_ho = np.corrcoef(r_h[m_old], rowvar=False)[triu]
    c_ty = np.corrcoef(r_t[m_young], rowvar=False)[triu]
    c_to = np.corrcoef(r_t[m_old], rowvar=False)[triu]

    return {
        "corr_mae_young": float(np.mean(np.abs(c_hy - c_ty))),
        "corr_mae_old": float(np.mean(np.abs(c_ho - c_to))),
        "corr_shift_mae": float(np.mean(np.abs((c_hy - c_ho) - (c_ty - c_to)))),
    }


def evaluate_domain_bounds(
    harm_df: pd.DataFrame,
    *,
    pos_cols: Sequence[str],
    bnd_cols: Sequence[str],
    zi_cols: Sequence[str],
) -> dict[str, float]:
    """Measure negativity and [0, 1] bound-violation rates on constrained tabular domains (S3)."""
    pos_arr = harm_df[list(pos_cols)].to_numpy(dtype=np.float64)
    bnd_arr = harm_df[list(bnd_cols)].to_numpy(dtype=np.float64)
    zi_arr = harm_df[list(zi_cols)].to_numpy(dtype=np.float64)
    return {
        "pos_neg_rate": float(np.mean(pos_arr < 0.0)),
        "bnd_oob_rate": float(np.mean((bnd_arr < 0.0) | (bnd_arr > 1.0))),
        "zi_neg_rate": float(np.mean(zi_arr < 0.0)),
    }


def evaluate_normative_calibration(
    harm_train_df: pd.DataFrame,
    harm_test_df: pd.DataFrame,
    z_latent_test: np.ndarray,
    outlier_mask_test: np.ndarray,
    mahalanobis_true_test: np.ndarray,
    feature_cols: Sequence[str],
    *,
    covar_cols: Sequence[str] = ("age", "sex"),
    spline_cols: Sequence[str] = ("age",),
) -> dict[str, float | None]:
    """Evaluate downstream site-blind normative z-score recovery, extreme-tail recall, and Mahalanobis fidelity."""
    fcols = list(feature_cols)
    x_tr = harm_train_df[fcols].to_numpy(dtype=np.float64)
    x_te = harm_test_df[fcols].to_numpy(dtype=np.float64)

    enc = CovariateDesignEncoder(covar_cols=covar_cols, spline_cols=spline_cols).fit(harm_train_df)
    c_tr = enc.transform(harm_train_df)
    c_te = enc.transform(harm_test_df)

    if c_tr is not None and c_te is not None and c_tr.shape[1] > 0:
        d_tr = np.hstack([np.ones((len(x_tr), 1), dtype=np.float64), c_tr])
        d_te = np.hstack([np.ones((len(x_te), 1), dtype=np.float64), c_te])
        reg = np.eye(d_tr.shape[1], dtype=np.float64) * 1e-2
        reg[0, 0] = 0.0
        coef = np.linalg.solve(d_tr.T @ d_tr + reg, d_tr.T @ x_tr)
        r_tr = x_tr - d_tr @ coef
        r_te = x_te - d_te @ coef
    else:
        mu = np.mean(x_tr, axis=0, keepdims=True)
        r_tr = x_tr - mu
        r_te = x_te - mu

    sd_tr = np.std(r_tr, axis=0)
    sd_tr = np.where(sd_tr > _EPS, sd_tr, 1.0)
    z_hat_te = r_te / sd_tr[None, :]

    z_mae = float(np.mean(np.abs(z_hat_te - z_latent_test)))
    corrs = []
    for j in range(z_hat_te.shape[1]):
        if np.std(z_hat_te[:, j]) > _EPS and np.std(z_latent_test[:, j]) > _EPS:
            corrs.append(float(np.corrcoef(z_hat_te[:, j], z_latent_test[:, j])[0, 1]))
    z_corr = float(np.mean(corrs)) if corrs else 0.0

    # Multivariate Mahalanobis distance recovery using train Ledoit-Wolf precision
    lw = LedoitWolf().fit(r_tr)
    prec_tr = np.linalg.inv(np.asarray(lw.covariance_, dtype=np.float64) + 1e-4 * np.eye(r_tr.shape[1]))
    maha_hat = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", r_te, prec_tr, r_te), 0.0))
    maha_rho = float(spearmanr(maha_hat, mahalanobis_true_test).statistic)

    out_auroc: float | None = None
    out_recall: float | None = None
    ctrl_fpr: float | None = None
    if bool(np.any(outlier_mask_test)) and not bool(np.all(outlier_mask_test)):
        abs_z = np.abs(z_hat_te).ravel()
        labels = outlier_mask_test.ravel().astype(np.int64)
        out_auroc = float(roc_auc_score(labels, abs_z))
        out_recall = float(np.mean(abs_z[labels == 1] >= 2.0))
        ctrl_fpr = float(np.mean(abs_z[labels == 0] >= 2.0))

    return {
        "z_mae": z_mae,
        "z_corr": z_corr,
        "maha_spearman": maha_rho,
        "outlier_auroc": out_auroc,
        "outlier_recall_2sd": out_recall,
        "control_fpr_2sd": ctrl_fpr,
    }
