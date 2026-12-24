"""Continuous nuisance / acquisition-IQM residualization with biological orthogonalization and SVD-GCV.

Provides `ContinuousNuisanceModel` (P3.1): a strictly train-fitted, analytically invertible
additive/spline nuisance operator that:
1. Encodes continuous (linear or cubic B-spline) and optional categorical nuisance columns using
   `CovariateDesignEncoder`.
2. Explicitly projects the nuisance design matrix orthogonal to `[1, C_bio]` via a train-fitted
   Frisch-Waugh-Lovell projection `W_orth`. On training rows, the removed effect is uncorrelated
   with the protected covariates, except where out-of-distribution damping changes it. New rows have
   no such guarantee.
3. Selects per-feature ridge regularization via vectorized closed-form SVD Generalized Cross-Validation
   (GCV) including an exact null-model (`lambda = inf`) guardrail so features unaffected by
   acquisition nuisance are left untouched rather than overfitted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.covariance import LedoitWolf

from toho.covariates import CovariateDesignEncoder, _is_categorical_series
from toho.transport import blas_thread_limit

_EPS = 1e-10
_GCV_GRID = np.logspace(-2.0, 5.0, 29, dtype=np.float64)
_GCV_GAMMA = 1.4  # Standard mgcv/Kim-Gu GCV complexity inflation preventing small-N under-smoothing
_OOD_QUANTILE = 0.95
_MAX_LOSO_FOLDS = 12
_COLLINEAR_TOL = 1e-7

NuisanceAlphaMode = float | Literal["gcv"]


def _fit_orthogonal_projection(
    m_tr: np.ndarray,
    c_tr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit linear projection `W_orth` projecting `m_tr` onto `[1, c_tr]` on training data.

    Returns `(m_orth, w_orth)` where `m_orth = m_tr - [1, c_tr] @ w_orth` has zero sample mean
    and is orthogonal to every protected biological column in `c_tr`.
    """
    n = m_tr.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    if c_tr is None or c_tr.shape[1] == 0:
        w_orth = np.mean(m_tr, axis=0, keepdims=True)
        return (m_tr - w_orth, np.asarray(w_orth, dtype=np.float64))

    c_aug = np.hstack([ones, c_tr])
    n_aug = c_aug.shape[1]
    gram = c_aug.T @ c_aug
    reg = np.zeros((n_aug, n_aug), dtype=np.float64)
    reg[1:, 1:] = 1e-8 * np.eye(n_aug - 1, dtype=np.float64)
    gram[0, 0] += 1e-12
    w_orth = np.linalg.solve(gram + reg, c_aug.T @ m_tr)
    m_orth = m_tr - c_aug @ w_orth
    return (np.asarray(m_orth, dtype=np.float64), np.asarray(w_orth, dtype=np.float64))


def _drop_collinear_directions(m_fit: np.ndarray, applied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove the directions of `m_fit` that keep almost none of their variance in `applied`.

    `m_fit` is `applied` after a further projection. A direction that the projection explains
    completely leaves only rounding error, and a slope fitted on it is arbitrary.

    Returns `m_fit` without these directions, and the largest relative load of each column on them.
    """
    loads = np.zeros(applied.shape[1], dtype=np.float64)
    _, s, vt = np.linalg.svd(applied, full_matrices=False)
    keep = s > _COLLINEAR_TOL * max(float(np.max(s, initial=0.0)), _EPS)
    if not np.any(keep):
        return (m_fit, loads)
    whiten = vt[keep].T / s[keep]
    # Squared singular values are the shares of variance that remain after the projection
    u, share_root, dirs = np.linalg.svd(m_fit @ whiten, full_matrices=False)
    lost = share_root**2 < _COLLINEAR_TOL
    if not np.any(lost):
        return (m_fit, loads)
    weights = np.abs(whiten @ dirs[lost].T) * np.linalg.norm(applied, axis=0)[:, None]
    loads = np.max(weights / np.max(weights, axis=0, keepdims=True), axis=1)
    return (np.asarray((u[:, ~lost] * share_root[~lost]) @ dirs[~lost] @ (s[keep, None] * vt[keep])), loads)


def _apply_orthogonal_projection(
    m_arr: np.ndarray,
    c_arr: np.ndarray | None,
    w_orth: np.ndarray,
) -> np.ndarray:
    """Apply frozen training orthogonal projection `W_orth` to `m_arr`."""
    n = m_arr.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    if c_arr is None or c_arr.shape[1] == 0:
        if w_orth.shape[0] != 1:
            raise ValueError(
                "Biological covariates were used to orthogonalize nuisance at fit() time and must be provided at transform()."
            )
        return np.asarray(m_arr - ones @ w_orth, dtype=np.float64)
    c_aug = np.hstack([ones, c_arr])
    if c_aug.shape[1] != w_orth.shape[0]:
        raise ValueError(
            f"Covariate width mismatch during nuisance orthogonalization: expected {w_orth.shape[0] - 1}, got {c_arr.shape[1]}."
        )
    return np.asarray(m_arr - c_aug @ w_orth, dtype=np.float64)


def _fit_ridge_svd_gcv(
    m_orth: np.ndarray,
    y_centered: np.ndarray,
    ridge_alpha: NuisanceAlphaMode = "gcv",
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-feature ridge coefficients `theta` for `y_centered ~ m_orth @ theta`.

    When `ridge_alpha="gcv"`:
    - If `groups` is provided with at least 3 distinct groups (e.g., training sites in hybrid
      mode), performs fast SVD-based Leave-One-Group-Out (or balanced K-group) cross-validation
      across the regularization grid plus the null model (`lambda = inf`, `theta = 0`) so
      selected penalties directly optimize cross-site generalization.
    - Otherwise, solves closed-form Generalized Cross-Validation with complexity inflation
      (`gamma = 1.4`) plus the null model guardrail using a single thin SVD.

    Returns
    -------
    tuple[ndarray, ndarray]
        `(theta, selected_alphas)` with shapes `(n_nuis, n_features)` and `(n_features,)`.
    """
    n, k = m_orth.shape
    p = y_centered.shape[1]
    if n < 2 or k == 0 or p == 0:
        return (
            np.zeros((k, p), dtype=np.float64),
            np.full(p, np.inf, dtype=np.float64),
        )

    with blas_thread_limit(min(n, k)):
        u, s, vt = np.linalg.svd(m_orth, full_matrices=False)
    # Drop numerically zero singular directions
    tol = float(s[0]) * max(n, k) * 1e-12 if len(s) > 0 else 0.0
    keep = s > max(tol, _EPS)
    if not np.any(keep):
        return (
            np.zeros((k, p), dtype=np.float64),
            np.full(p, np.inf, dtype=np.float64),
        )

    u = u[:, keep]
    s = s[keep]
    v = vt[keep, :].T  # (k, r)
    s2 = s**2  # (r,)
    yu = u.T @ y_centered  # (r, p)

    if isinstance(ridge_alpha, str):
        if ridge_alpha != "gcv":
            raise ValueError(f"nuisance_ridge_alpha must be 'gcv' or a float >= 0; got {ridge_alpha!r}.")

        use_grouped = False
        fold_masks: list[np.ndarray] = []
        if groups is not None and len(groups) == n:
            g_str = np.asarray(groups, dtype=str)
            uniq_g = sorted(np.unique(g_str).tolist())
            if len(uniq_g) >= 3:
                if len(uniq_g) <= _MAX_LOSO_FOLDS:
                    fold_masks = [g_str == g for g in uniq_g]
                else:
                    # Pack sites round-robin by size into balanced group folds
                    counts = [(int(np.sum(g_str == g)), g) for g in uniq_g]
                    counts.sort(reverse=True)
                    bins: list[list[str]] = [[] for _ in range(_MAX_LOSO_FOLDS)]
                    for idx_c, (_, g) in enumerate(counts):
                        bins[idx_c % _MAX_LOSO_FOLDS].append(g)
                    fold_masks = [np.isin(g_str, b) for b in bins if b]
                use_grouped = all(int(np.sum(~m)) >= 2 and int(np.sum(m)) >= 1 for m in fold_masks)

        if use_grouped:
            n_grid = len(_GCV_GRID)
            cv_sse = np.zeros((n_grid + 1, p), dtype=np.float64)
            if k <= n:
                # Exact downdated K x K normal-equation eigh per fold (10-20x faster than N x K SVD)
                g_full = m_orth.T @ m_orth  # (k, k)
                b_full = m_orth.T @ y_centered  # (k, p)
                with blas_thread_limit(k):
                    for va_mask in fold_masks:
                        m_va = m_orth[va_mask]
                        y_va = y_centered[va_mask]
                        n_sub = int(n - m_va.shape[0])
                        # Null model (lambda = inf)
                        y_va_ss = np.sum(y_va**2, axis=0)
                        cv_sse[n_grid] += y_va_ss
                        g_tr = g_full - (m_va.T @ m_va)
                        g_tr = 0.5 * (g_tr + g_tr.T)
                        b_tr = b_full - (m_va.T @ y_va)
                        eigvals, eigvecs = linalg.eigh(g_tr)
                        d_max = float(eigvals[-1]) if len(eigvals) > 0 else 0.0
                        s_max = float(np.sqrt(max(d_max, 0.0)))
                        s_tol = max(s_max * max(n_sub, k) * 1e-12, _EPS)
                        kf = eigvals > (s_tol * s_tol)
                        if not np.any(kf):
                            cv_sse[:n_grid] += y_va_ss[None, :]
                            continue
                        dk = np.maximum(eigvals[kf], 0.0)
                        vk = eigvecs[:, kf]  # (k, r_f)
                        mvf = m_va @ vk  # (n_va, r_f)
                        vbf = vk.T @ b_tr  # (r_f, p)
                        for g_i, lam in enumerate(_GCV_GRID):
                            inv_f = 1.0 / (dk + float(lam))
                            pred_va = mvf @ (inv_f[:, None] * vbf)
                            cv_sse[g_i] += np.sum((y_va - pred_va) ** 2, axis=0)
            else:
                with blas_thread_limit(n):
                    for va_mask in fold_masks:
                        tr_mask = ~va_mask
                        m_sub = m_orth[tr_mask]
                        y_sub = y_centered[tr_mask]
                        m_va = m_orth[va_mask]
                        y_va = y_centered[va_mask]
                        y_va_ss = np.sum(y_va**2, axis=0)
                        cv_sse[n_grid] += y_va_ss
                        uf, sf, vtf = np.linalg.svd(m_sub, full_matrices=False)
                        tolf = float(sf[0]) * max(m_sub.shape) * 1e-12 if len(sf) > 0 else 0.0
                        kf = sf > max(tolf, _EPS)
                        if not np.any(kf):
                            cv_sse[:n_grid] += y_va_ss[None, :]
                            continue
                        uf = uf[:, kf]
                        sf = sf[kf]
                        vf = vtf[kf, :].T
                        sf2 = sf**2
                        yuf = uf.T @ y_sub
                        mvf = m_va @ vf
                        for g_i, lam in enumerate(_GCV_GRID):
                            scales_f = sf / (sf2 + float(lam))
                            pred_va = mvf @ (scales_f[:, None] * yuf)
                            cv_sse[g_i] += np.sum((y_va - pred_va) ** 2, axis=0)

            best_idx = np.argmin(cv_sse, axis=0)
            best_alpha = np.where(
                best_idx < n_grid,
                _GCV_GRID[np.minimum(best_idx, n_grid - 1)],
                np.inf,
            ).astype(np.float64)
        else:
            # Evaluate inflated GCV (gamma = 1.4) across grid + null model (lambda = inf)
            s_tot = np.sum(y_centered**2, axis=0)  # (p,)
            yu2 = yu**2  # (r, p)
            s_perp = np.maximum(0.0, s_tot - np.sum(yu2, axis=0))  # (p,)

            n_f = float(n)
            null_denom = max(1.0 - 1.0 / n_f, 1e-6) ** 2
            best_gcv = (s_tot / n_f) / null_denom
            best_alpha = np.full(p, np.inf, dtype=np.float64)

            for lam in _GCV_GRID:
                f_k = s2 / (s2 + lam)  # (r,)
                df = _GCV_GAMMA * float(np.sum(f_k)) + 1.0
                if df >= n_f - 1e-3:
                    continue
                denom = max(1.0 - df / n_f, 1e-6) ** 2
                one_minus_f2 = (1.0 - f_k) ** 2  # (r,)
                rss = s_perp + one_minus_f2 @ yu2  # (p,)
                gcv = (rss / n_f) / denom
                improved = gcv < best_gcv
                if np.any(improved):
                    best_gcv[improved] = gcv[improved]
                    best_alpha[improved] = float(lam)

        theta = np.zeros((k, p), dtype=np.float64)
        active = np.isfinite(best_alpha)
        if np.any(active):
            act_alphas = best_alpha[active]  # (p_act,)
            # (r, p_act)
            scales = s[:, None] / (s2[:, None] + act_alphas[None, :])
            theta[:, active] = v @ (scales * yu[:, active])
        return (theta, best_alpha)

    lam_f = float(ridge_alpha)
    if lam_f < 0.0 or not np.isfinite(lam_f):
        raise ValueError(f"nuisance_ridge_alpha must be 'gcv' or a finite float >= 0; got {ridge_alpha!r}.")
    scales = s / (s2 + max(lam_f, _EPS))
    theta = v @ (scales[:, None] * yu)
    return (np.asarray(theta, dtype=np.float64), np.full(p, lam_f, dtype=np.float64))


class ContinuousNuisanceModel:
    """Train-fitted continuous/spline nuisance removal operator with biological protection.

    Fits an additive/spline model `M_nuis` on training residuals using Frisch-Waugh-Lovell
    orthogonalization against protected biological covariates `C_bio` and closed-form SVD-GCV
    ridge regularization.

    Parameters
    ----------
    nuisance_cols : Sequence[str], optional
        Nuisance column names (numeric or categorical, auto-detected on DataFrames).
    nuisance_spline_cols : Sequence[str], optional
        Numeric nuisance columns expanded with cubic B-splines (linear boundary extrapolation).
    n_knots : int, default=4
        Number of knots per nuisance B-spline column.
    ridge_alpha : float or "gcv", default="gcv"
        Per-feature ridge penalty (`"gcv"` performs closed-form SVD Generalized Cross-Validation
        with automatic null-model shrinkage for unaffected features).
    orthogonalize_bio : bool, default=True
        If True (default), subtracts only the nuisance component orthogonal to `[1, C_bio]`
        (`M_orth @ theta`). On training rows, this is uncorrelated with the protected covariates,
        except where out-of-distribution damping changes it. If False, subtracts centered `M_nuis @ theta` using the FWL joint slope
        `theta` (full joint deconfounding when nuisance is a pure site proxy confounded with
        biology).
    """

    def __init__(
        self,
        nuisance_cols: Sequence[str] | None = None,
        nuisance_spline_cols: Sequence[str] | None = None,
        n_knots: int = 4,
        ridge_alpha: NuisanceAlphaMode = "gcv",
        orthogonalize_bio: bool = True,
        clip_quantiles: tuple[float, float] | None = (0.005, 0.995),
    ) -> None:
        self.nuisance_cols = list(nuisance_cols) if nuisance_cols is not None else []
        self.nuisance_spline_cols = (
            list(nuisance_spline_cols) if nuisance_spline_cols is not None else []
        )
        self.n_knots = max(3, int(n_knots))
        self.ridge_alpha: NuisanceAlphaMode = ridge_alpha
        self.orthogonalize_bio = bool(orthogonalize_bio)
        if clip_quantiles is not None:
            q_lo, q_hi = float(clip_quantiles[0]), float(clip_quantiles[1])
            if not (0.0 <= q_lo < q_hi <= 1.0):
                raise ValueError(
                    f"clip_quantiles must satisfy 0.0 <= q_lo < q_hi <= 1.0; got {clip_quantiles!r}."
                )
            self.clip_quantiles: tuple[float, float] | None = (q_lo, q_hi)
        else:
            self.clip_quantiles = None

        self.encoder_: CovariateDesignEncoder | None = None
        self.clip_cols_: list[str] = []
        self.clip_lo_: np.ndarray | None = None
        self.clip_hi_: np.ndarray | None = None
        self.w_orth_: np.ndarray | None = None
        self.m_mean_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.alphas_: np.ndarray | None = None
        self.ood_cov_inv_: np.ndarray | None = None
        self.ood_d2_thresh_: float | None = None
        self.n_nuisance_features_: int = 0
        self.collinear_cols_: list[str] = []
        self.is_fitted_: bool = False

    def _fit_and_clip(
        self,
        nuis_data: pd.DataFrame | np.ndarray | None,
    ) -> pd.DataFrame | np.ndarray | None:
        """Learn train-only winsorization bounds on numeric nuisance inputs and return clipped copy."""
        self.clip_cols_ = []
        self.clip_lo_ = None
        self.clip_hi_ = None
        if nuis_data is None or self.clip_quantiles is None:
            return nuis_data
        q_lo, q_hi = self.clip_quantiles
        if isinstance(nuis_data, np.ndarray):
            arr = np.asarray(nuis_data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] == 0:
                return nuis_data
            if not np.all(np.isfinite(arr)):
                return nuis_data
            lo = np.quantile(arr, q_lo, axis=0)
            hi = np.quantile(arr, q_hi, axis=0)
            self.clip_lo_ = np.asarray(lo, dtype=np.float64)
            self.clip_hi_ = np.asarray(hi, dtype=np.float64)
            return np.asarray(
                np.clip(arr, self.clip_lo_[None, :], self.clip_hi_[None, :]),
                dtype=np.float64,
            )
        if isinstance(nuis_data, pd.DataFrame):
            cand_cols = list(dict.fromkeys([*self.nuisance_cols, *self.nuisance_spline_cols]))
            num_cols = [
                c
                for c in cand_cols
                if c in nuis_data.columns and not _is_categorical_series(nuis_data[c])
            ]
            if not num_cols or len(nuis_data) < 5:
                return nuis_data
            vals = nuis_data[num_cols].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                return nuis_data
            lo = np.quantile(vals, q_lo, axis=0)
            hi = np.quantile(vals, q_hi, axis=0)
            self.clip_cols_ = num_cols
            self.clip_lo_ = np.asarray(lo, dtype=np.float64)
            self.clip_hi_ = np.asarray(hi, dtype=np.float64)
            clipped: pd.DataFrame = nuis_data.copy()
            for j, c in enumerate(num_cols):
                clipped[c] = np.clip(vals[:, j], float(lo[j]), float(hi[j]))
            return clipped
        return nuis_data

    def _apply_clip(
        self,
        nuis_data: pd.DataFrame | np.ndarray | None,
    ) -> pd.DataFrame | np.ndarray | None:
        """Apply frozen training winsorization bounds to numeric nuisance inputs."""
        if nuis_data is None or self.clip_lo_ is None or self.clip_hi_ is None:
            return nuis_data
        if isinstance(nuis_data, np.ndarray):
            arr = np.asarray(nuis_data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == self.clip_lo_.shape[0]:
                return np.asarray(
                    np.clip(arr, self.clip_lo_[None, :], self.clip_hi_[None, :]),
                    dtype=np.float64,
                )
            return nuis_data
        if isinstance(nuis_data, pd.DataFrame) and self.clip_cols_:
            if len(nuis_data) == 0 or not all(c in nuis_data.columns for c in self.clip_cols_):
                return nuis_data
            clipped: pd.DataFrame = nuis_data.copy()
            vals = nuis_data[self.clip_cols_].to_numpy(dtype=np.float64)
            for j, c in enumerate(self.clip_cols_):
                clipped[c] = np.clip(vals[:, j], float(self.clip_lo_[j]), float(self.clip_hi_[j]))
            return clipped
        return nuis_data

    def fit(
        self,
        resid_tr: np.ndarray,
        nuis_data: pd.DataFrame | np.ndarray | None,
        c_tr: np.ndarray | None = None,
        *,
        fit_only: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> ContinuousNuisanceModel:
        """Fit nuisance encoder, biological projection, OOD Mahalanobis guard, and SVD-GCV/LOSO slopes.

        The slopes are also adjusted for the covariates in `fit_only`. `predict_effect()` does not
        need these.
        """
        self.collinear_cols_ = []
        nuis_clipped = self._fit_and_clip(nuis_data)
        self.encoder_ = CovariateDesignEncoder(
            covar_cols=self.nuisance_cols,
            spline_cols=self.nuisance_spline_cols,
            n_knots=self.n_knots,
        )
        m_tr = self.encoder_.fit_transform(nuis_clipped)
        if m_tr is None or m_tr.shape[1] == 0:
            self.n_nuisance_features_ = 0
            self.w_orth_ = None
            self.m_mean_ = None
            self.theta_ = None
            self.ood_cov_inv_ = None
            self.ood_d2_thresh_ = None
            self.alphas_ = np.full(resid_tr.shape[1], np.inf, dtype=np.float64)
            self.is_fitted_ = True
            return self

        self.n_nuisance_features_ = int(m_tr.shape[1])
        self.m_mean_ = np.mean(m_tr, axis=0)
        # Always orthogonalize M against [1, C_bio] to obtain exact FWL slopes theta
        m_orth, w_orth = _fit_orthogonal_projection(m_tr, c_tr)
        self.w_orth_ = w_orth

        y_centered = resid_tr - np.mean(resid_tr, axis=0, keepdims=True)
        m_fit = m_orth
        if fit_only is not None:
            adjust = fit_only if c_tr is None else np.hstack([c_tr, fit_only])
            m_fit, _ = _fit_orthogonal_projection(m_tr, adjust)
            # predict_effect() applies the slopes to columns that are not adjusted for `fit_only`
            applied = m_orth if self.orthogonalize_bio else m_tr - self.m_mean_
            m_fit, loads = _drop_collinear_directions(m_fit, applied)
            src = np.asarray(self.encoder_.output_sources(), dtype=object)
            self.collinear_cols_ = list(dict.fromkeys(src[loads > 1e-4].tolist()))
        theta, alphas = _fit_ridge_svd_gcv(
            m_fit,
            y_centered,
            ridge_alpha=self.ridge_alpha,
            groups=groups,
        )
        self.theta_ = theta
        self.alphas_ = alphas

        # Fit regularized Mahalanobis OOD guard on training effective nuisance design
        m_eff_tr = m_orth if self.orthogonalize_bio else (m_tr - self.m_mean_[None, :])
        if m_eff_tr.shape[0] >= 10 and self.clip_quantiles is not None:
            lw_m = LedoitWolf(assume_centered=True, store_precision=False).fit(m_eff_tr)
            cov_m = np.asarray(lw_m.covariance_, dtype=np.float64) + 1e-4 * np.eye(
                self.n_nuisance_features_, dtype=np.float64
            )
            cov_m = 0.5 * (cov_m + cov_m.T)
            with blas_thread_limit(self.n_nuisance_features_):
                eigvals, eigvecs = linalg.eigh(cov_m)
            inv_eigs = 1.0 / np.maximum(eigvals, 1e-6)
            cov_m_inv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T
            d2_tr = np.einsum("ij,jk,ik->i", m_eff_tr, cov_m_inv, m_eff_tr)
            thresh = float(np.quantile(d2_tr, _OOD_QUANTILE))
            self.ood_cov_inv_ = np.asarray(cov_m_inv, dtype=np.float64)
            self.ood_d2_thresh_ = max(thresh, float(self.n_nuisance_features_), 1.0)
        else:
            self.ood_cov_inv_ = None
            self.ood_d2_thresh_ = None

        self.is_fitted_ = True
        return self

    def predict_effect(
        self,
        nuis_data: pd.DataFrame | np.ndarray | None,
        c_arr: np.ndarray | None,
        n_rows: int,
        n_features: int,
    ) -> np.ndarray:
        """Predict nuisance shift to subtract at `transform()` (and re-add at `inverse_transform()`)."""
        if not self.is_fitted_:
            raise RuntimeError("ContinuousNuisanceModel must be fitted before predict_effect().")
        if self.n_nuisance_features_ == 0 or self.theta_ is None or self.encoder_ is None:
            return np.zeros((n_rows, n_features), dtype=np.float64)
        if n_rows == 0:
            return np.empty((0, n_features), dtype=np.float64)

        nuis_clipped = self._apply_clip(nuis_data)
        m_arr = self.encoder_.transform(nuis_clipped)
        if m_arr is None or m_arr.shape[1] == 0:
            return np.zeros((n_rows, n_features), dtype=np.float64)

        if self.orthogonalize_bio:
            assert self.w_orth_ is not None
            m_eff = _apply_orthogonal_projection(m_arr, c_arr, self.w_orth_)
        else:
            assert self.m_mean_ is not None
            m_eff = m_arr - self.m_mean_[None, :]

        # Smoothly damp multivariate OOD nuisance vectors (exact 1.0 in-distribution; analytically invertible)
        if self.ood_cov_inv_ is not None and self.ood_d2_thresh_ is not None:
            d2 = np.einsum("ij,jk,ik->i", m_eff, self.ood_cov_inv_, m_eff)
            ood_w = np.minimum(1.0, np.sqrt(self.ood_d2_thresh_ / np.maximum(d2, _EPS)))
            m_eff = m_eff * ood_w[:, None]

        return np.asarray(m_eff @ self.theta_, dtype=np.float64)

    def to_state(self, prefix: str = "nuis_") -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted nuisance model into JSON metadata + float64 NumPy arrays."""
        if not self.is_fitted_ or self.encoder_ is None:
            raise RuntimeError("ContinuousNuisanceModel must be fitted before to_state().")
        enc_meta, enc_arrays = self.encoder_.to_state()
        arrays: dict[str, np.ndarray] = {f"{prefix}{k}": v for k, v in enc_arrays.items()}
        if self.w_orth_ is not None:
            arrays[f"{prefix}w_orth"] = self.w_orth_
        if self.m_mean_ is not None:
            arrays[f"{prefix}m_mean"] = self.m_mean_
        if self.theta_ is not None:
            arrays[f"{prefix}theta"] = self.theta_
        if self.alphas_ is not None:
            arrays[f"{prefix}alphas"] = self.alphas_
        if self.clip_lo_ is not None and self.clip_hi_ is not None:
            arrays[f"{prefix}clip_lo"] = self.clip_lo_
            arrays[f"{prefix}clip_hi"] = self.clip_hi_
        if self.ood_cov_inv_ is not None:
            arrays[f"{prefix}ood_cov_inv"] = self.ood_cov_inv_
        meta: dict[str, Any] = {
            "nuisance_cols": self.nuisance_cols,
            "nuisance_spline_cols": self.nuisance_spline_cols,
            "n_knots": self.n_knots,
            "ridge_alpha": self.ridge_alpha,
            "orthogonalize_bio": self.orthogonalize_bio,
            "clip_quantiles": list(self.clip_quantiles) if self.clip_quantiles is not None else None,
            "clip_cols": list(self.clip_cols_),
            "ood_d2_thresh": float(self.ood_d2_thresh_) if self.ood_d2_thresh_ is not None else None,
            "n_nuisance_features": self.n_nuisance_features_,
            "encoder": enc_meta,
            "prefix": prefix,
        }
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> ContinuousNuisanceModel:
        """Reconstruct a fitted `ContinuousNuisanceModel` from serialized metadata and arrays."""
        prefix = str(meta.get("prefix", "nuis_"))
        raw_alpha = meta["ridge_alpha"]
        alpha_val: NuisanceAlphaMode = "gcv" if raw_alpha == "gcv" else float(raw_alpha)
        raw_clip = meta.get("clip_quantiles")
        clip_q = (float(raw_clip[0]), float(raw_clip[1])) if raw_clip is not None else None
        model = cls(
            nuisance_cols=meta["nuisance_cols"],
            nuisance_spline_cols=meta["nuisance_spline_cols"],
            n_knots=int(meta["n_knots"]),
            ridge_alpha=alpha_val,
            orthogonalize_bio=bool(meta["orthogonalize_bio"]),
            clip_quantiles=clip_q,
        )
        enc_arrays = {
            k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)
        }
        model.encoder_ = CovariateDesignEncoder.from_state(meta["encoder"], enc_arrays)
        model.clip_cols_ = [str(c) for c in meta.get("clip_cols", [])]
        if f"{prefix}clip_lo" in arrays and f"{prefix}clip_hi" in arrays:
            model.clip_lo_ = np.asarray(arrays[f"{prefix}clip_lo"], dtype=np.float64)
            model.clip_hi_ = np.asarray(arrays[f"{prefix}clip_hi"], dtype=np.float64)
        model.n_nuisance_features_ = int(meta["n_nuisance_features"])
        if f"{prefix}w_orth" in arrays:
            model.w_orth_ = np.asarray(arrays[f"{prefix}w_orth"], dtype=np.float64)
        if f"{prefix}m_mean" in arrays:
            model.m_mean_ = np.asarray(arrays[f"{prefix}m_mean"], dtype=np.float64)
        if f"{prefix}theta" in arrays:
            model.theta_ = np.asarray(arrays[f"{prefix}theta"], dtype=np.float64)
        if f"{prefix}alphas" in arrays:
            model.alphas_ = np.asarray(arrays[f"{prefix}alphas"], dtype=np.float64)
        if f"{prefix}ood_cov_inv" in arrays and meta.get("ood_d2_thresh") is not None:
            model.ood_cov_inv_ = np.asarray(arrays[f"{prefix}ood_cov_inv"], dtype=np.float64)
            model.ood_d2_thresh_ = float(meta["ood_d2_thresh"])
        model.is_fitted_ = True
        return model
