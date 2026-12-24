"""Longitudinal linear mixed-effects residualization (`ridge_blup` and exact Profile `reml`) with optional random slopes.

Implements `LongitudinalLMEEffects`, a pure-NumPy/SciPy block-diagonal Woodbury mixed-effects
solver supporting both random intercepts `(1 | subject)` and correlated random intercepts +
random slopes `(1 + time | subject)` with zero dense `N × N_subj` matrix allocation. The effect of
a subject that was not in training is predicted from that subject's own rows and the frozen fit.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from toho.transport import blas_thread_limit

LMESolverMode = Literal["ridge_blup", "reml"]
_EPS = 1e-8
_RECOVERY_TOL = 1e-12  # relative error of a recovered subject effect
_RECOVERY_STALL_TOL = 1e-9  # accepted when rounding stops further progress
_RECOVERY_MAX_ITER = 200
_RECOVERY_MAX_HALVINGS = 30
_RECOVERY_KINK_STEP = 1e-2


@dataclass(frozen=True)
class SubjectRows:
    """Rows of subjects without a stored effect, grouped by subject."""

    rows: np.ndarray  # row numbers in the call
    codes: np.ndarray  # subject number of each of these rows
    n_subjects: int
    basis: np.ndarray  # (n, q): ones, and the standardized slope variable if q = 2
    informative: np.ndarray  # False for a row that is not used to predict the effect


@dataclass(frozen=True)
class RowJacobian:
    """Derivative of a row-wise map: `diag(left[r]) @ matrices[index[r]] @ diag(right[r])`."""

    left: np.ndarray
    matrices: Sequence[np.ndarray]
    index: np.ndarray
    right: np.ndarray

    def of_rows(self, rows: np.ndarray) -> np.ndarray:
        """Return the derivatives of `rows` with shape `(len(rows), n_features, n_features)`."""
        mats = np.stack([self.matrices[i] for i in self.index[rows]], axis=0)
        return np.asarray(self.left[rows][:, :, None] * mats * self.right[rows][:, None, :])


def _inv_2x2_and_logdet(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact inverse and log-determinant for a stack of `(M, 2, 2)` SPD matrices."""
    h00 = h[:, 0, 0]
    h01 = h[:, 0, 1]
    h11 = h[:, 1, 1]
    det = np.maximum(h00 * h11 - h01 * h01, 1e-18)
    inv_det = 1.0 / det
    inv = np.empty_like(h)
    inv[:, 0, 0] = h11 * inv_det
    inv[:, 0, 1] = -h01 * inv_det
    inv[:, 1, 0] = -h01 * inv_det
    inv[:, 1, 1] = h00 * inv_det
    return (inv, np.log(det))


def _woodbury_sufficient_stats(
    a_blk: np.ndarray,
    b_blk: np.ndarray,
    c_vec: np.ndarray,
    l_mat: np.ndarray,
    ftf: np.ndarray,
    fty_j: np.ndarray,
    yty_j: float,
    reg_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray, np.ndarray]:
    """Evaluate exact block-diagonal Woodbury GLS terms for random-effects factor `L` (`q × q`).

    Returns `(theta_f, b_hat, logdet_v, logdet_ftvf, rss, ftvf_reg, w_blk)`.
    """
    q = l_mat.shape[0]
    if q == 1:
        tau2 = float(l_mat[0, 0] ** 2)
        h_val = 1.0 + tau2 * a_blk[:, 0, 0]  # (M,)
        logdet_v = float(np.sum(np.log(np.maximum(h_val, 1e-18))))
        w_scalar = tau2 / h_val  # (M,)
        # b_blk: (M, 1, p_f), c_vec: (M, 1)
        b_2d = b_blk[:, 0, :]  # (M, p_f)
        c_1d = c_vec[:, 0]  # (M,)
        wb = b_2d * w_scalar[:, None]
        ftvf = ftf - b_2d.T @ wb
        ftvy = fty_j - b_2d.T @ (w_scalar * c_1d)
        ytvy = yty_j - float(np.dot(c_1d, w_scalar * c_1d))
        w_blk = w_scalar[:, None, None]
    else:
        # H_i = I_2 + L^T A_i L  -> shape (M, 2, 2)
        lt = l_mat.T
        h_blk = np.einsum("ab,mbc,cd->mad", lt, a_blk, l_mat)
        h_blk[:, 0, 0] += 1.0
        h_blk[:, 1, 1] += 1.0
        h_inv, logdet_h = _inv_2x2_and_logdet(h_blk)
        logdet_v = float(np.sum(logdet_h))
        # W_i = L H_i^{-1} L^T  -> shape (M, 2, 2)
        w_blk = np.einsum("ab,mbc,dc->mad", l_mat, h_inv, l_mat)
        # B_i^T W_i B_i summed over i -> (p_f, p_f)
        wb = np.einsum("mab,mbp->map", w_blk, b_blk)  # (M, 2, p_f)
        ftvf = ftf - np.einsum("map,maq->pq", b_blk, wb)
        wc = np.einsum("mab,mb->ma", w_blk, c_vec)  # (M, 2)
        ftvy = fty_j - np.einsum("map,ma->p", b_blk, wc)
        ytvy = yty_j - float(np.sum(c_vec * wc))

    ftvf_reg = ftvf + np.diag(reg_f)
    ftvf_reg = 0.5 * (ftvf_reg + ftvf_reg.T)
    sign, logdet_ftvf = np.linalg.slogdet(ftvf_reg)
    if sign <= 0.0:
        ftvf_reg = ftvf_reg + 1e-6 * np.eye(ftvf_reg.shape[0], dtype=np.float64)
        _, logdet_ftvf = np.linalg.slogdet(ftvf_reg)
    theta_f = np.linalg.solve(ftvf_reg, ftvy)

    # Exact GLS residual quadratic form r^T V^{-1} r = y^T V^{-1} y - 2 theta^T F^T V^{-1} y + theta^T F^T V^{-1} F theta
    rss = float(ytvy - 2.0 * np.dot(theta_f, ftvy) + np.dot(theta_f, ftvf @ theta_f))
    rss = max(rss, 1e-12)

    # Exact BLUPs: b_i = W_i (c_i - B_i theta_f)
    resid_c = c_vec - np.einsum("mqp,p->mq", b_blk, theta_f)
    b_hat = np.einsum("mab,mb->ma", w_blk, resid_c)
    return (theta_f, b_hat, logdet_v, float(logdet_ftvf), rss, ftvf_reg, w_blk)


def _fixed_effect_part(
    w_blk: np.ndarray, b_blk: np.ndarray, theta_f: np.ndarray, first: int
) -> np.ndarray:
    """Return `W_i B_i theta_f` for the fixed effects from index `first` on, with shape `(M, q)`."""
    part = np.einsum("mqp,p->mq", b_blk[:, :, first:], theta_f[first:])
    return np.asarray(np.einsum("mab,mb->ma", w_blk, part), dtype=np.float64)


def _subject_gain(a_blk: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Return `(A_i + psi_j^-1)^-1` for each subject and feature, with shape `(M, n_features, q, q)`.

    `psi (I + A psi)^-1` does not need the inverse of `psi`, which can be close to singular.
    """
    lhs = np.eye(psi.shape[1]) + np.einsum("mab,jbc->mjac", a_blk, psi)
    return np.asarray(np.einsum("jab,mjbc->mjac", psi, np.linalg.inv(lhs)), dtype=np.float64)


class LongitudinalLMEEffects:
    """Longitudinal linear mixed-effects solver (`ridge_blup` or exact Profile `reml`) for `toho`.

    Supports both random intercepts `(1 | subject)` and correlated random intercepts + random
    slopes `(1 + time | subject)` using exact block-diagonal Woodbury elimination (zero dense
    `N × N_subj` matrix allocation). At transform time, a training subject gets its stored effect. The
    effect of another subject is predicted from the rows of that subject in the call, with the frozen
    variance components, slopes and site effects. The rule is the one that gave the training effects,
    so the same rows give the same effect. An effect of zero would leave the variance between subjects
    in the residuals, and the maps are estimated on residuals without it.

    Parameters
    ----------
    n_passes : int, default=2
        Number of Empirical-Bayes variance-component update passes when `solver="ridge_blup"`.
    ridge_alpha : float, default=1e-2
        Ridge regularization penalty applied to fixed biological covariate slopes `beta`.
    solver : {"ridge_blup", "reml"}, default="ridge_blup"
        - `"ridge_blup"`: Fast adaptive 2-pass Empirical-Bayes ridge-BLUP solver.
        - `"reml"`: Exact block-diagonal Profile REML per feature (`minimize_scalar` for random
          intercepts, `L-BFGS-B` over lower-triangular Cholesky `L` for random slopes).
    """

    # Class-level defaults, for a model that an earlier version pickled without them
    psi_: np.ndarray | None = None
    intercept_: np.ndarray | None = None
    residual_share_: np.ndarray | None = None
    parent_effects_: Sequence[Mapping[str, np.ndarray]] = ()
    nuisance_removed_: bool = False
    subject_sites_: Mapping[str, Sequence[str]] | None = None
    subjects_removed_: bool = False

    def __init__(
        self,
        n_passes: int = 2,
        ridge_alpha: float = 1e-2,
        solver: LMESolverMode = "ridge_blup",
    ) -> None:
        if solver not in ("ridge_blup", "reml"):
            raise ValueError(f"solver must be 'ridge_blup' or 'reml'; got {solver!r}.")
        self.n_passes = max(1, int(n_passes))
        self.ridge_alpha = float(ridge_alpha)
        self.solver: LMESolverMode = solver

        self.beta_: np.ndarray | None = None
        self.site_effects_: dict[str, np.ndarray] = {}
        self.subject_to_idx_: dict[str, int] = {}
        self.subject_intercepts_: np.ndarray | None = None
        self.subject_slopes_: np.ndarray | None = None
        self.has_random_slope_: bool = False
        self.slope_mean_: float = 0.0
        self.slope_scale_: float = 1.0
        self.lambda_u_: np.ndarray | None = None
        self.var_e_: np.ndarray | None = None
        self.var_u_: np.ndarray | None = None
        self.var_slope_: np.ndarray | None = None
        self.cov_u_slope_: np.ndarray | None = None
        # (n_features, q, q): covariance of the random effects, relative to the residual variance
        self.psi_ = None
        # Overall mean, which `site_effects_` does not contain
        self.intercept_ = None
        # Expected variance of a training residual, relative to the residual variance of the model
        self.residual_share_ = None
        self.parent_effects_ = ()
        # True if the caller removed a nuisance effect from the rows before fit()
        self.nuisance_removed_ = False
        # Training sites of each subject; None for a model from an earlier version
        self.subject_sites_ = None
        # True if `without_subjects()` removed the stored effects
        self.subjects_removed_ = False
        self._fit_only_part: np.ndarray | None = None
        self._n_fit_only: int = 0
        self.is_fitted_: bool = False

    def fit(
        self,
        z_tr: np.ndarray,
        sites_tr: np.ndarray,
        subjects_tr: np.ndarray,
        c_tr: np.ndarray | None,
        slope_tr: np.ndarray | None = None,
        n_fit_only: int = 0,
    ) -> LongitudinalLMEEffects:
        """Fit longitudinal fixed effects and subject random effects strictly on training data.

        Parameters
        ----------
        z_tr : ndarray of shape (n_samples, n_features)
            Standardized training feature matrix.
        sites_tr : ndarray of shape (n_samples,)
            Training site identifiers.
        subjects_tr : ndarray of shape (n_samples,)
            Training subject identifiers.
        c_tr : ndarray of shape (n_samples, n_covars) or None
            Standardized biological covariate matrix.
        slope_tr : ndarray of shape (n_samples,), optional
            Optional numeric time/visit variable enabling `(1 + time | subject)` random slopes.
        n_fit_only : int, default=0
            Number of last columns of `c_tr` that `release_fit_only_effects()` later removes.

        Returns
        -------
        LongitudinalLMEEffects
            Fitted longitudinal effects model (`self`).
        """
        uniq_sites = sorted(np.unique(sites_tr).tolist())
        site_to_idx = {s: i for i, s in enumerate(uniq_sites)}
        uniq_subjs = sorted(np.unique(subjects_tr).tolist())
        subj_to_idx = {u: i for i, u in enumerate(uniq_subjs)}

        n_tr, n_p = z_tr.shape
        n_s = len(uniq_sites)
        n_c = c_tr.shape[1] if c_tr is not None else 0
        n_u = len(uniq_subjs)
        p_f = n_s + n_c

        site_idx = np.fromiter((site_to_idx[s] for s in sites_tr), dtype=np.intp, count=n_tr)
        subj_idx = np.fromiter((subj_to_idx[u] for u in subjects_tr), dtype=np.intp, count=n_tr)

        s_mat = np.zeros((n_tr, n_s), dtype=np.float64)
        s_mat[np.arange(n_tr), site_idx] = 1.0
        f_mat = np.hstack([s_mat, c_tr]) if (c_tr is not None and n_c > 0) else s_mat

        ftf = f_mat.T @ f_mat
        fty = f_mat.T @ z_tr
        yty = np.sum(z_tr**2, axis=0)
        counts_s = np.bincount(site_idx, minlength=n_s).astype(np.float64)[:, None]

        has_slope = slope_tr is not None
        if has_slope:
            assert slope_tr is not None
            t_raw = np.asarray(slope_tr, dtype=np.float64).ravel()
            if len(t_raw) != n_tr:
                raise ValueError(f"slope_tr length ({len(t_raw)}) does not match rows ({n_tr}).")
            t_mu = float(np.mean(t_raw))
            t_sd = float(np.std(t_raw))
            t_sd = t_sd if t_sd > _EPS else 1.0
            t_std = (t_raw - t_mu) / t_sd
            z_subj = np.column_stack([np.ones(n_tr, dtype=np.float64), t_std])
            q = 2
        else:
            t_mu = 0.0
            t_sd = 1.0
            t_std = np.zeros(n_tr, dtype=np.float64)
            z_subj = np.ones((n_tr, 1), dtype=np.float64)
            q = 1

        # Precompute subject-level block sufficient statistics:
        # A_i = Z_i^T Z_i (M, q, q), B_i = Z_i^T F_i (M, q, p_f), C_i = Z_i^T Y_i (M, q, P)
        a_blk = np.zeros((n_u, q, q), dtype=np.float64)
        b_blk = np.zeros((n_u, q, p_f), dtype=np.float64)
        c_blk = np.zeros((n_u, q, n_p), dtype=np.float64)
        np.add.at(a_blk, subj_idx, z_subj[:, :, None] * z_subj[:, None, :])
        np.add.at(b_blk, subj_idx, z_subj[:, :, None] * f_mat[:, None, :])
        np.add.at(c_blk, subj_idx, z_subj[:, :, None] * z_tr[:, None, :])

        reg_f = np.zeros(p_f, dtype=np.float64)
        reg_f[:n_s] = 1e-4 if self.solver == "ridge_blup" else 1e-8
        if n_c > 0:
            reg_f[n_s:] = self.ridge_alpha

        gamma_hat = np.zeros((n_s, n_p), dtype=np.float64)
        beta_hat = np.zeros((n_c, n_p), dtype=np.float64)
        u_int_hat = np.zeros((n_u, n_p), dtype=np.float64)
        u_slp_hat: np.ndarray | None = np.zeros((n_u, n_p), dtype=np.float64) if has_slope else None
        # Part of each BLUP that comes from subtracting the last `n_fit_only` fixed effects
        first_fit_only = p_f - n_fit_only
        fit_only_part = np.zeros((n_u, q, n_p), dtype=np.float64) if n_fit_only > 0 else None
        lambda_u = np.ones(n_p, dtype=np.float64)
        var_e = np.ones(n_p, dtype=np.float64)
        var_u = np.ones(n_p, dtype=np.float64)
        var_slope: np.ndarray | None = np.ones(n_p, dtype=np.float64) if has_slope else None
        cov_u_slope: np.ndarray | None = np.zeros(n_p, dtype=np.float64) if has_slope else None
        psi = np.zeros((n_p, q, q), dtype=np.float64)
        g_mean = np.zeros((1, n_p), dtype=np.float64)

        if self.solver == "ridge_blup":
            lam_slp = np.ones(n_p, dtype=np.float64)
            for _ in range(self.n_passes):
                lam_int_c = np.clip(lambda_u, 0.1, 50.0)
                lam_slp_c = np.clip(lam_slp, 0.1, 50.0)
                psi[:, 0, 0] = 1.0 / lam_int_c
                if has_slope:
                    psi[:, 1, 1] = 1.0 / lam_slp_c
                if not has_slope and n_p > 0 and bool(np.all(lam_int_c == lam_int_c[0])):
                    # Fast batched pass-0 solve across all P features simultaneously
                    m_u = a_blk[:, 0, 0]
                    d_inv = 1.0 / (m_u + float(lam_int_c[0]))
                    utf = b_blk[:, 0, :]
                    ftu_d = utf.T * d_inv[None, :]
                    schur = ftf + np.diag(reg_f) - ftu_d @ utf
                    rhs = fty - ftu_d @ c_blk[:, 0, :]
                    theta_all = np.linalg.solve(schur, rhs)
                    gamma_hat = theta_all[:n_s, :].copy()
                    if n_c > 0:
                        beta_hat = theta_all[n_s:, :].copy()
                    u_int_hat = d_inv[:, None] * (c_blk[:, 0, :] - utf @ theta_all)
                    if fit_only_part is not None:
                        fit_only_part[:, 0, :] = d_inv[:, None] * (
                            utf[:, first_fit_only:] @ theta_all[first_fit_only:]
                        )
                else:
                    for j in range(n_p):
                        if q == 1:
                            l_mat = np.array([[1.0 / np.sqrt(float(lam_int_c[j]))]], dtype=np.float64)
                        else:
                            l_mat = np.array(
                                [
                                    [1.0 / np.sqrt(float(lam_int_c[j])), 0.0],
                                    [0.0, 1.0 / np.sqrt(float(lam_slp_c[j]))],
                                ],
                                dtype=np.float64,
                            )
                        theta_j, b_j, _, _, _, _, w_j = _woodbury_sufficient_stats(
                            a_blk, b_blk, c_blk[:, :, j], l_mat, ftf, fty[:, j], float(yty[j]), reg_f
                        )
                        gamma_hat[:, j] = theta_j[:n_s]
                        if n_c > 0:
                            beta_hat[:, j] = theta_j[n_s:]
                        u_int_hat[:, j] = b_j[:, 0]
                        if has_slope and u_slp_hat is not None:
                            u_slp_hat[:, j] = b_j[:, 1]
                        if fit_only_part is not None:
                            fit_only_part[:, :, j] = _fixed_effect_part(w_j, b_blk, theta_j, first_fit_only)

                g_mean = np.sum(gamma_hat * counts_s, axis=0, keepdims=True) / max(float(n_tr), 1.0)
                gamma_hat = gamma_hat - g_mean
                cov_part = c_tr @ beta_hat if (c_tr is not None and n_c > 0) else 0.0
                u_eff = u_int_hat[subj_idx]
                if has_slope and u_slp_hat is not None:
                    u_eff = u_eff + u_slp_hat[subj_idx] * t_std[:, None]
                resid_tr = z_tr - gamma_hat[site_idx] - u_eff - cov_part
                var_e = np.var(resid_tr, axis=0) + 1e-4
                var_u = np.var(u_int_hat, axis=0) + 1e-4
                lambda_u = var_e / var_u
                if has_slope and u_slp_hat is not None and var_slope is not None:
                    var_slope = np.var(u_slp_hat, axis=0) + 1e-4
                    lam_slp = var_e / var_slope
        else:
            # Exact Profile REML per feature using block-diagonal Woodbury log-likelihood
            dof = float(max(n_tr - p_f, 1))
            for j in range(n_p):
                c_j = c_blk[:, :, j]
                fty_j = fty[:, j]
                yty_j = float(yty[j])

                if q == 1:
                    def _neg_reml_1d(
                        log_tau: float,
                        _c_j: np.ndarray = c_j,
                        _fty_j: np.ndarray = fty_j,
                        _yty_j: float = yty_j,
                    ) -> float:
                        tau = float(np.exp(log_tau))
                        l_m = np.array([[tau]], dtype=np.float64)
                        _, _, ldv, ldf, rss, _, _ = _woodbury_sufficient_stats(
                            a_blk, b_blk, _c_j, l_m, ftf, _fty_j, _yty_j, reg_f
                        )
                        return ldv + ldf + dof * float(np.log(rss / dof))

                    res_1d = minimize_scalar(_neg_reml_1d, bounds=(-7.0, 4.5), method="bounded")
                    tau_opt = float(np.exp(float(res_1d.x)))
                    l_opt = np.array([[tau_opt]], dtype=np.float64)
                    theta_j, b_j, _, _, rss_opt, _, w_j = _woodbury_sufficient_stats(
                        a_blk, b_blk, c_j, l_opt, ftf, fty_j, yty_j, reg_f
                    )
                    sig_e2 = max(rss_opt / dof, 1e-8)
                    sig_u2 = sig_e2 * (tau_opt**2)
                    var_e[j] = sig_e2
                    var_u[j] = sig_u2
                    lambda_u[j] = sig_e2 / max(sig_u2, 1e-8)
                else:
                    def _neg_reml_2d(
                        params: np.ndarray,
                        _c_j: np.ndarray = c_j,
                        _fty_j: np.ndarray = fty_j,
                        _yty_j: float = yty_j,
                    ) -> float:
                        l00 = float(np.exp(np.clip(params[0], -7.0, 4.5)))
                        l11 = float(np.exp(np.clip(params[1], -7.0, 4.5)))
                        l10 = float(np.clip(params[2], -4.0, 4.0))
                        l_m = np.array([[l00, 0.0], [l10, l11]], dtype=np.float64)
                        _, _, ldv, ldf, rss, _, _ = _woodbury_sufficient_stats(
                            a_blk, b_blk, _c_j, l_m, ftf, _fty_j, _yty_j, reg_f
                        )
                        return ldv + ldf + dof * float(np.log(rss / dof))

                    res_2d = minimize(
                        _neg_reml_2d,
                        x0=np.array([0.0, -1.0, 0.0], dtype=np.float64),
                        method="L-BFGS-B",
                        bounds=[(-7.0, 4.5), (-7.0, 4.5), (-4.0, 4.0)],
                    )
                    p_opt = res_2d.x
                    l_opt = np.array(
                        [
                            [float(np.exp(p_opt[0])), 0.0],
                            [float(p_opt[2]), float(np.exp(p_opt[1]))],
                        ],
                        dtype=np.float64,
                    )
                    theta_j, b_j, _, _, rss_opt, _, w_j = _woodbury_sufficient_stats(
                        a_blk, b_blk, c_j, l_opt, ftf, fty_j, yty_j, reg_f
                    )
                    sig_e2 = max(rss_opt / dof, 1e-8)
                    cov_re = sig_e2 * (l_opt @ l_opt.T)
                    var_e[j] = sig_e2
                    var_u[j] = float(cov_re[0, 0])
                    lambda_u[j] = sig_e2 / max(float(cov_re[0, 0]), 1e-8)
                    if var_slope is not None and cov_u_slope is not None:
                        var_slope[j] = float(cov_re[1, 1])
                        cov_u_slope[j] = float(cov_re[1, 0])

                psi[j] = l_opt @ l_opt.T
                gamma_hat[:, j] = theta_j[:n_s]
                if n_c > 0:
                    beta_hat[:, j] = theta_j[n_s:]
                u_int_hat[:, j] = b_j[:, 0]
                if has_slope and u_slp_hat is not None:
                    u_slp_hat[:, j] = b_j[:, 1]
                if fit_only_part is not None:
                    fit_only_part[:, :, j] = _fixed_effect_part(w_j, b_blk, theta_j, first_fit_only)

            g_mean = np.sum(gamma_hat * counts_s, axis=0, keepdims=True) / max(float(n_tr), 1.0)
            gamma_hat = gamma_hat - g_mean

        self.beta_ = beta_hat
        self.site_effects_ = {s: gamma_hat[i].copy() for i, s in enumerate(uniq_sites)}
        self.subject_to_idx_ = subj_to_idx
        pairs = np.unique(np.column_stack([subj_idx, site_idx]), axis=0)
        sites_of: dict[str, list[str]] = {u: [] for u in uniq_subjs}
        for i_subj, i_site in pairs.tolist():
            sites_of[uniq_subjs[i_subj]].append(uniq_sites[i_site])
        self.subject_sites_ = sites_of
        self.subjects_removed_ = False
        self.subject_intercepts_ = u_int_hat
        self.subject_slopes_ = u_slp_hat
        self.has_random_slope_ = has_slope
        self.slope_mean_ = t_mu
        self.slope_scale_ = t_sd
        self.lambda_u_ = lambda_u
        self.var_e_ = var_e
        self.var_u_ = var_u
        self.var_slope_ = var_slope
        self.cov_u_slope_ = cov_u_slope
        self.psi_ = psi
        self.intercept_ = g_mean[0].copy()
        self.residual_share_ = np.mean(self._residual_shares(z_subj, subj_idx, _subject_gain(a_blk, psi)), axis=0)
        self.parent_effects_ = ()
        self._fit_only_part = fit_only_part
        self._n_fit_only = n_fit_only
        self.is_fitted_ = True
        return self

    def release_fit_only_effects(self) -> None:
        """Make the stored effects independent of the last `n_fit_only` covariates of each subject.

        The BLUP of a subject is `W_i Z_i^T (z - F theta)`. This leaves the fit-only columns out of
        `F theta` and keeps `W_i`, the variance components and the other fixed effects. The stored
        effect then does not contain the subject's own fit-only values. `beta_` loses these columns.
        """
        if self._fit_only_part is None:
            return
        assert self.subject_intercepts_ is not None and self.beta_ is not None
        self.subject_intercepts_ = self.subject_intercepts_ + self._fit_only_part[:, 0, :]
        if self.subject_slopes_ is not None:
            self.subject_slopes_ = self.subject_slopes_ + self._fit_only_part[:, 1, :]
        self.beta_ = self.beta_[: self.beta_.shape[0] - self._n_fit_only]
        self._fit_only_part = None

    def _with_subjects(self, names: Sequence[str]) -> LongitudinalLMEEffects:
        """Return a copy that holds the stored effects of only these subjects."""
        assert self.subject_intercepts_ is not None
        out = copy.copy(self)
        index = np.array([self.subject_to_idx_[u] for u in names], dtype=np.intp)
        out.subject_to_idx_ = {u: i for i, u in enumerate(names)}
        out.subject_intercepts_ = self.subject_intercepts_[index]
        if self.subject_slopes_ is not None:
            out.subject_slopes_ = self.subject_slopes_[index]
        if self.subject_sites_ is not None:
            out.subject_sites_ = {u: self.subject_sites_[u] for u in names}
        out._fit_only_part = None
        return out

    def without_subjects(self) -> LongitudinalLMEEffects:
        """Return a copy without subject IDs and effects.

        The effect of a training subject is then predicted from its rows, as for a new subject. This gives
        the stored effect if the rows are all training rows of the subject.
        """
        if not self.predicts_new_subjects:
            raise ValueError(
                "An earlier version of toho fitted this model, so it cannot predict subject effects that "
                "are not stored. Refit the model, or keep the subjects with save(include_subjects=True)."
            )
        out = self._with_subjects([])
        out.subjects_removed_ = True
        return out

    def add_subject_site(self, names: Sequence[str], site: str) -> None:
        """Record that these subjects have calibration rows at a new site. New subjects are ignored."""
        if self.subject_sites_ is not None:
            known = {str(u) for u in names} & self.subject_to_idx_.keys()
            self.subject_sites_ = {
                u: sorted({*sites, site}) if u in known else sites for u, sites in self.subject_sites_.items()
            }

    def for_site(self, site: str, parents: Sequence[str]) -> LongitudinalLMEEffects:
        """Return a copy with the effects of one site, of its parent batches and of its subjects.

        `parents` are ordered from the coarsest level to the finest one.
        """
        if self.subject_sites_ is None or not self.predicts_new_subjects:
            raise ValueError(
                "An earlier version of toho fitted this model, so it does not record the sites of each "
                "subject. Refit the model."
            )
        out = self._with_subjects([u for u in self.subject_to_idx_ if site in self.subject_sites_[u]])
        out.subject_sites_ = {u: [site] for u in out.subject_to_idx_}
        out.site_effects_ = {s: v for s, v in self.site_effects_.items() if s == site}
        out.parent_effects_ = tuple(
            {g: v for g, v in level.items() if g == parent}
            for level, parent in zip(self.parent_effects_, parents, strict=True)
        )
        return out

    def predict_subject_effects(
        self,
        subjects: np.ndarray,
        n_features: int,
        slope_vals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the stored effects of training subjects, and zeros for the rows of other subjects.

        `predict_new_subject_effects()` gives the effects of the other subjects.
        """
        if not self.is_fitted_ or self.subject_intercepts_ is None:
            raise RuntimeError("LongitudinalLMEEffects must be fitted first.")
        n_rows = len(subjects)
        out = np.zeros((n_rows, n_features), dtype=np.float64)
        if n_rows == 0:
            return out
        idx_arr = np.fromiter(
            (self.subject_to_idx_.get(str(u), -1) for u in subjects),
            dtype=np.intp,
            count=n_rows,
        )
        valid = idx_arr >= 0
        if np.any(valid):
            out[valid] = self.subject_intercepts_[idx_arr[valid]]
            if self.has_random_slope_:
                if slope_vals is None:
                    raise ValueError(
                        "Random slopes were fitted (random_slope_col is set), so slope values "
                        "must be provided at transform() / inverse_transform() time."
                    )
                assert self.subject_slopes_ is not None
                t_arr = np.asarray(slope_vals, dtype=np.float64).ravel()
                t_std = (t_arr[valid] - self.slope_mean_) / self.slope_scale_
                out[valid] = out[valid] + self.subject_slopes_[idx_arr[valid]] * t_std[:, None]
        return out

    @property
    def predicts_new_subjects(self) -> bool:
        """False for a model from an earlier version, which does not hold the necessary terms."""
        return self.psi_ is not None

    def set_parent_effects(
        self, sites_tr: np.ndarray, parent_levels: Sequence[np.ndarray]
    ) -> None:
        """Store the effect of each parent batch: the mean site effect over its training rows."""
        rows = np.stack([self.site_effects_[str(s)] for s in sites_tr], axis=0)
        self.parent_effects_ = tuple(
            {str(g): np.mean(rows[level == g], axis=0) for g in np.unique(level)}
            for level in parent_levels
        )

    def lookup_site_effects(
        self,
        sites: np.ndarray | None,
        n_rows: int,
        parent_levels: Sequence[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the site effect of each row, with the overall mean, and whether it is known.

        A new site gets the effect of its finest known parent. `sites=None` is for a model without sites.
        """
        assert self.intercept_ is not None
        effect = np.tile(self.intercept_, (n_rows, 1))
        if sites is None:
            return (effect, np.ones(n_rows, dtype=bool))
        known = np.zeros(n_rows, dtype=bool)
        lookups: list[tuple[np.ndarray, Mapping[str, np.ndarray]]] = [(sites, self.site_effects_)]
        lookups += reversed(list(zip(parent_levels or (), self.parent_effects_, strict=False)))
        for labels, effects in lookups:
            for name in np.unique(labels[~known]).tolist():
                if str(name) in effects:
                    mask = ~known & (labels == name)
                    effect[mask] += effects[str(name)]
                    known |= mask
        return (effect, known)

    def new_subject_rows(
        self,
        subjects: np.ndarray | None,
        n_rows: int,
        slope_vals: np.ndarray | None,
        known: np.ndarray,
        usable: np.ndarray | None = None,
    ) -> SubjectRows:
        """Group the rows of subjects without a stored effect.

        `known` is False for a row whose site effect is unknown. `usable` is False for a row that keeps
        an unknown effect of another batch column. Such a row is used only if the subject has no other
        rows. Without subject IDs, each row is a subject with one visit.
        """
        if subjects is None:
            rows = np.arange(n_rows)
            codes = rows
        else:
            names = np.asarray(subjects).astype(str)
            rows = np.flatnonzero([u not in self.subject_to_idx_ for u in names])
            codes = np.unique(names[rows], return_inverse=True)[1].reshape(-1)
        basis = np.ones((len(rows), 1), dtype=np.float64)
        if self.has_random_slope_ and len(rows) > 0:
            if slope_vals is None:
                raise ValueError(
                    "Random slopes were fitted (random_slope_col is set), so slope values "
                    "must be provided at transform() / inverse_transform() time."
                )
            t_arr = np.asarray(slope_vals, dtype=np.float64).ravel()[rows]
            basis = np.column_stack([basis[:, 0], (t_arr - self.slope_mean_) / self.slope_scale_])
        n_subjects = int(np.max(codes)) + 1 if len(rows) > 0 else 0
        informative = known[rows]
        if usable is not None:
            preferred = informative & usable[rows]
            has_preferred = np.bincount(codes[preferred], minlength=n_subjects) > 0
            informative = np.where(has_preferred[codes], preferred, informative)
        return SubjectRows(rows, codes, n_subjects, basis, informative)

    def _group_gain(self, group: SubjectRows) -> np.ndarray:
        """Return `(Z^T Z + psi^-1)^-1` of each subject in `group`, from its informative rows."""
        assert self.psi_ is not None
        q = group.basis.shape[1]
        z = group.basis * group.informative[:, None]
        a_blk = np.zeros((group.n_subjects, q, q), dtype=np.float64)
        np.add.at(a_blk, group.codes, z[:, :, None] * z[:, None, :])
        return _subject_gain(a_blk, self.psi_)

    @staticmethod
    def _blup(deviations: np.ndarray, group: SubjectRows, gain: np.ndarray) -> np.ndarray:
        """Return `gain Z^T deviations` of each subject, with shape `(M, q, n_features)`.

        `deviations` are the rows of `group` minus all fixed effects.
        """
        z = group.basis * group.informative[:, None]
        c_blk = np.zeros((group.n_subjects, z.shape[1], deviations.shape[1]), dtype=np.float64)
        np.add.at(c_blk, group.codes, z[:, :, None] * deviations[:, None, :])
        return np.asarray(np.einsum("mjab,mbj->maj", gain, c_blk), dtype=np.float64)

    @staticmethod
    def _residual_shares(basis: np.ndarray, codes: np.ndarray, gain: np.ndarray) -> np.ndarray:
        """Return the expected variance of each residual, relative to the residual variance of the model.

        The prediction of a subject effect takes up part of the noise. The part is larger when the
        subject has fewer visits.
        """
        return np.asarray(1.0 - np.einsum("ra,rjab,rb->rj", basis, gain[codes], basis), dtype=np.float64)

    def calibration_scale(self, group: SubjectRows) -> np.ndarray:
        """Return the factor that gives the residuals of `group` the variance of training residuals.

        Calibration subjects can have fewer visits than training subjects. Their residuals are then
        too small, and the map of the new site would enlarge the noise.
        """
        assert self.residual_share_ is not None
        shares = self._residual_shares(group.basis, group.codes, self._group_gain(group))
        return np.asarray(np.sqrt(self.residual_share_ / shares), dtype=np.float64)

    @staticmethod
    def _to_rows(effects: np.ndarray, group: SubjectRows) -> np.ndarray:
        """Return the effect of each row of `group` from the effects of the subjects."""
        return np.asarray(np.einsum("ra,raj->rj", group.basis, effects[group.codes]), dtype=np.float64)

    def predict_new_subject_effects(self, deviations: np.ndarray, group: SubjectRows) -> np.ndarray:
        """Return the effect of each row in `group`, predicted from the rows of the same subject.

        `deviations` are these rows in standardized units, minus the covariate, site and (if
        `nuisance_removed_`) nuisance effects.
        """
        return self._to_rows(self._blup(deviations, group, self._group_gain(group)), group)

    def estimate_site_effect(self, rows: np.ndarray, group: SubjectRows) -> np.ndarray:
        """Return the generalized least-squares mean of the rows of one new site.

        `rows` are minus the covariate effects and minus the stored effects of training subjects.
        `group` holds the rows of the other subjects.
        """
        ones = self.predict_new_subject_effects(np.ones((len(group.rows), rows.shape[1])), group)
        total = np.sum(rows, axis=0) - np.sum(ones * rows[group.rows], axis=0)
        return np.asarray(total / (float(len(rows)) - np.sum(ones, axis=0)), dtype=np.float64)

    def recover_new_subject_effects(
        self,
        harmonized: np.ndarray,
        offset: np.ndarray,
        group: SubjectRows,
        unmap: Callable[[np.ndarray], np.ndarray],
        jacobian: Callable[[np.ndarray], RowJacobian],
    ) -> np.ndarray:
        """Return the effects that `predict_new_subject_effects()` gave, from the harmonized rows.

        A harmonized row is `h = map(r) + Z u`, where `u = blup(r + Z u + offset)` and `r` is the residual.
        With `r = unmap(h - Z u)`, this is one equation in `u` for each subject. Newton's method solves
        it. One step is exact when `unmap` is affine. More steps follow a quantile stage.
        """
        n_p = harmonized.shape[1]
        q = group.basis.shape[1]
        gain = self._group_gain(group)

        def error(effects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            on_rows = self._to_rows(effects, group)
            diff = effects - self._blup(unmap(harmonized - on_rows) + on_rows + offset, group, gain)
            return (diff, np.max(np.abs(diff), axis=(1, 2)))

        def scale(effects: np.ndarray) -> np.ndarray:
            return np.asarray(1.0 + np.max(np.abs(effects), axis=(1, 2)))

        # weight[r, a, j] is the change in effect a of feature j per unit of row r
        z = group.basis * group.informative[:, None]
        weight = np.einsum("rjab,rb->raj", gain[group.codes], z)
        members = np.split(np.argsort(group.codes, kind="stable"), np.cumsum(np.bincount(group.codes))[:-1])

        effects = self._blup(harmonized + offset, group, gain)
        diff, size = error(effects)
        best, best_size = effects.copy(), size.copy()
        for _ in range(_RECOVERY_MAX_ITER):
            active = size > _RECOVERY_TOL * scale(effects)
            if not np.any(active):
                break
            slopes = jacobian(harmonized - self._to_rows(effects, group))
            step = np.zeros_like(effects)
            with blas_thread_limit(q * n_p):  # many small solves; threads would compete for the CPU
                for i in np.flatnonzero(active):
                    rows = members[i]
                    change = np.eye(n_p) - slopes.of_rows(rows)
                    lhs_i = np.eye(q * n_p) - np.einsum(
                        "raj,rb,rjk->ajbk", weight[rows], group.basis[rows], change, optimize=True
                    ).reshape(q * n_p, q * n_p)
                    step[i] = np.linalg.solve(lhs_i, diff[i].reshape(-1)).reshape(q, n_p)
            # A Newton step reduces the absolute error, but not always the error relative to the effect
            length = np.where(active, 1.0, 0.0)
            pending = active.copy()
            for _ in range(_RECOVERY_MAX_HALVINGS):
                trial = effects - length[:, None, None] * step
                trial_diff, trial_size = error(trial)
                pending &= trial_size >= size
                if not np.any(pending):
                    break
                length[pending] *= 0.5
            crossing = active & (length < _RECOVERY_KINK_STEP)
            if np.any(crossing):
                # The search stopped just before a knot, where the slope changes. Twice the step passes
                # the knot. The error can increase a little, and the next step uses the new slope.
                length[crossing] *= 2.0
                trial = effects - length[:, None, None] * step
                trial_diff, trial_size = error(trial)
            effects, diff, size = trial, trial_diff, trial_size
            better = size < best_size
            best[better], best_size[better] = effects[better], size[better]
        effects, size = best, best_size
        n_failed = int(np.sum(size > _RECOVERY_STALL_TOL * scale(effects)))
        if n_failed:
            raise RuntimeError(
                f"inverse_transform() could not recover the effects of {n_failed} subjects that were not "
                f"in training. Check that the call has all visits that transform() had. The other subjects can "
                f"be restored in a separate call."
            )
        return self._to_rows(effects, group)

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize longitudinal random effects into JSON metadata + float64 arrays."""
        if (
            not self.is_fitted_
            or self.beta_ is None
            or self.subject_intercepts_ is None
            or self.lambda_u_ is None
            or self.var_e_ is None
            or self.var_u_ is None
        ):
            raise RuntimeError("Cannot serialize an unfitted LongitudinalLMEEffects.")
        ordered_subjs = sorted(self.subject_to_idx_.keys(), key=lambda k: self.subject_to_idx_[k])
        meta: dict[str, Any] = {
            "n_passes": self.n_passes,
            "ridge_alpha": self.ridge_alpha,
            "solver": self.solver,
            "has_random_slope": self.has_random_slope_,
            "slope_mean": self.slope_mean_,
            "slope_scale": self.slope_scale_,
            "subjects": ordered_subjs,
            "subjects_removed": self.subjects_removed_,
        }
        if self.subject_sites_ is not None:
            meta["subject_sites"] = [list(self.subject_sites_[u]) for u in ordered_subjs]
        arrays: dict[str, np.ndarray] = {
            "lme_beta": self.beta_,
            "lme_u_hat": self.subject_intercepts_,
            "lme_lambda_u": self.lambda_u_,
            "lme_var_e": self.var_e_,
            "lme_var_u": self.var_u_,
        }
        if (
            self.has_random_slope_
            and self.subject_slopes_ is not None
            and self.var_slope_ is not None
            and self.cov_u_slope_ is not None
        ):
            arrays["lme_u_slope"] = self.subject_slopes_
            arrays["lme_var_slope"] = self.var_slope_
            arrays["lme_cov_u_slope"] = self.cov_u_slope_
        if self.psi_ is not None and self.intercept_ is not None and self.residual_share_ is not None:
            site_names = sorted(self.site_effects_)
            parent_names = [sorted(level) for level in self.parent_effects_]
            meta["site_names"] = site_names
            meta["parent_names"] = parent_names
            meta["nuisance_removed"] = self.nuisance_removed_
            arrays["lme_psi"] = self.psi_
            arrays["lme_intercept"] = self.intercept_
            arrays["lme_residual_share"] = self.residual_share_
            arrays["lme_site_effects"] = np.stack([self.site_effects_[s] for s in site_names], axis=0)
            for ell, names in enumerate(parent_names):
                level = self.parent_effects_[ell]
                arrays[f"lme_p{ell}_effects"] = np.array(
                    [level[g] for g in names], dtype=np.float64
                ).reshape(len(names), len(self.intercept_))
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> LongitudinalLMEEffects:
        """Reconstruct LongitudinalLMEEffects from serialized state."""
        solver: LMESolverMode = meta.get("solver", "ridge_blup")
        obj = cls(
            n_passes=int(meta["n_passes"]),
            ridge_alpha=float(meta.get("ridge_alpha", 1e-3)),
            solver=solver,
        )
        subjs = list(meta["subjects"])
        obj.subject_to_idx_ = {s: i for i, s in enumerate(subjs)}
        if "subject_sites" in meta:
            obj.subject_sites_ = dict(zip(subjs, meta["subject_sites"], strict=True))
        obj.subjects_removed_ = bool(meta.get("subjects_removed", False))
        obj.beta_ = np.asarray(arrays["lme_beta"], dtype=np.float64)
        obj.subject_intercepts_ = np.asarray(arrays["lme_u_hat"], dtype=np.float64)
        obj.lambda_u_ = np.asarray(arrays["lme_lambda_u"], dtype=np.float64)
        obj.var_e_ = np.asarray(arrays["lme_var_e"], dtype=np.float64)
        obj.var_u_ = np.asarray(arrays["lme_var_u"], dtype=np.float64)
        obj.has_random_slope_ = bool(meta.get("has_random_slope", False))
        obj.slope_mean_ = float(meta.get("slope_mean", 0.0))
        obj.slope_scale_ = float(meta.get("slope_scale", 1.0))
        if obj.has_random_slope_ and "lme_u_slope" in arrays:
            obj.subject_slopes_ = np.asarray(arrays["lme_u_slope"], dtype=np.float64)
            obj.var_slope_ = np.asarray(arrays["lme_var_slope"], dtype=np.float64)
            obj.cov_u_slope_ = np.asarray(arrays["lme_cov_u_slope"], dtype=np.float64)
        if "lme_psi" in arrays:  # absent in a model from an earlier version
            obj.psi_ = np.asarray(arrays["lme_psi"], dtype=np.float64)
            obj.intercept_ = np.asarray(arrays["lme_intercept"], dtype=np.float64)
            obj.residual_share_ = np.asarray(arrays["lme_residual_share"], dtype=np.float64)
            obj.nuisance_removed_ = bool(meta["nuisance_removed"])
            obj.site_effects_ = dict(
                zip(meta["site_names"], np.asarray(arrays["lme_site_effects"], dtype=np.float64), strict=True)
            )
            obj.parent_effects_ = tuple(
                dict(zip(names, np.asarray(arrays[f"lme_p{ell}_effects"], dtype=np.float64), strict=True))
                for ell, names in enumerate(meta["parent_names"])
            )
        obj.is_fitted_ = True
        return obj
