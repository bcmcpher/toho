"""Longitudinal linear mixed-effects residualization (`ridge_blup` and exact Profile `reml`) with optional random slopes.

Implements `LongitudinalLMEEffects`, a pure-NumPy/SciPy block-diagonal Woodbury mixed-effects
solver supporting both random intercepts `(1 | subject)` and correlated random intercepts +
random slopes `(1 + time | subject)` with zero dense `N × N_subj` matrix allocation and strict
out-of-sample subject isolation (`u = 0` for unseen subjects).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize, minimize_scalar

LMESolverMode = Literal["ridge_blup", "reml"]
_EPS = 1e-8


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


class LongitudinalLMEEffects:
    """Longitudinal linear mixed-effects solver (`ridge_blup` or exact Profile `reml`) for `toho`.

    Supports both random intercepts `(1 | subject)` and correlated random intercepts + random
    slopes `(1 + time | subject)` using exact block-diagonal Woodbury elimination (zero dense
    `N × N_subj` matrix allocation). At transform time, returning subjects recover their learned
    random effects while unseen test subjects strictly receive `u = 0` for zero train/test leakage.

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

        if self.solver == "ridge_blup":
            lam_slp = np.ones(n_p, dtype=np.float64)
            for _ in range(self.n_passes):
                lam_int_c = np.clip(lambda_u, 0.1, 50.0)
                lam_slp_c = np.clip(lam_slp, 0.1, 50.0)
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
                    psi = sig_e2 * (l_opt @ l_opt.T)
                    var_e[j] = sig_e2
                    var_u[j] = float(psi[0, 0])
                    lambda_u[j] = sig_e2 / max(float(psi[0, 0]), 1e-8)
                    if var_slope is not None and cov_u_slope is not None:
                        var_slope[j] = float(psi[1, 1])
                        cov_u_slope[j] = float(psi[1, 0])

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

    def predict_subject_effects(
        self,
        subjects: np.ndarray,
        n_features: int,
        slope_vals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return learned random intercepts (+ optional slopes) for seen subjects and strict zeros for unseen."""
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
        }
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
        obj.is_fitted_ = True
        return obj
