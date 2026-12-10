"""Longitudinal linear mixed-effects residualization for repeated-measures BW-OT."""

from __future__ import annotations

from typing import Any

import numpy as np


class LongitudinalLMEEffects:
    """Adaptive 2-pass ridge-BLUP subject random-intercept solver for Longitudinal BW-OT.

    Jointly estimates site fixed effects, biological covariate slopes `beta`, and Empirical-Bayes
    shrunk subject random intercepts `u_i` strictly on training data. At transform time, returning
    subjects recover their learned `u_i` while unseen test subjects strictly receive `u = 0` to
    guarantee zero train/test leakage.
    """

    def __init__(self, n_passes: int = 2, ridge_alpha: float = 1e-2) -> None:
        self.n_passes = max(1, int(n_passes))
        self.ridge_alpha = float(ridge_alpha)

        self.beta_: np.ndarray | None = None
        self.site_effects_: dict[str, np.ndarray] = {}
        self.subject_to_idx_: dict[str, int] = {}
        self.subject_intercepts_: np.ndarray | None = None
        self.lambda_u_: np.ndarray | None = None
        self.var_e_: np.ndarray | None = None
        self.var_u_: np.ndarray | None = None
        self.is_fitted_: bool = False

    def fit(
        self,
        z_tr: np.ndarray,
        sites_tr: np.ndarray,
        subjects_tr: np.ndarray,
        c_tr: np.ndarray | None,
    ) -> LongitudinalLMEEffects:
        """Fit adaptive ridge-BLUP subject random intercepts and covariate slopes on train data.

        Uses exact block-diagonal Schur complement elimination over the subject random-intercept
        block so complexity scales as `O(P · (p_f² · n_u + p_f³))` instead of `O(P · (p_f + n_u)³)`.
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

        # Precompute fixed-block cross-products and subject aggregates without allocating dense (N, n_u)
        ftf = f_mat.T @ f_mat
        fty = f_mat.T @ z_tr
        m_u = np.bincount(subj_idx, minlength=n_u).astype(np.float64)
        counts_s = np.bincount(site_idx, minlength=n_s).astype(np.float64)[:, None]

        utf = np.zeros((n_u, p_f), dtype=np.float64)
        np.add.at(utf, subj_idx, f_mat)
        ftu = utf.T

        uty = np.zeros((n_u, n_p), dtype=np.float64)
        np.add.at(uty, subj_idx, z_tr)

        reg_f = np.zeros(p_f, dtype=np.float64)
        reg_f[:n_s] = 1e-4
        if n_c > 0:
            reg_f[n_s:] = self.ridge_alpha
        ftf_reg = ftf + np.diag(reg_f)

        lambda_u = np.full(n_p, 1.0, dtype=np.float64)
        gamma_hat = np.zeros((n_s, n_p), dtype=np.float64)
        beta_hat = np.zeros((n_c, n_p), dtype=np.float64)
        u_hat = np.zeros((n_u, n_p), dtype=np.float64)
        var_e = np.ones(n_p, dtype=np.float64)
        var_u = np.ones(n_p, dtype=np.float64)

        for _ in range(self.n_passes):
            lam_clipped = np.clip(lambda_u, 0.1, 50.0)
            if n_p > 0 and bool(np.all(lam_clipped == lam_clipped[0])):
                d_inv = 1.0 / (m_u + float(lam_clipped[0]))
                ftu_d = ftu * d_inv[None, :]
                schur = ftf_reg - ftu_d @ utf
                rhs = fty - ftu_d @ uty
                theta_f = np.linalg.solve(schur, rhs)
                gamma_hat = theta_f[:n_s, :].copy()
                if n_c > 0:
                    beta_hat = theta_f[n_s:, :].copy()
                u_hat = d_inv[:, None] * (uty - utf @ theta_f)
            else:
                for j in range(n_p):
                    d_inv = 1.0 / (m_u + float(lam_clipped[j]))
                    ftu_d = ftu * d_inv[None, :]
                    schur = ftf_reg - ftu_d @ utf
                    rhs_j = fty[:, j] - ftu_d @ uty[:, j]
                    theta_j = np.linalg.solve(schur, rhs_j)
                    gamma_hat[:, j] = theta_j[:n_s]
                    if n_c > 0:
                        beta_hat[:, j] = theta_j[n_s:]
                    u_hat[:, j] = d_inv * (uty[:, j] - utf @ theta_j)

            g_mean = np.sum(gamma_hat * counts_s, axis=0, keepdims=True) / max(float(n_tr), 1.0)
            gamma_hat = gamma_hat - g_mean
            cov_part = c_tr @ beta_hat if (c_tr is not None and n_c > 0) else 0.0
            resid_tr = z_tr - gamma_hat[site_idx] - u_hat[subj_idx] - cov_part
            var_e = np.var(resid_tr, axis=0) + 1e-4
            var_u = np.var(u_hat, axis=0) + 1e-4
            lambda_u = var_e / var_u

        self.beta_ = beta_hat
        self.site_effects_ = {s: gamma_hat[i].copy() for i, s in enumerate(uniq_sites)}
        self.subject_to_idx_ = subj_to_idx
        self.subject_intercepts_ = u_hat
        self.lambda_u_ = lambda_u
        self.var_e_ = var_e
        self.var_u_ = var_u
        self.is_fitted_ = True
        return self

    def predict_subject_effects(self, subjects: np.ndarray, n_features: int) -> np.ndarray:
        """Return learned random intercepts for seen subjects and strict zeros for unseen subjects."""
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
            "subjects": ordered_subjs,
        }
        arrays: dict[str, np.ndarray] = {
            "lme_beta": self.beta_,
            "lme_u_hat": self.subject_intercepts_,
            "lme_lambda_u": self.lambda_u_,
            "lme_var_e": self.var_e_,
            "lme_var_u": self.var_u_,
        }
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> LongitudinalLMEEffects:
        """Reconstruct LongitudinalLMEEffects from serialized state."""
        obj = cls(
            n_passes=int(meta["n_passes"]),
            ridge_alpha=float(meta.get("ridge_alpha", 1e-3)),
        )
        subjs = list(meta["subjects"])
        obj.subject_to_idx_ = {s: i for i, s in enumerate(subjs)}
        obj.beta_ = np.asarray(arrays["lme_beta"], dtype=np.float64)
        obj.subject_intercepts_ = np.asarray(arrays["lme_u_hat"], dtype=np.float64)
        obj.lambda_u_ = np.asarray(arrays["lme_lambda_u"], dtype=np.float64)
        obj.var_e_ = np.asarray(arrays["lme_var_e"], dtype=np.float64)
        obj.var_u_ = np.asarray(arrays["lme_var_u"], dtype=np.float64)
        obj.is_fitted_ = True
        return obj
