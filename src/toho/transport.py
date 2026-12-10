"""Double-shrinkage Bures-Wasserstein barycenter and Monge-Brenier optimal transport maps."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import linalg
from sklearn.covariance import LedoitWolf

CovShrinkageMode = Literal["double", "lw", "none"]


def sym_psd_sqrt(mat: np.ndarray, floor: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return `(mat^{1/2}, mat^{-1/2})` for a symmetric PSD matrix with eigenvalue floor."""
    sym = 0.5 * (mat + mat.T)
    evals, evecs = linalg.eigh(sym)
    evals = np.maximum(evals, floor)
    sq = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    inv_sq = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    return (0.5 * (sq + sq.T), 0.5 * (inv_sq + inv_sq.T))


def sym_psd_inv(mat: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Return the symmetric inverse `mat^{-1}` of a symmetric positive-definite matrix."""
    sym = 0.5 * (mat + mat.T)
    evals, evecs = linalg.eigh(sym)
    evals = np.maximum(evals, floor)
    inv_m = (evecs * (1.0 / evals)[None, :]) @ evecs.T
    return np.asarray(0.5 * (inv_m + inv_m.T), dtype=np.float64)


def monge_brenier_map(
    source_cov: np.ndarray,
    target_cov: np.ndarray,
    floor: float = 1e-5,
) -> np.ndarray:
    """Compute the unique SPD Monge-Brenier linear OT map pushing `N(0, source_cov)` to `N(0, target_cov)`.

    Formula:
        `A = Sigma_s^{-1/2} (Sigma_s^{1/2} Sigma_t Sigma_s^{1/2})^{1/2} Sigma_s^{-1/2}`
    which satisfies `A Sigma_s A = Sigma_t` and minimizes `E[||Z - A Z||_2^2]`.
    """
    s_sq, s_inv = sym_psd_sqrt(source_cov, floor=floor)
    mid, _ = sym_psd_sqrt(s_sq @ target_cov @ s_sq, floor=floor)
    a_mat = s_inv @ mid @ s_inv
    return np.asarray(0.5 * (a_mat + a_mat.T), dtype=np.float64)


def compute_bures_wasserstein_barycenter(
    site_covs: dict[str, np.ndarray],
    weights: dict[str, float],
    n_iter: int = 12,
    floor: float = 1e-5,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Compute the weighted Bures-Wasserstein Fréchet barycenter via Alvarez-Esteban (2016) fixed-point iteration.

    Stops early when relative Frobenius change `<= tol` (set `tol=0.0` to always run all `n_iter` steps).
    Returns `(bary_cov, last_rel_delta)`.
    """
    sites = sorted(site_covs.keys())
    n_p = next(iter(site_covs.values())).shape[0]
    bary_cov = np.zeros((n_p, n_p), dtype=np.float64)
    for s in sites:
        bary_cov += weights[s] * site_covs[s]

    last_delta = 0.0
    tol_f = max(0.0, float(tol))
    for _ in range(max(1, int(n_iter))):
        prev = bary_cov
        b_sq, b_inv = sym_psd_sqrt(bary_cov, floor=floor)
        inner_sum = np.zeros((n_p, n_p), dtype=np.float64)
        for s in sites:
            prod = b_sq @ site_covs[s] @ b_sq
            p_sq, _ = sym_psd_sqrt(prod, floor=floor)
            inner_sum += weights[s] * p_sq
        bary_cov = b_inv @ (inner_sum @ inner_sum) @ b_inv
        bary_cov = 0.5 * (bary_cov + bary_cov.T)
        denom = max(float(linalg.norm(prev, ord="fro")), 1e-12)
        last_delta = float(linalg.norm(bary_cov - prev, ord="fro")) / denom
        if tol_f > 0.0 and last_delta <= tol_f:
            break

    return (bary_cov, last_delta)


class BuresWassersteinMap:
    """Double-shrinkage Bures-Wasserstein Optimal Transport multivariate site aligner.

    `cov_shrinkage` controls site covariance regularization:
      - `"double"` (default): Ledoit-Wolf per-site shrinkage blended toward global LW covariance
        by `alpha_s = min(1, n_s / max(2 * P, 12))`.
      - `"lw"`: Ledoit-Wolf per-site shrinkage only (no global blending).
      - `"none"`: Empirical sample covariance (+ tiny `1e-4 I` ridge for PSD inversion).
    """

    def __init__(
        self,
        n_iter: int = 12,
        cov_shrinkage: CovShrinkageMode = "double",
        reference_site: str | None = None,
        eig_floor: float = 1e-5,
        tol: float = 1e-9,
    ) -> None:
        if cov_shrinkage not in ("double", "lw", "none"):
            raise ValueError(
                f"cov_shrinkage must be 'double', 'lw', or 'none'; got {cov_shrinkage!r}."
            )
        self.n_iter = max(1, int(n_iter))
        self.cov_shrinkage: CovShrinkageMode = cov_shrinkage
        self.reference_site = reference_site
        self.eig_floor = float(eig_floor)
        self.tol = max(0.0, float(tol))

        self.target_mean_: np.ndarray | None = None
        self.target_cov_: np.ndarray | None = None
        self.global_cov_: np.ndarray | None = None
        self.site_means_: dict[str, np.ndarray] = {}
        self.site_covs_: dict[str, np.ndarray] = {}
        self.site_maps_: dict[str, np.ndarray] = {}
        self.site_inv_maps_: dict[str, np.ndarray] = {}
        self.site_counts_: dict[str, int] = {}
        self.site_blend_alphas_: dict[str, float] = {}
        self.barycenter_delta_: float = 0.0
        self.is_fitted_: bool = False

    def fit(self, z_tr: np.ndarray, sites_tr: np.ndarray) -> BuresWassersteinMap:
        """Fit regularized site covariances, target barycenter/reference, and Monge-Brenier maps."""
        uniq_sites = sorted(np.unique(sites_tr).tolist())
        if self.reference_site is not None and self.reference_site not in uniq_sites:
            raise ValueError(
                f"reference_site={self.reference_site!r} was not found in training sites {uniq_sites}."
            )

        n_tr, n_p = z_tr.shape
        lw_glob = LedoitWolf().fit(z_tr)
        cov_glob = np.asarray(lw_glob.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)

        site_means: dict[str, np.ndarray] = {}
        site_covs: dict[str, np.ndarray] = {}
        site_counts: dict[str, int] = {}
        site_alphas: dict[str, float] = {}
        weights: dict[str, float] = {}

        for s in uniq_sites:
            xs = z_tr[sites_tr == s]
            n_s = int(xs.shape[0])
            site_counts[s] = n_s
            weights[s] = float(n_s) / float(n_tr)
            site_means[s] = np.mean(xs, axis=0)
            if n_s >= 5:
                if self.cov_shrinkage == "none":
                    cov_s = np.atleast_2d(np.cov(xs, rowvar=False)) + 1e-4 * np.eye(n_p)
                    site_covs[s] = cov_s
                    site_alphas[s] = 1.0
                else:
                    lw = LedoitWolf().fit(xs)
                    cov_s = np.asarray(lw.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                    if self.cov_shrinkage == "lw":
                        site_covs[s] = cov_s
                        site_alphas[s] = 1.0
                    else:
                        alpha = min(1.0, float(n_s) / float(max(2 * n_p, 12)))
                        site_covs[s] = alpha * cov_s + (1.0 - alpha) * cov_glob
                        site_alphas[s] = alpha
            else:
                site_covs[s] = cov_glob.copy()
                site_alphas[s] = 0.0

        if self.reference_site is not None:
            target_mean = site_means[self.reference_site].copy()
            target_cov = site_covs[self.reference_site].copy()
            bary_delta = 0.0
        else:
            target_mean = np.zeros(n_p, dtype=np.float64)
            for s in uniq_sites:
                target_mean += weights[s] * site_means[s]
            target_cov, bary_delta = compute_bures_wasserstein_barycenter(
                site_covs,
                weights,
                n_iter=self.n_iter,
                floor=self.eig_floor,
                tol=self.tol,
            )

        site_maps: dict[str, np.ndarray] = {}
        site_inv_maps: dict[str, np.ndarray] = {}
        for s in uniq_sites:
            if self.reference_site is not None and s == self.reference_site:
                a_s = np.eye(n_p, dtype=np.float64)
                a_inv = np.eye(n_p, dtype=np.float64)
            else:
                a_s = monge_brenier_map(site_covs[s], target_cov, floor=self.eig_floor)
                a_inv = sym_psd_inv(a_s, floor=1e-10)
            site_maps[s] = a_s
            site_inv_maps[s] = a_inv

        self.target_mean_ = np.asarray(target_mean, dtype=np.float64)
        self.target_cov_ = np.asarray(target_cov, dtype=np.float64)
        self.global_cov_ = cov_glob
        self.site_means_ = site_means
        self.site_covs_ = site_covs
        self.site_maps_ = site_maps
        self.site_inv_maps_ = site_inv_maps
        self.site_counts_ = site_counts
        self.site_blend_alphas_ = site_alphas
        self.barycenter_delta_ = bary_delta
        self.is_fitted_ = True
        return self

    def transform(self, z: np.ndarray, sites: np.ndarray) -> np.ndarray:
        """Apply Monge-Brenier affine transport to seen sites (unseen sites pass through unchanged)."""
        if not self.is_fitted_ or self.target_mean_ is None:
            raise RuntimeError("BuresWassersteinMap must be fitted before transform().")
        out = np.array(z, dtype=np.float64, copy=True)
        for s, a_s in self.site_maps_.items():
            mask = sites == s
            if np.any(mask):
                out[mask] = self.target_mean_ + (z[mask] - self.site_means_[s]) @ a_s.T
        return out

    def inverse_transform(self, z_harm: np.ndarray, sites: np.ndarray) -> np.ndarray:
        """Exact analytical inverse of `transform()` for seen sites."""
        if not self.is_fitted_ or self.target_mean_ is None:
            raise RuntimeError("BuresWassersteinMap must be fitted before inverse_transform().")
        out = np.array(z_harm, dtype=np.float64, copy=True)
        for s, a_inv in self.site_inv_maps_.items():
            mask = sites == s
            if np.any(mask):
                out[mask] = self.site_means_[s] + (z_harm[mask] - self.target_mean_) @ a_inv.T
        return out

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted BW-OT map into JSON metadata + float64 arrays."""
        if (
            not self.is_fitted_
            or self.target_mean_ is None
            or self.target_cov_ is None
            or self.global_cov_ is None
        ):
            raise RuntimeError("Cannot serialize an unfitted BuresWassersteinMap.")
        site_names = sorted(self.site_maps_.keys())
        meta: dict[str, Any] = {
            "n_iter": self.n_iter,
            "cov_shrinkage": self.cov_shrinkage,
            "reference_site": self.reference_site,
            "eig_floor": self.eig_floor,
            "tol": self.tol,
            "barycenter_delta": self.barycenter_delta_,
            "site_names": site_names,
            "site_counts": {s: self.site_counts_[s] for s in site_names},
            "site_blend_alphas": {s: self.site_blend_alphas_[s] for s in site_names},
        }
        arrays: dict[str, np.ndarray] = {
            "bw_target_mean": self.target_mean_,
            "bw_target_cov": self.target_cov_,
            "bw_global_cov": self.global_cov_,
            "bw_site_means": np.stack([self.site_means_[s] for s in site_names], axis=0),
            "bw_site_covs": np.stack([self.site_covs_[s] for s in site_names], axis=0),
            "bw_site_maps": np.stack([self.site_maps_[s] for s in site_names], axis=0),
            "bw_site_inv_maps": np.stack([self.site_inv_maps_[s] for s in site_names], axis=0),
        }
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> BuresWassersteinMap:
        """Reconstruct a fitted BuresWassersteinMap from serialized state."""
        obj = cls(
            n_iter=int(meta["n_iter"]),
            cov_shrinkage=meta["cov_shrinkage"],
            reference_site=meta["reference_site"],
            eig_floor=float(meta["eig_floor"]),
            tol=float(meta.get("tol", 1e-9)),
        )
        site_names = list(meta["site_names"])
        obj.target_mean_ = np.asarray(arrays["bw_target_mean"], dtype=np.float64)
        obj.target_cov_ = np.asarray(arrays["bw_target_cov"], dtype=np.float64)
        obj.global_cov_ = np.asarray(arrays["bw_global_cov"], dtype=np.float64)
        means = np.asarray(arrays["bw_site_means"], dtype=np.float64)
        covs = np.asarray(arrays["bw_site_covs"], dtype=np.float64)
        maps = np.asarray(arrays["bw_site_maps"], dtype=np.float64)
        inv_maps = np.asarray(arrays["bw_site_inv_maps"], dtype=np.float64)
        obj.site_means_ = {s: means[i] for i, s in enumerate(site_names)}
        obj.site_covs_ = {s: covs[i] for i, s in enumerate(site_names)}
        obj.site_maps_ = {s: maps[i] for i, s in enumerate(site_names)}
        obj.site_inv_maps_ = {s: inv_maps[i] for i, s in enumerate(site_names)}
        obj.site_counts_ = {str(k): int(v) for k, v in meta["site_counts"].items()}
        obj.site_blend_alphas_ = {str(k): float(v) for k, v in meta["site_blend_alphas"].items()}
        obj.barycenter_delta_ = float(meta["barycenter_delta"])
        obj.is_fitted_ = True
        return obj
