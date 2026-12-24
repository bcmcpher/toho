"""Double-shrinkage Bures-Wasserstein barycenter and Monge-Brenier optimal transport maps.

Provides SPD matrix primitives (`sym_psd_sqrt`, `sym_psd_inv`, `monge_brenier_map`), the
Alvarez-Esteban (2016) fixed-point Bures-Wasserstein Fréchet barycenter solver
(`compute_bures_wasserstein_barycenter`), and the stateful multivariate site aligner
(`BuresWassersteinMap`) supporting double covariance shrinkage, reference-site pinning,
closed-form unseen-site adaptation (`adapt_site`), exact analytical inversion, and
pickle-free serialization.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal

import numpy as np
from scipy import linalg
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf

from toho.covariates import _huber_location

CovShrinkageMode = Literal["double", "lw", "none"]
MeanShrinkageMode = Literal["eb", "none"]

# Below this number of rows, a site has no covariance estimate of its own
MIN_COV_ROWS = 5
# Weight of the ratio that all features share, in between-site degrees of freedom
_RATIO_PRIOR_DOF = 4
# Below this number of within-site degrees of freedom, the pooled covariance is blended toward the
# identity, and the site means are not shrunk
_MIN_WITHIN_DF = 10
# A site mean that is this many standard errors or more from its prior is treated as a real offset
_MAX_SHRINK_SE = 2.0

MEAN_SHRINKAGE_OFF_MESSAGE = (
    "mean_shrinkage='eb' is not applied, because the quantile or heteroscedastic stage removes the full "
    "sample offset of each site first."
)


def small_site_message(site_counts: Mapping[str, int]) -> str | None:
    """Return a warning that names the sites with too few rows for a covariance, or None."""
    small = {s: n for s, n in sorted(site_counts.items()) if n < MIN_COV_ROWS}
    if not small:
        return None
    listed = ", ".join(f"{s!r} (n={n})" for s, n in list(small.items())[:5])
    more = f" and {len(small) - 5} more" if len(small) > 5 else ""
    return (
        f"{len(small)} site(s) have fewer than {MIN_COV_ROWS} rows: {listed}{more}. Their covariance "
        f"is taken from the pooled or parent estimate, and their mean is uncertain."
    )


def estimate_between_site_variance(
    site_means: Mapping[str, np.ndarray],
    site_counts: Mapping[str, int],
    sigma2: np.ndarray,
    site_groups: Mapping[str, str] | None = None,
) -> np.ndarray | None:
    """Estimate the variance of the true site means for each feature (unbalanced one-way ANOVA).

    With `site_groups`, this is the variance of site means within their parent group. The estimate
    needs replication: below 2 between-site degrees of freedom (3 sites in one group) the result is
    None, which means "do not shrink". Below 4 (5 sites) all features share one ratio to `sigma2`.
    From there on, each feature has its own ratio, moderated toward the shared one, because a single
    low estimate would shrink a real site offset too much. The ratio is pooled and not the variance:
    the residuals are standardized by their total variance, which contains the site offsets. A feature
    with an extreme ratio has a limited influence on the shared one.
    """
    groups: dict[str, list[str]] = {}
    for s in site_means:
        groups.setdefault(site_groups[s] if site_groups is not None else "", []).append(s)
    dof = len(site_means) - len(groups)
    if dof < 2:
        return None
    ss = np.zeros_like(sigma2)
    eff_n = 0.0
    for members in groups.values():
        n = np.array([float(site_counts[s]) for s in members])
        mu = np.stack([site_means[s] for s in members], axis=0)
        ss += n @ (mu - (n @ mu) / np.sum(n)) ** 2
        eff_n += float(np.sum(n) - np.sum(n**2) / np.sum(n))
    # Rounding error gives a feature that is constant within each site a tiny positive variance
    varies = sigma2 > 1e-10 * float(np.max(sigma2, initial=0.0))
    if not np.any(varies):
        return None
    safe_sigma2 = np.where(varies, sigma2, 1.0)
    f_stat = np.where(varies, ss / (float(dof) * safe_sigma2), 1.0)
    ratio = (f_stat - 1.0) * float(dof) / eff_n
    f_shared = float(np.mean(np.minimum(f_stat[varies], 10.0 * np.median(f_stat[varies]))))
    shared = (f_shared - 1.0) * float(dof) / eff_n
    own_weight = float(dof) / float(dof + _RATIO_PRIOR_DOF) if dof >= 4 else 0.0
    ratio = own_weight * ratio + (1.0 - own_weight) * shared
    return np.asarray(np.maximum(ratio, 0.0) * sigma2, dtype=np.float64)


def shrink_site_mean(
    mean: np.ndarray, n: int, prior: np.ndarray, tau2: np.ndarray, sigma2: np.ndarray
) -> np.ndarray:
    """Return the empirical-Bayes site mean: `prior + tau2 / (tau2 + sigma2 / n) * (mean - prior)`.

    `tau2` describes a typical site and feature, and it can be far too small for a site with an unusual
    offset. The step toward the prior is therefore limited to `4 * se**2 / |mean - prior|`, where
    `se**2 = sigma2 / n`. An offset of many standard errors is then removed almost completely.
    """
    se2 = sigma2 / float(n)
    total = tau2 + se2
    weight = np.where(total > 0.0, tau2 / np.where(total > 0.0, total, 1.0), 1.0)
    dev = mean - prior
    dist = np.abs(dev)
    limit = _MAX_SHRINK_SE**2 * se2 / np.where(dist > 0.0, dist, 1.0)
    step = np.minimum((1.0 - weight) * dist, limit)
    return np.asarray(mean - np.sign(dev) * step, dtype=np.float64)


def stabilize_pooled_cov(cov: np.ndarray, within_df: int) -> np.ndarray:
    """Blend a pooled covariance that rests on very few rows toward the identity.

    Ledoit-Wolf does not detect this case: the two centered rows of a two-row site are mirror images,
    so it sees no sampling noise and returns a matrix close to rank 1.
    """
    weight = min(1.0, float(within_df) / float(_MIN_WITHIN_DF))
    return np.asarray(weight * cov + (1.0 - weight) * np.eye(cov.shape[0]), dtype=np.float64)


def _robust_location_and_lw_cov(
    x: np.ndarray,
    *,
    coord_clip: float = 4.5,
    max_iter: int = 4,
    use_lw: bool = True,
    use_thread_context: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-tier Huber robust location and Ledoit-Wolf covariance estimator.

    1. Coordinate-wise Huber mean + soft winsorization beyond `±coord_clip * MAD` guards against
       cell-wise segmentation spikes (e.g., 100-MAD FreeSurfer ROI failures).
    2. Row-wise Huber Mahalanobis M-estimator weights (`c_p = chi2.ppf(0.975, p)`) with exact
       Gaussian consistency correction guard against whole-scan motion/QC outliers while keeping
       clean multivariate Gaussian data >97% unweighted and unbiased.
    """
    arr = np.asarray(x, dtype=np.float64)
    n, n_p = arr.shape
    mu = _huber_location(arr, k=1.5)
    if n < 5:
        return (mu, np.eye(n_p, dtype=np.float64))

    mad = np.median(np.abs(arr - mu[None, :]), axis=0)
    sd_fb = np.std(arr, axis=0)
    scale = np.where(mad > 1e-8, 1.4826 * mad, np.where(sd_fb > 1e-8, sd_fb, 1.0))
    c_lim = max(float(coord_clip), 2.5)
    x_c = mu[None, :] + np.clip(arr - mu[None, :], -c_lim * scale[None, :], c_lim * scale[None, :])

    # Exact consistency factor sigma_c = E[min(chi2_p, c_p)] / p so clean Gaussian cov is unbiased
    c_p = float(chi2.ppf(0.975, df=n_p))
    sigma_c = float(chi2.cdf(c_p, df=n_p + 2) + (c_p / float(n_p)) * (1.0 - chi2.cdf(c_p, df=n_p)))
    sigma_c = max(sigma_c, 0.5)

    weights = np.ones(n, dtype=np.float64)
    cov = np.eye(n_p, dtype=np.float64)
    ctx = blas_thread_limit(n_p) if use_thread_context else nullcontext()
    with ctx:
        for _ in range(max(1, int(max_iter))):
            w_sum = max(float(np.sum(weights)), 1e-12)
            mu = np.sum(weights[:, None] * x_c, axis=0) / w_sum
            centered = x_c - mu[None, :]
            # Scale weighted rows so sample covariance matches weighted scatter / sigma_c
            eff_scale = np.sqrt(weights * (float(n) / (w_sum * sigma_c)))
            x_w = centered * eff_scale[:, None]
            if use_lw:
                cov = np.asarray(
                    LedoitWolf(assume_centered=True, store_precision=False).fit(x_w).covariance_,
                    dtype=np.float64,
                )
            else:
                cov = (x_w.T @ x_w) / float(max(n - 1, 1))
            cov = 0.5 * (cov + cov.T) + 1e-4 * np.eye(n_p, dtype=np.float64)
            try:
                chol = linalg.cholesky(cov, lower=True, check_finite=False)
                sol = linalg.solve_triangular(chol, centered.T, lower=True, check_finite=False)
                d2 = np.sum(sol * sol, axis=0)
            except linalg.LinAlgError:
                cov_inv = sym_psd_inv(cov, floor=1e-6)
                d2 = np.einsum("ij,jk,ik->i", centered, cov_inv, centered)
            weights_new = np.minimum(1.0, c_p / np.maximum(d2, 1e-8))
            if float(np.max(np.abs(weights_new - weights))) < 1e-4:
                weights = weights_new
                break
            weights = weights_new

    return (np.asarray(mu, dtype=np.float64), cov)


def compute_batch_cov_relevance(
    z_centered: np.ndarray,
    groups: np.ndarray,
    *,
    prior_cov: np.ndarray | None = None,
    dof_per_group: dict[str, int] | None = None,
) -> float:
    """Estimate Empirical-Bayes covariance relevance `gamma in [0, 1]` for a categorical batch factor.

    Uses the exact finite-sample Wishart expectation of sample covariance Frobenius dispersion
    `E[sum_g w_g ||S_g - S_pool||_F^2] = sum_g w_g (1 - w_g) ((tr S)^2 + ||S||_F^2) / df_g`
    to separate genuine batch covariance heterogeneity from random sampling noise, shrinking
    pure noise factors smoothly to `0.0`.
    """
    n_tot, n_p = z_centered.shape
    if n_tot < 10 or n_p == 0:
        return 0.0
    uniq = sorted(np.unique(groups).tolist())
    if len(uniq) < 2:
        return 0.0

    if prior_cov is None:
        ref_cov = np.atleast_2d(np.cov(z_centered, rowvar=False))
    else:
        ref_cov = np.asarray(prior_cov, dtype=np.float64)

    tr_ref = float(np.trace(ref_cov))
    frob2_ref = float(np.sum(ref_cov * ref_cov))
    wishart_num = tr_ref * tr_ref + frob2_ref

    d_obs = 0.0
    e_noise = 0.0
    w_sum = 0.0
    for g in uniq:
        mask = groups == g
        xg = z_centered[mask]
        n_g = int(xg.shape[0])
        if n_g < 5:
            continue
        k_sub = int(dof_per_group.get(str(g), 1)) if dof_per_group is not None else 1
        eff_df = max(n_g - k_sub, 1)
        scale = min(np.sqrt(float(n_g - 1) / float(eff_df)), 2.0)
        s_g = np.atleast_2d(np.cov(xg * scale, rowvar=False))
        w_g = float(n_g) / float(n_tot)
        diff = s_g - ref_cov
        d_obs += w_g * float(np.sum(diff * diff))
        e_noise += w_g * max(1.0 - w_g, 0.1) * wishart_num / float(eff_df)
        w_sum += w_g

    if w_sum <= 0.0 or d_obs <= 1e-12:
        return 0.0
    return float(np.clip((d_obs - e_noise) / (d_obs + 1e-12), 0.0, 1.0))


def blas_thread_limit(dim: int) -> AbstractContextManager[Any]:
    """Bound BLAS threads during many small/medium matrix operations to avoid oversubscription."""
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]
    except Exception:
        return nullcontext()
    limit = 1 if dim <= 512 else 4
    ctx: AbstractContextManager[Any] = threadpool_limits(limits=limit, user_api="blas")
    return ctx


def sym_psd_sqrt(mat: np.ndarray, floor: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return `(mat^{1/2}, mat^{-1/2})` for a symmetric PSD matrix with eigenvalue floor.

    Parameters
    ----------
    mat : ndarray of shape (P, P)
        Symmetric positive semi-definite matrix (symmetrized internally).
    floor : float, default=1e-5
        Lower eigenvalue clamp ensuring numerical invertibility.

    Returns
    -------
    tuple[ndarray, ndarray]
        Symmetric `(mat^{1/2}, mat^{-1/2})` float64 matrices of shape `(P, P)`.
    """
    sym = 0.5 * (mat + mat.T)
    evals, evecs = linalg.eigh(sym, driver="evd", check_finite=False)
    evals = np.maximum(evals, floor)
    sq = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    inv_sq = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    return (0.5 * (sq + sq.T), 0.5 * (inv_sq + inv_sq.T))


def sym_psd_inv(mat: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Return the symmetric inverse `mat^{-1}` of a symmetric positive-definite matrix.

    Parameters
    ----------
    mat : ndarray of shape (P, P)
        Symmetric positive-definite matrix.
    floor : float, default=1e-8
        Lower eigenvalue clamp preventing division by zero.

    Returns
    -------
    ndarray of shape (P, P)
        Symmetric `float64` inverse matrix.
    """
    sym = 0.5 * (mat + mat.T)
    evals, evecs = linalg.eigh(sym, driver="evd", check_finite=False)
    evals = np.maximum(evals, floor)
    inv_m = (evecs * (1.0 / evals)[None, :]) @ evecs.T
    return np.asarray(0.5 * (inv_m + inv_m.T), dtype=np.float64)


def _monge_brenier_pair(
    source_cov: np.ndarray,
    target_cov: np.ndarray,
    floor: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(A, A^{-1})` jointly from two eigendecompositions instead of three."""
    s_sq, s_inv = sym_psd_sqrt(source_cov, floor=floor)
    mid, mid_inv = sym_psd_sqrt(s_sq @ target_cov @ s_sq, floor=floor)
    a_mat = s_inv @ mid @ s_inv
    a_inv = s_sq @ mid_inv @ s_sq
    return (
        np.asarray(0.5 * (a_mat + a_mat.T), dtype=np.float64),
        np.asarray(0.5 * (a_inv + a_inv.T), dtype=np.float64),
    )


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
    with blas_thread_limit(source_cov.shape[0]):
        a_mat, _ = _monge_brenier_pair(source_cov, target_cov, floor=floor)
    return a_mat


def compute_bures_wasserstein_barycenter(
    site_covs: dict[str, np.ndarray],
    weights: dict[str, float],
    n_iter: int = 12,
    floor: float = 1e-5,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Compute the weighted Bures-Wasserstein Fréchet barycenter via Alvarez-Esteban (2016) fixed-point iteration.

    Iterates `B_{k+1} = B_k^{-1/2} (sum_s w_s (B_k^{1/2} Sigma_s B_k^{1/2})^{1/2})^2 B_k^{-1/2}`
    until relative Frobenius change `<= tol` or `n_iter` steps complete.

    Parameters
    ----------
    site_covs : dict[str, ndarray]
        Mapping of site identifier to `(P, P)` regularized SPD covariance matrix.
    weights : dict[str, float]
        Non-negative site weights summing to 1.0 (typically proportional to site sample sizes).
    n_iter : int, default=12
        Maximum fixed-point iterations.
    floor : float, default=1e-5
        Eigenvalue floor passed to `sym_psd_sqrt`.
    tol : float, default=1e-9
        Relative Frobenius convergence tolerance (`0.0` runs all `n_iter` steps).

    Returns
    -------
    tuple[ndarray, float]
        `(bary_cov, last_rel_delta)` where `bary_cov` is the `(P, P)` SPD barycenter covariance
        and `last_rel_delta` is the final relative Frobenius step norm.
    """
    sites = sorted(site_covs.keys())
    n_p = next(iter(site_covs.values())).shape[0]
    bary_cov = np.zeros((n_p, n_p), dtype=np.float64)
    for s in sites:
        bary_cov += weights[s] * site_covs[s]

    last_delta = 0.0
    tol_f = max(0.0, float(tol))
    with blas_thread_limit(n_p):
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


_SITE_ATTRIBUTES = (
    "site_means_", "site_covs_", "site_maps_", "site_inv_maps_", "site_counts_", "site_blend_alphas_",
)  # fmt: skip
_PARENT_ATTRIBUTES = ("parent_means_", "parent_covs_", "parent_maps_", "parent_inv_maps_")


class BuresWassersteinMap:
    """Double-shrinkage Bures-Wasserstein Optimal Transport multivariate site aligner.

    Maps each site's mean and `P × P` covariance onto the weighted Bures-Wasserstein barycenter
    (or a pinned `reference_site`) using the unique SPD Monge-Brenier map `A_s` minimizing
    expected squared biological displacement `E[||Z - T_s(Z)||_2^2]`.

    Parameters
    ----------
    n_iter : int, default=12
        Maximum fixed-point iterations for barycenter computation.
    cov_shrinkage : {"double", "lw", "none"}, default="double"
        - `"double"`: Per-site Ledoit-Wolf covariance blended toward pooled global Ledoit-Wolf
          covariance by `alpha_s = min(1, n_s / max(2 * P, 12))` (`alpha_s = 0` when `n_s < 5`).
        - `"lw"`: Per-site Ledoit-Wolf shrinkage only (no global blending).
        - `"none"`: Empirical sample covariance plus `1e-4 I` ridge.
    reference_site : str, optional
        Canonical training site target (left identically unchanged); `None` uses the barycenter.
    eig_floor : float, default=1e-5
        Eigenvalue floor for SPD matrix square roots and inversions.
    tol : float, default=1e-9
        Early-stopping relative Frobenius tolerance for the barycenter fixed-point iteration.
    mean_shrinkage : {"eb", "none"}, default="eb"
        - `"eb"`: Shrinks each site mean toward the pooled mean (or the mean of its parent batch) by
          `tau2 / (tau2 + sigma2 / n_s)` per feature. The reference site is not shrunk. An offset of
          many standard errors is not shrunk either (see `shrink_site_mean`).
        - `"none"`: Uses the sample mean of each site.
    """

    # Class-level defaults, for a map that an earlier version pickled without them
    mean_shrinkage: MeanShrinkageMode = "none"
    prior_mean_: np.ndarray | None = None
    tau2_: np.ndarray | None = None
    sigma2_: np.ndarray | None = None
    site_parents_: Mapping[str, Sequence[str]] = {}

    def __init__(
        self,
        n_iter: int = 12,
        cov_shrinkage: CovShrinkageMode = "double",
        reference_site: str | None = None,
        eig_floor: float = 1e-5,
        tol: float = 1e-9,
        robust: bool = False,
        robust_coord_clip: float = 4.5,
        mean_shrinkage: MeanShrinkageMode = "eb",
    ) -> None:
        if cov_shrinkage not in ("double", "lw", "none"):
            raise ValueError(
                f"cov_shrinkage must be 'double', 'lw', or 'none'; got {cov_shrinkage!r}."
            )
        if mean_shrinkage not in ("eb", "none"):
            raise ValueError(f"mean_shrinkage must be 'eb' or 'none'; got {mean_shrinkage!r}.")
        self.mean_shrinkage = mean_shrinkage
        self.n_iter = max(1, int(n_iter))
        self.cov_shrinkage: CovShrinkageMode = cov_shrinkage
        self.reference_site = reference_site
        self.eig_floor = float(eig_floor)
        self.tol = max(0.0, float(tol))
        self.robust = bool(robust)
        self.robust_coord_clip = float(robust_coord_clip)

        self.target_mean_: np.ndarray | None = None
        self.target_cov_: np.ndarray | None = None
        self.global_cov_: np.ndarray | None = None
        # Empirical-Bayes terms of the site means; all None when the means are not shrunk
        self.prior_mean_ = None
        self.tau2_ = None
        self.sigma2_ = None
        self.site_means_: dict[str, np.ndarray] = {}
        self.site_covs_: dict[str, np.ndarray] = {}
        self.site_maps_: dict[str, np.ndarray] = {}
        self.site_inv_maps_: dict[str, np.ndarray] = {}
        self.site_counts_: dict[str, int] = {}
        self.site_blend_alphas_: dict[str, float] = {}
        self.barycenter_delta_: float = 0.0
        # Optional hierarchical parent levels (coarsest -> finest, strictly coarser than leaf sites)
        self.parent_means_: list[dict[str, np.ndarray]] = []
        self.parent_covs_: list[dict[str, np.ndarray]] = []
        self.parent_maps_: list[dict[str, np.ndarray]] = []
        self.parent_inv_maps_: list[dict[str, np.ndarray]] = []
        self.parent_gammas_: list[float] = []
        self.parent_mean_gammas_: list[float] = []
        # Parent batches of each site, coarsest first; absent for a map from an earlier version
        self.site_parents_ = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        z_tr: np.ndarray,
        sites_tr: np.ndarray,
        *,
        parent_levels: Sequence[np.ndarray] | None = None,
    ) -> BuresWassersteinMap:
        """Fit regularized site covariances, optional hierarchical parent priors, barycenter, and OT maps.

        Parameters
        ----------
        z_tr : ndarray of shape (n_samples, n_features)
            Standardized training residual matrix.
        sites_tr : ndarray of shape (n_samples,)
            Leaf site/batch identifiers.
        parent_levels : Sequence[ndarray], optional
            Optional strictly nested parent batch arrays ordered coarsest -> finest (e.g.,
            `[vendors_tr]` or `[vendors_tr, scanners_tr]`). When provided under
            `cov_shrinkage="double"`, small-N leaf sites borrow covariance strength from their
            parent level (gated by Empirical-Bayes Wishart relevance `gamma in [0, 1]`), and
            unseen leaf sites from a known parent receive automatic zero-shot parent maps.
        """
        uniq_sites = sorted(np.unique(sites_tr).tolist())
        if self.reference_site is not None and self.reference_site not in uniq_sites:
            raise ValueError(
                f"reference_site={self.reference_site!r} was not found in training sites {uniq_sites}."
            )

        n_tr, n_p = z_tr.shape
        # Hoist single BLAS thread context across global/site/parent covariance fits to avoid
        # repeated threadpoolctl /proc/self/maps scans per site.
        with blas_thread_limit(n_p):
            # Precompute per-site location and raw/LW covariance once (reused in hierarchical ANOVA & final blend)
            site_means: dict[str, np.ndarray] = {}
            site_raw_covs: dict[str, np.ndarray | None] = {}
            site_counts: dict[str, int] = {}
            weights: dict[str, float] = {}
            for s in uniq_sites:
                xs = z_tr[sites_tr == s]
                n_s = int(xs.shape[0])
                site_counts[s] = n_s
                weights[s] = float(n_s) / float(n_tr)
                if self.robust:
                    mu_s, cov_rob = _robust_location_and_lw_cov(
                        xs,
                        coord_clip=self.robust_coord_clip,
                        use_lw=(self.cov_shrinkage != "none"),
                        use_thread_context=False,
                    )
                    site_means[s] = mu_s
                    site_raw_covs[s] = cov_rob if n_s >= 5 else None
                else:
                    site_means[s] = np.mean(xs, axis=0)
                    if n_s >= 5:
                        if self.cov_shrinkage == "none":
                            site_raw_covs[s] = np.atleast_2d(np.cov(xs, rowvar=False)) + 1e-4 * np.eye(n_p)
                        else:
                            lw_s = LedoitWolf(store_precision=False).fit(xs)
                            site_raw_covs[s] = np.asarray(lw_s.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                    else:
                        site_raw_covs[s] = None

            # Build optional hierarchical Empirical-Bayes mean & covariance ladder (coarsest -> finest)
            parent_means_list: list[dict[str, np.ndarray]] = []
            parent_covs_list: list[dict[str, np.ndarray]] = []
            parent_gammas_list: list[float] = []
            parent_mean_gammas_list: list[float] = []
            site_to_finest_parent: dict[str, str] = {}
            grand_mean = np.zeros(n_p, dtype=np.float64)
            for s in uniq_sites:
                grand_mean += weights[s] * site_means[s]

            # Center within leaf sites so that site offsets do not inflate the pooled covariance. A site
            # with one row has no within-site information, so its row is left out.
            z_within = np.array(z_tr, dtype=np.float64, copy=True)
            has_spread = np.zeros(n_tr, dtype=bool)
            for s in uniq_sites:
                m_s = sites_tr == s
                z_within[m_s] -= site_means[s][None, :]
                has_spread[m_s] = site_counts[s] >= 2
            centered_sites = {str(s) for s in uniq_sites if site_counts[s] >= 2}
            n_within = int(np.sum(has_spread))
            within_df = n_within - len(centered_sites)
            sigma2 = np.ones(n_p, dtype=np.float64)
            if within_df < 1:
                cov_glob = np.eye(n_p, dtype=np.float64)  # the residuals have unit variance
            else:
                z_spread = z_within[has_spread] * np.sqrt(float(n_within) / float(within_df))
                sigma2 = np.mean(z_spread**2, axis=0)
                if self.robust:
                    _, cov_glob = _robust_location_and_lw_cov(
                        z_spread,
                        coord_clip=self.robust_coord_clip,
                        use_lw=True,
                        use_thread_context=False,
                    )
                    mad = 1.4826 * np.median(np.abs(z_spread), axis=0)
                    sigma2 = np.where(mad > 1e-8, mad**2, sigma2)
                else:
                    lw_glob = LedoitWolf(store_precision=False).fit(z_spread)
                    cov_glob = np.asarray(lw_glob.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                cov_glob = stabilize_pooled_cov(cov_glob, within_df)

            if parent_levels:
                prev_level_arr: np.ndarray | None = None
                prev_level_covs: dict[str, np.ndarray] = {}
                prev_level_means: dict[str, np.ndarray] = {}
                tr_glob_within = float(np.trace(cov_glob))

                for p_arr in parent_levels:
                    p_str = np.asarray(p_arr, dtype=str)
                    uniq_p = sorted(np.unique(p_str).tolist())

                    # Count centered leaf sites per parent for exact Wishart degrees of freedom
                    dof_map: dict[str, int] = {}
                    p_to_prev: dict[str, str] = {}
                    for g in uniq_p:
                        mg = p_str == g
                        leaf_in_g = {str(s) for s in np.unique(sites_tr[mg])}
                        dof_map[g] = max(1, len(leaf_in_g & centered_sites))
                        if prev_level_arr is not None:
                            p_to_prev[g] = str(prev_level_arr[mg][0])

                    # Measure Empirical-Bayes covariance relevance gamma against prior level
                    d_obs = 0.0
                    e_noise = 0.0
                    w_sum = 0.0
                    raw_covs_g: dict[str, np.ndarray] = {}
                    alphas_g: dict[str, float] = {}
                    means_g: dict[str, np.ndarray] = {}
                    priors_g: dict[str, np.ndarray] = {}

                    for g in uniq_p:
                        mg = p_str == g
                        mg_spread = mg & has_spread
                        n_g = int(np.sum(mg_spread))
                        means_g[g] = _huber_location(z_tr[mg], k=1.5) if self.robust else np.mean(z_tr[mg], axis=0)
                        prior_g = (
                            prev_level_covs[p_to_prev[g]]
                            if (prev_level_arr is not None and p_to_prev[g] in prev_level_covs)
                            else cov_glob
                        )
                        priors_g[g] = prior_g

                        if n_g >= 5:
                            eff_df = max(n_g - dof_map[g], 1)
                            sc = min(np.sqrt(float(n_g) / float(eff_df)), 2.0)
                            if self.robust:
                                _, cov_g_lw = _robust_location_and_lw_cov(
                                    z_within[mg_spread] * sc,
                                    coord_clip=self.robust_coord_clip,
                                    use_lw=True,
                                    use_thread_context=False,
                                )
                            else:
                                lw_g = LedoitWolf(store_precision=False).fit(z_within[mg_spread] * sc)
                                cov_g_lw = np.asarray(lw_g.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                            raw_covs_g[g] = cov_g_lw
                            alphas_g[g] = (
                                min(1.0, float(n_g) / float(max(2 * n_p, 12)))
                                if self.cov_shrinkage == "double"
                                else 1.0
                            )
                            tr_p = float(np.trace(prior_g))
                            frob2_p = float(np.sum(prior_g * prior_g))
                            s_g_emp = np.atleast_2d(
                                np.cov(z_within[mg_spread] * min(np.sqrt(float(n_g - 1) / float(eff_df)), 2.0), rowvar=False)
                            )
                            diff = s_g_emp - prior_g
                            w_g = float(n_g) / float(n_tr)
                            d_obs += w_g * float(np.sum(diff * diff))
                            e_noise += (
                                w_g
                                * max(1.0 - w_g, 0.1)
                                * (tr_p * tr_p + frob2_p)
                                / float(eff_df)
                            )
                            w_sum += w_g
                        else:
                            raw_covs_g[g] = prior_g.copy()
                            alphas_g[g] = 0.0

                    # Also compute within-parent child-site dispersion (nested ANOVA floor):
                    # prevents random groupings of heterogeneous sites from looking like shared vendor structure
                    e_site_var = 0.0
                    for g in uniq_p:
                        mg = p_str == g
                        sub_sites = [
                            str(s)
                            for s in np.unique(sites_tr[mg])
                            if int(np.sum(sites_tr == s)) >= 5
                        ]
                        if len(sub_sites) >= 2:
                            n_sub_tot = sum(int(np.sum(sites_tr == s)) for s in sub_sites)
                            d_in_g = 0.0
                            for s in sub_sites:
                                cov_sub = site_raw_covs[s]
                                if cov_sub is None:
                                    xs_sub = z_within[sites_tr == s]
                                    lw_sub = LedoitWolf(store_precision=False).fit(xs_sub)
                                    cov_sub = np.asarray(lw_sub.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                                diff_sub = cov_sub - raw_covs_g[g]
                                d_in_g += (float(site_counts[s]) / float(n_sub_tot)) * float(
                                    np.sum(diff_sub * diff_sub)
                                )
                            w_g = float(np.sum(mg)) / float(n_tr)
                            # Expected squared distance of average of K_g independent sites around grand mean
                            e_site_var += w_g * (d_in_g / float(len(sub_sites) - 1))

                    e_floor = max(e_noise, e_site_var)
                    gamma_lvl = (
                        float(np.clip((d_obs - e_floor) / (d_obs + 1e-12), 0.0, 1.0))
                        if (w_sum > 0.0 and d_obs > 1e-12)
                        else 0.0
                    )
                    covs_g: dict[str, np.ndarray] = {}
                    for g in uniq_p:
                        eff_w = gamma_lvl * alphas_g[g]
                        covs_g[g] = eff_w * raw_covs_g[g] + (1.0 - eff_w) * priors_g[g]

                    # Empirical-Bayes nested-ANOVA BLUP shrinkage for parent means:
                    # prevents 1-scanner parents or weak-parent hierarchies from exporting leaf-scanner
                    # mean offsets zero-shot to unseen scanners.
                    child_sites_g: dict[str, list[str]] = {}
                    prior_means_g: dict[str, np.ndarray] = {}
                    ss_within_mean = 0.0
                    df_within_mean = 0
                    for g in uniq_p:
                        mg = p_str == g
                        kids = sorted({str(s) for s in np.unique(sites_tr[mg])})
                        child_sites_g[g] = kids
                        prior_means_g[g] = (
                            prev_level_means[p_to_prev[g]]
                            if (prev_level_arr is not None and p_to_prev[g] in prev_level_means)
                            else grand_mean
                        )
                        if len(kids) >= 2:
                            k_mean = np.mean(np.stack([site_means[s] for s in kids], axis=0), axis=0)
                            for s in kids:
                                diff_m = site_means[s] - k_mean
                                ss_within_mean += float(np.sum(diff_m * diff_m))
                            df_within_mean += len(kids) - 1

                    sigma2_within_site = (
                        ss_within_mean / float(df_within_mean) if df_within_mean > 0 else 0.0
                    )
                    d_between_mean = 0.0
                    e_mean_noise = 0.0
                    for g in uniq_p:
                        mg = p_str == g
                        n_g = max(int(np.sum(mg)), 1)
                        w_g = float(n_g) / float(n_tr)
                        k_g = max(len(child_sites_g[g]), 1)
                        diff_g = means_g[g] - prior_means_g[g]
                        d_between_mean += w_g * float(np.sum(diff_g * diff_g))
                        # sigma2_within_site already includes finite-sample site-mean variance;
                        # take max() with sampling floor rather than summing to avoid double-counting.
                        var_g = max(sigma2_within_site / float(k_g), tr_glob_within / float(n_g))
                        e_mean_noise += w_g * max(1.0 - w_g, 0.1) * var_g

                    tau2_parent_mean = max(0.0, d_between_mean - e_mean_noise)
                    gamma_mean_lvl = (
                        float(np.clip(tau2_parent_mean / (d_between_mean + 1e-12), 0.0, 1.0))
                        if d_between_mean > 1e-12
                        else 0.0
                    )
                    shrunk_means_g: dict[str, np.ndarray] = {}
                    for g in uniq_p:
                        mg = p_str == g
                        n_g = max(int(np.sum(mg)), 1)
                        k_g = max(len(child_sites_g[g]), 1)
                        if df_within_mean > 0:
                            var_g = max(sigma2_within_site / float(k_g), tr_glob_within / float(n_g))
                            blup_w = (
                                tau2_parent_mean / (tau2_parent_mean + var_g)
                                if (tau2_parent_mean + var_g) > 1e-12
                                else 0.0
                            )
                        else:
                            # No parent has >= 2 child sites to separate parent vs site variance: conservative shrinkage
                            blup_w = gamma_mean_lvl * (float(k_g) / float(k_g + 1))
                        shrunk_means_g[g] = blup_w * means_g[g] + (1.0 - blup_w) * prior_means_g[g]

                    parent_means_list.append(shrunk_means_g)
                    parent_covs_list.append(covs_g)
                    parent_gammas_list.append(gamma_lvl)
                    parent_mean_gammas_list.append(gamma_mean_lvl)
                    prev_level_arr = p_str
                    prev_level_covs = covs_g
                    prev_level_means = shrunk_means_g

                assert prev_level_arr is not None
                for s in uniq_sites:
                    ms = sites_tr == s
                    site_to_finest_parent[s] = str(prev_level_arr[ms][0])

            prior_mean: np.ndarray | None = None
            tau2: np.ndarray | None = None
            shrunk_means = dict(site_means)
            if self.mean_shrinkage == "eb" and within_df >= _MIN_WITHIN_DF:
                tau2 = estimate_between_site_variance(
                    site_means, site_counts, sigma2, site_to_finest_parent or None
                )
            if tau2 is not None:
                prior_mean = grand_mean.copy()
                for s in uniq_sites:
                    if s != self.reference_site:
                        prior = (
                            parent_means_list[-1][site_to_finest_parent[s]]
                            if site_to_finest_parent
                            else prior_mean
                        )
                        shrunk_means[s] = shrink_site_mean(
                            site_means[s], site_counts[s], prior, tau2, sigma2
                        )

            site_covs: dict[str, np.ndarray] = {}
            site_alphas: dict[str, float] = {}

            for s in uniq_sites:
                n_s = site_counts[s]
                prior_s = (
                    parent_covs_list[-1][site_to_finest_parent[s]]
                    if (parent_covs_list and s in site_to_finest_parent)
                    else cov_glob
                )
                cov_raw = site_raw_covs[s]
                if cov_raw is not None:
                    if self.cov_shrinkage in ("none", "lw"):
                        site_covs[s] = cov_raw
                        site_alphas[s] = 1.0
                    else:
                        alpha = min(1.0, float(n_s) / float(max(2 * n_p, 12)))
                        site_covs[s] = alpha * cov_raw + (1.0 - alpha) * prior_s
                        site_alphas[s] = alpha
                else:
                    site_covs[s] = prior_s.copy()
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
            parent_maps_list: list[dict[str, np.ndarray]] = []
            parent_inv_maps_list: list[dict[str, np.ndarray]] = []
            for s in uniq_sites:
                if self.reference_site is not None and s == self.reference_site:
                    a_s = np.eye(n_p, dtype=np.float64)
                    a_inv = np.eye(n_p, dtype=np.float64)
                else:
                    a_s, a_inv = _monge_brenier_pair(site_covs[s], target_cov, floor=self.eig_floor)
                site_maps[s] = a_s
                site_inv_maps[s] = a_inv

            for covs_g in parent_covs_list:
                pmaps: dict[str, np.ndarray] = {}
                pinvs: dict[str, np.ndarray] = {}
                for g, cov_g in covs_g.items():
                    a_g, a_g_inv = _monge_brenier_pair(cov_g, target_cov, floor=self.eig_floor)
                    pmaps[g] = a_g
                    pinvs[g] = a_g_inv
                parent_maps_list.append(pmaps)
                parent_inv_maps_list.append(pinvs)

        self.target_mean_ = np.asarray(target_mean, dtype=np.float64)
        self.target_cov_ = np.asarray(target_cov, dtype=np.float64)
        self.global_cov_ = cov_glob
        self.prior_mean_ = prior_mean
        self.tau2_ = tau2
        self.sigma2_ = sigma2 if tau2 is not None else None
        self.site_means_ = shrunk_means
        self.site_covs_ = site_covs
        self.site_maps_ = site_maps
        self.site_inv_maps_ = site_inv_maps
        self.site_counts_ = site_counts
        self.site_blend_alphas_ = site_alphas
        self.barycenter_delta_ = bary_delta
        self.parent_means_ = parent_means_list
        self.parent_covs_ = parent_covs_list
        self.parent_maps_ = parent_maps_list
        self.parent_inv_maps_ = parent_inv_maps_list
        self.parent_gammas_ = parent_gammas_list
        self.parent_mean_gammas_ = parent_mean_gammas_list
        self.site_parents_ = {
            s: [str(level[sites_tr == s][0]) for level in parent_levels or ()]
            for s in (uniq_sites if parent_levels else ())
        }
        self.is_fitted_ = True
        return self

    def adapt_site(
        self,
        z_cal: np.ndarray,
        site_name: str,
        *,
        parent_keys: Sequence[str | None] | None = None,
        overwrite: bool = False,
    ) -> BuresWassersteinMap:
        """Register a closed-form Monge-Brenier map for an unseen site using frozen target & prior cov.

        When `parent_keys` (ordered coarsest -> finest) matches a known hierarchical parent,
        blends the calibration covariance toward the parent covariance prior instead of global.
        """
        if (
            not self.is_fitted_
            or self.target_mean_ is None
            or self.target_cov_ is None
            or self.global_cov_ is None
        ):
            raise RuntimeError("BuresWassersteinMap must be fitted before adapt_site().")
        s_key = str(site_name)
        if s_key in self.site_maps_ and not overwrite:
            raise ValueError(
                f"Site {s_key!r} is already registered; pass overwrite=True to replace its map."
            )
        z_arr = np.asarray(z_cal, dtype=np.float64)
        n_p = int(self.target_mean_.shape[0])
        if z_arr.ndim != 2 or z_arr.shape[1] != n_p:
            raise ValueError(f"Expected 2D array with {n_p} features; got shape {z_arr.shape}.")
        n_s = int(z_arr.shape[0])
        if n_s == 0:
            raise ValueError(f"Calibration batch for site {s_key!r} must contain at least one sample.")

        # Resolve hierarchical parent prior covariance if available (finest matching parent -> global)
        prior_cov = self.global_cov_
        # In a nested model tau2 is the variance within a parent, so it needs a known parent
        prior_mean = None if self.parent_covs_ else self.prior_mean_
        if parent_keys is not None and self.parent_covs_:
            for ell in range(min(len(parent_keys), len(self.parent_covs_)) - 1, -1, -1):
                pkey = parent_keys[ell]
                if pkey is not None and str(pkey) in self.parent_covs_[ell]:
                    prior_cov = self.parent_covs_[ell][str(pkey)]
                    if ell == len(self.parent_covs_) - 1:
                        prior_mean = self.parent_means_[ell][str(pkey)]
                    break

        with blas_thread_limit(n_p):
            if self.robust:
                mu_s, cov_rob = _robust_location_and_lw_cov(
                    z_arr,
                    coord_clip=self.robust_coord_clip,
                    use_lw=(self.cov_shrinkage != "none"),
                    use_thread_context=False,
                )
                if n_s >= 5:
                    if self.cov_shrinkage in ("none", "lw"):
                        cov_s = cov_rob
                        alpha = 1.0
                    else:
                        alpha = min(1.0, float(n_s) / float(max(2 * n_p, 12)))
                        cov_s = alpha * cov_rob + (1.0 - alpha) * prior_cov
                else:
                    cov_s = prior_cov.copy()
                    alpha = 0.0
            else:
                mu_s = np.mean(z_arr, axis=0)
                if n_s >= 5:
                    if self.cov_shrinkage == "none":
                        cov_s = np.atleast_2d(np.cov(z_arr, rowvar=False)) + 1e-4 * np.eye(n_p)
                        alpha = 1.0
                    else:
                        lw = LedoitWolf(store_precision=False).fit(z_arr)
                        cov_lw = np.asarray(lw.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                        if self.cov_shrinkage == "lw":
                            cov_s = cov_lw
                            alpha = 1.0
                        else:
                            alpha = min(1.0, float(n_s) / float(max(2 * n_p, 12)))
                            cov_s = alpha * cov_lw + (1.0 - alpha) * prior_cov
                else:
                    cov_s = prior_cov.copy()
                    alpha = 0.0

            a_s, a_inv = _monge_brenier_pair(cov_s, self.target_cov_, floor=self.eig_floor)

        if (
            prior_mean is not None
            and self.tau2_ is not None
            and self.sigma2_ is not None
            and s_key != self.reference_site
        ):
            mu_s = shrink_site_mean(mu_s, n_s, prior_mean, self.tau2_, self.sigma2_)
        self.site_means_[s_key] = mu_s
        self.site_covs_[s_key] = cov_s
        self.site_maps_[s_key] = a_s
        self.site_inv_maps_[s_key] = a_inv
        self.site_counts_[s_key] = n_s
        self.site_blend_alphas_[s_key] = alpha
        if parent_keys is not None and self.parent_covs_:
            self.site_parents_ = {**self.site_parents_, s_key: [str(k) for k in parent_keys]}
        return self

    def for_site(self, site: str) -> BuresWassersteinMap:
        """Return a copy with the statistics of one site and of its parent batches."""
        if self.parent_maps_ and site not in self.site_parents_:
            raise ValueError(
                "An earlier version of toho fitted this model, so it does not record the parent batches "
                "of each site. Refit the model."
            )
        out = copy.deepcopy(self)
        parents = self.site_parents_.get(site, [])
        out.site_parents_ = {site: parents} if parents else {}
        for name in _SITE_ATTRIBUTES:
            setattr(out, name, {s: v for s, v in getattr(out, name).items() if s == site})
        for name in _PARENT_ATTRIBUTES:
            levels = getattr(out, name)
            setattr(
                out,
                name,
                [{g: v for g, v in level.items() if g == p} for level, p in zip(levels, parents, strict=True)],
            )
        if out.reference_site != site:
            out.reference_site = None
        # With 3 sites, the exact variances and the pooled mean give the means of the two other sites
        out.prior_mean_ = out.tau2_ = out.sigma2_ = None
        return out

    def transform(
        self,
        z: np.ndarray,
        sites: np.ndarray,
        *,
        parent_levels: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Apply Monge-Brenier affine transport to seen sites, with optional zero-shot parent fallback."""
        if not self.is_fitted_ or self.target_mean_ is None:
            raise RuntimeError("BuresWassersteinMap must be fitted before transform().")
        out = np.array(z, dtype=np.float64, copy=True)
        mapped = np.zeros(len(sites), dtype=bool)
        for s, a_s in self.site_maps_.items():
            mask = sites == s
            if np.any(mask):
                out[mask] = self.target_mean_ + (z[mask] - self.site_means_[s]) @ a_s.T
                mapped[mask] = True

        if parent_levels and self.parent_maps_ and not np.all(mapped):
            for ell in range(min(len(parent_levels), len(self.parent_maps_)) - 1, -1, -1):
                p_arr = np.asarray(parent_levels[ell], dtype=str)
                pmaps = self.parent_maps_[ell]
                pmeans = self.parent_means_[ell]
                for g, a_g in pmaps.items():
                    mask = (~mapped) & (p_arr == g)
                    if np.any(mask):
                        out[mask] = self.target_mean_ + (z[mask] - pmeans[g]) @ a_g.T
                        mapped[mask] = True
                if np.all(mapped):
                    break
        return out

    def inverse_transform(
        self,
        z_harm: np.ndarray,
        sites: np.ndarray,
        *,
        parent_levels: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Exact analytical inverse of `transform()` for seen sites and parent-fallback rows."""
        if not self.is_fitted_ or self.target_mean_ is None:
            raise RuntimeError("BuresWassersteinMap must be fitted before inverse_transform().")
        out = np.array(z_harm, dtype=np.float64, copy=True)
        mapped = np.zeros(len(sites), dtype=bool)
        for s, a_inv in self.site_inv_maps_.items():
            mask = sites == s
            if np.any(mask):
                out[mask] = self.site_means_[s] + (z_harm[mask] - self.target_mean_) @ a_inv.T
                mapped[mask] = True

        if parent_levels and self.parent_inv_maps_ and not np.all(mapped):
            for ell in range(min(len(parent_levels), len(self.parent_inv_maps_)) - 1, -1, -1):
                p_arr = np.asarray(parent_levels[ell], dtype=str)
                pinvs = self.parent_inv_maps_[ell]
                pmeans = self.parent_means_[ell]
                for g, a_inv in pinvs.items():
                    mask = (~mapped) & (p_arr == g)
                    if np.any(mask):
                        out[mask] = pmeans[g] + (z_harm[mask] - self.target_mean_) @ a_inv.T
                        mapped[mask] = True
                if np.all(mapped):
                    break
        return out

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted BW-OT map (including optional hierarchical parent levels) into JSON + arrays."""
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
            "robust": self.robust,
            "robust_coord_clip": self.robust_coord_clip,
            "mean_shrinkage": self.mean_shrinkage,
            "barycenter_delta": self.barycenter_delta_,
            "site_names": site_names,
            "site_counts": {s: self.site_counts_[s] for s in site_names},
            "site_blend_alphas": {s: self.site_blend_alphas_[s] for s in site_names},
            "n_parent_levels": len(self.parent_maps_),
            "parent_gammas": [float(g) for g in self.parent_gammas_],
            "parent_mean_gammas": [float(g) for g in self.parent_mean_gammas_],
            "parent_names": [sorted(pm.keys()) for pm in self.parent_maps_],
            "site_parents": self.site_parents_,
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
        if self.tau2_ is not None and self.sigma2_ is not None and self.prior_mean_ is not None:
            arrays["bw_prior_mean"] = self.prior_mean_
            arrays["bw_tau2"] = self.tau2_
            arrays["bw_sigma2"] = self.sigma2_
        for ell in range(len(self.parent_maps_)):
            pnames = meta["parent_names"][ell]
            if pnames:
                arrays[f"bw_p{ell}_means"] = np.stack([self.parent_means_[ell][g] for g in pnames], axis=0)
                arrays[f"bw_p{ell}_covs"] = np.stack([self.parent_covs_[ell][g] for g in pnames], axis=0)
                arrays[f"bw_p{ell}_maps"] = np.stack([self.parent_maps_[ell][g] for g in pnames], axis=0)
                arrays[f"bw_p{ell}_inv_maps"] = np.stack(
                    [self.parent_inv_maps_[ell][g] for g in pnames], axis=0
                )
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
            robust=bool(meta.get("robust", False)),
            robust_coord_clip=float(meta.get("robust_coord_clip", 4.5)),
            mean_shrinkage=meta.get("mean_shrinkage", "none"),
        )
        if "bw_tau2" in arrays:
            obj.prior_mean_ = np.asarray(arrays["bw_prior_mean"], dtype=np.float64)
            obj.tau2_ = np.asarray(arrays["bw_tau2"], dtype=np.float64)
            obj.sigma2_ = np.asarray(arrays["bw_sigma2"], dtype=np.float64)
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

        obj.site_parents_ = {str(k): list(v) for k, v in meta.get("site_parents", {}).items()}
        n_pl = int(meta.get("n_parent_levels", 0))
        obj.parent_gammas_ = [float(g) for g in meta.get("parent_gammas", [])]
        obj.parent_mean_gammas_ = [float(g) for g in meta.get("parent_mean_gammas", [])]
        p_names_all = meta.get("parent_names", [])
        obj.parent_means_ = []
        obj.parent_covs_ = []
        obj.parent_maps_ = []
        obj.parent_inv_maps_ = []
        for ell in range(n_pl):
            pnames = list(p_names_all[ell])
            if pnames:
                pm = np.asarray(arrays[f"bw_p{ell}_means"], dtype=np.float64)
                pc = np.asarray(arrays[f"bw_p{ell}_covs"], dtype=np.float64)
                pa = np.asarray(arrays[f"bw_p{ell}_maps"], dtype=np.float64)
                pi = np.asarray(arrays[f"bw_p{ell}_inv_maps"], dtype=np.float64)
                obj.parent_means_.append({g: pm[i] for i, g in enumerate(pnames)})
                obj.parent_covs_.append({g: pc[i] for i, g in enumerate(pnames)})
                obj.parent_maps_.append({g: pa[i] for i, g in enumerate(pnames)})
                obj.parent_inv_maps_.append({g: pi[i] for i, g in enumerate(pnames)})
            else:
                obj.parent_means_.append({})
                obj.parent_covs_.append({})
                obj.parent_maps_.append({})
                obj.parent_inv_maps_.append({})
        obj.is_fitted_ = True
        return obj
