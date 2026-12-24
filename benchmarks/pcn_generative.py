"""PCNtoolkit-inspired Hierarchical Bayesian Regression (HBR) + SHASH generative stress-test simulator.

Generates multi-site observations from an independent probabilistic family (Jones & Pewsey SHASHb
warped likelihoods, B-spline biological mean/variance/skewness trajectories, block-correlated
latent Gaussian copula centiles, hierarchical site random effects including optional site x age
random slopes, and sparse clinical extreme-tail deviations) to avoid the 'inverse crime' when
benchmarking `toho`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.special import kv

AgeOverlapMode = Literal["full", "partial", "disjoint"]


def _shash_p(q: np.ndarray | float) -> np.ndarray:
    """Auxiliary Bessel moment factor P_q from Jones & Pewsey (2009) for SHASH distributions."""
    q_arr = np.asarray(q, dtype=np.float64)
    pref = float(np.exp(0.25) / np.sqrt(8.0 * np.pi))
    k_plus = np.asarray(kv((q_arr + 1.0) / 2.0, 0.25), dtype=np.float64)
    k_minus = np.asarray(kv((q_arr - 1.0) / 2.0, 0.25), dtype=np.float64)
    return np.asarray(pref * (k_plus + k_minus), dtype=np.float64)


def shash_b_moments(eps: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical `(mean, std)` of unstandardized SHASHo(eps, delta) matching PCNtoolkit SHASHb."""
    delta_safe = np.maximum(np.asarray(delta, dtype=np.float64), 0.35)
    eps_arr = np.asarray(eps, dtype=np.float64)
    mean = np.sinh(eps_arr / delta_safe) * _shash_p(1.0 / delta_safe)
    second = 0.5 * (np.cosh(2.0 * eps_arr / delta_safe) * _shash_p(2.0 / delta_safe) - 1.0)
    var = np.maximum(second - mean**2, 1e-8)
    return (mean, np.sqrt(var))


def shash_b_warp(z: np.ndarray, eps: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Map standard-normal latent centiles `z` to zero-mean, unit-variance SHASHb(eps, delta)."""
    delta_safe = np.maximum(np.asarray(delta, dtype=np.float64), 0.35)
    eps_arr = np.asarray(eps, dtype=np.float64)
    w = np.sinh((np.arcsinh(z) + eps_arr) / delta_safe)
    mean, sd = shash_b_moments(eps_arr, delta_safe)
    return np.asarray((w - mean) / sd, dtype=np.float64)


def shash_b_unwarp(y_std: np.ndarray, eps: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Exact analytical inverse of `shash_b_warp`: map standardized SHASHb values back to latent Z."""
    delta_safe = np.maximum(np.asarray(delta, dtype=np.float64), 0.35)
    eps_arr = np.asarray(eps, dtype=np.float64)
    mean, sd = shash_b_moments(eps_arr, delta_safe)
    w = y_std * sd + mean
    return np.asarray(np.sinh(delta_safe * np.arcsinh(w) - eps_arr), dtype=np.float64)


def _block_correlation_matrix(
    n_features: int,
    *,
    n_blocks: int = 4,
    within_corr: float = 0.45,
) -> np.ndarray:
    """Construct an SPD block-structured biological correlation matrix (mimicking ROI networks)."""
    corr = np.eye(n_features, dtype=np.float64)
    block_size = max(1, n_features // max(1, n_blocks))
    for b in range(n_blocks):
        lo = b * block_size
        hi = n_features if b == n_blocks - 1 else min(n_features, (b + 1) * block_size)
        if hi > lo:
            sub = np.full((hi - lo, hi - lo), within_corr, dtype=np.float64)
            np.fill_diagonal(sub, 1.0)
            corr[lo:hi, lo:hi] = sub
    return corr


def _unit_row_spd_rotation(
    rng: np.random.Generator,
    n_features: int,
    strength: float,
) -> np.ndarray:
    """Generate a cross-feature correlation distortion matrix whose rows have unit L2 norm."""
    if strength <= 0.0:
        return np.eye(n_features, dtype=np.float64)
    mat = rng.normal(0.0, 1.0, size=(n_features, n_features)) / np.sqrt(n_features)
    spd = np.eye(n_features, dtype=np.float64) + strength * (mat @ mat.T)
    norms = np.linalg.norm(spd, axis=1, keepdims=True)
    return np.asarray(spd / np.maximum(norms, 1e-8), dtype=np.float64)


@dataclass(frozen=True)
class PCNHBRConfig:
    """Configuration for a PCNtoolkit-style HBR-SHASH synthetic multi-site cohort."""

    name: str
    n_sites: int = 5
    n_features: int = 16
    n_train_per_site: int = 60
    n_test_per_site: int = 50
    # Biological latent copula structure
    n_blocks: int = 4
    within_block_corr: float = 0.45
    # Biological non-Gaussianity (SHASHb)
    bio_eps_scale: float = 0.30
    bio_delta_base: float = 0.90
    # Hierarchical site random-effect hyperprior SDs
    tau_mu: float = 1.40
    tau_log_sigma: float = 0.25
    tau_cov_rot: float = 0.40
    tau_slope: float = 0.0  # >0 violates shared-slope assumption (site x age random slopes)
    tau_eps: float = 0.35  # site-varying SHASH skewness
    tau_log_delta: float = 0.15  # site-varying SHASH tail weight
    # Demographic overlap regime across sites
    age_overlap: AgeOverlapMode = "partial"
    # Clinical extreme-tail deviations injected into test set
    patient_frac: float = 0.0
    outlier_feature_frac: float = 0.20
    outlier_z_shift: float = -3.0
    seed: int = 2026


@dataclass(frozen=True)
class PCNHBRCohort:
    """Generated HBR-SHASH cohort with exact biological ground truth and latent normative centiles."""

    config: PCNHBRConfig
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    x_true_train: np.ndarray
    x_true_test: np.ndarray
    z_latent_train: np.ndarray
    z_latent_test: np.ndarray
    bio_corr: np.ndarray
    is_patient_test: np.ndarray
    outlier_mask_test: np.ndarray
    mahalanobis_true_test: np.ndarray
    feature_cols: list[str]
    site_col: str = "site_id"
    covar_cols: list[str] = field(default_factory=lambda: ["age", "sex"])
    spline_cols: list[str] = field(default_factory=lambda: ["age"])
    metadata: dict[str, Any] = field(default_factory=dict)


def _site_age_range(s_idx: int, n_sites: int, mode: AgeOverlapMode) -> tuple[float, float]:
    """Return `(age_lo, age_hi)` for site `s_idx` under full, partial, or disjoint overlap."""
    if mode == "full" or n_sites <= 1:
        return (12.0, 82.0)
    if mode == "disjoint":
        edges = np.linspace(8.0, 84.0, n_sites + 1)
        return (float(edges[s_idx]), float(edges[s_idx + 1] - 0.5))
    # Partial overlap: staggered 38-year windows spanning 10..84
    starts = np.linspace(10.0, 46.0, n_sites)
    return (float(starts[s_idx]), float(starts[s_idx] + 38.0))


def generate_pcn_hbr_cohort(cfg: PCNHBRConfig) -> PCNHBRCohort:
    """Sample a multi-site cohort from a PCNtoolkit-style HBR-SHASH generative process."""
    rng = np.random.default_rng(cfg.seed)
    fcols = [f"idp_{j}" for j in range(cfg.n_features)]
    p = cfg.n_features

    # Correlated biological latent Gaussian copula
    bio_corr = _block_correlation_matrix(p, n_blocks=cfg.n_blocks, within_corr=cfg.within_block_corr)
    bio_chol = np.linalg.cholesky(bio_corr)
    bio_prec = np.linalg.inv(bio_corr)

    # Smooth nonlinear lifespan biological mean, log-scale, and skewness curves
    w_age1 = rng.normal(0.0, 0.70, size=p)
    w_age2 = rng.normal(0.0, 0.45, size=p)
    w_age3 = rng.normal(0.0, 0.20, size=p)
    w_sex = rng.normal(0.0, 0.60, size=p)

    s_age = rng.uniform(0.10, 0.28, size=p)
    s_age2 = rng.uniform(0.04, 0.14, size=p)
    s_sex = rng.uniform(0.10, 0.25, size=p) * rng.choice([-1.0, 1.0], size=p)

    eps_bio_base = rng.normal(0.0, cfg.bio_eps_scale, size=p)
    eps_bio_age = rng.normal(0.0, 0.12 * (1.0 if cfg.bio_eps_scale > 0 else 0.0), size=p)
    delta_bio_base = np.full(p, cfg.bio_delta_base, dtype=np.float64)

    tr_frames: list[pd.DataFrame] = []
    te_frames: list[pd.DataFrame] = []
    x_true_tr_parts: list[np.ndarray] = []
    x_true_te_parts: list[np.ndarray] = []
    z_tr_parts: list[np.ndarray] = []
    z_te_parts: list[np.ndarray] = []
    is_pat_te_parts: list[np.ndarray] = []
    out_mask_te_parts: list[np.ndarray] = []

    for s_idx in range(cfg.n_sites):
        n_tr = cfg.n_train_per_site
        n_te = cfg.n_test_per_site
        n_tot = n_tr + n_te

        # Hierarchical site draws from HBR hyperpriors
        mu_s = rng.normal(0.0, cfg.tau_mu, size=p)
        log_sigma_s = rng.normal(0.0, cfg.tau_log_sigma, size=p)
        sigma_s = np.exp(log_sigma_s)
        beta_slope_s = rng.normal(0.0, cfg.tau_slope, size=p)
        eps_s = rng.normal(0.0, cfg.tau_eps, size=p)
        delta_mult_s = np.exp(rng.normal(0.0, cfg.tau_log_delta, size=p))
        rot_s = _unit_row_spd_rotation(rng, p, cfg.tau_cov_rot)

        age_lo, age_hi = _site_age_range(s_idx, cfg.n_sites, cfg.age_overlap)
        age = rng.uniform(age_lo, age_hi, size=n_tot)
        age_z = (age - 47.0) / 19.0
        p_female = float(np.clip(0.5 + 0.12 * ((s_idx % 3) - 1), 0.3, 0.7))
        sex = rng.choice(["F", "M"], size=n_tot, p=[p_female, 1.0 - p_female])
        sex_num = (sex == "M").astype(np.float64)

        # Draw correlated latent normative centiles Z ~ N(0, R_bio)
        z_lat = rng.normal(0.0, 1.0, size=(n_tot, p)) @ bio_chol.T

        # Inject sparse clinical extreme-tail anomalies strictly into test patients
        is_pat_te = np.zeros(n_te, dtype=bool)
        out_mask_te = np.zeros((n_te, p), dtype=bool)
        if cfg.patient_frac > 0.0:
            n_pat = max(1, int(round(n_te * cfg.patient_frac)))
            is_pat_te[:n_pat] = True
            rng.shuffle(is_pat_te)
            n_dev_feat = max(1, int(round(p * cfg.outlier_feature_frac)))
            for idx_te in np.where(is_pat_te)[0]:
                chosen = rng.choice(p, size=n_dev_feat, replace=False)
                out_mask_te[idx_te, chosen] = True
                shifts = rng.uniform(cfg.outlier_z_shift - 0.5, cfg.outlier_z_shift + 0.5, size=n_dev_feat)
                z_lat[n_tr + idx_te, chosen] += shifts

        # Biological population mean, scale, and SHASHb parameters
        mu_bio = (
            age_z[:, None] * w_age1
            + (age_z**2 - 0.8)[:, None] * w_age2
            + (age_z**3)[:, None] * w_age3
            + sex_num[:, None] * w_sex
        )
        sigma_bio = np.exp(
            age_z[:, None] * s_age + (age_z**2 - 0.8)[:, None] * s_age2 + (sex_num - 0.5)[:, None] * s_sex
        )
        eps_bio = eps_bio_base[None, :] + age_z[:, None] * eps_bio_age[None, :]
        delta_bio = np.broadcast_to(delta_bio_base[None, :], (n_tot, p))

        # Ground-truth biological observation (no site distortions)
        w_true = shash_b_warp(z_lat, eps_bio, delta_bio)
        x_true = mu_bio + sigma_bio * w_true

        # Observed site-distorted data under HBR-SHASH
        z_site = z_lat @ rot_s.T
        eps_obs = eps_bio + eps_s[None, :]
        delta_obs = np.clip(delta_bio * delta_mult_s[None, :], 0.45, 2.2)
        w_obs = shash_b_warp(z_site, eps_obs, delta_obs)
        x_obs = (
            mu_bio
            + mu_s[None, :]
            + age_z[:, None] * beta_slope_s[None, :]
            + (sigma_bio * sigma_s[None, :]) * w_obs
        )

        df_s = pd.DataFrame(x_obs, columns=fcols)
        df_s["site_id"] = f"Site_{s_idx}"
        df_s["age"] = age
        df_s["sex"] = sex

        tr_frames.append(df_s.iloc[:n_tr])
        te_frames.append(df_s.iloc[n_tr:])
        x_true_tr_parts.append(x_true[:n_tr])
        x_true_te_parts.append(x_true[n_tr:])
        z_tr_parts.append(z_lat[:n_tr])
        z_te_parts.append(z_lat[n_tr:])
        is_pat_te_parts.append(is_pat_te)
        out_mask_te_parts.append(out_mask_te)

    z_te_all = np.vstack(z_te_parts)
    # Exact multivariate latent Mahalanobis distance for every test scan
    maha_true = np.sqrt(np.einsum("ij,jk,ik->i", z_te_all, bio_prec, z_te_all))

    return PCNHBRCohort(
        config=cfg,
        train_df=pd.concat(tr_frames, ignore_index=True),
        test_df=pd.concat(te_frames, ignore_index=True),
        x_true_train=np.vstack(x_true_tr_parts),
        x_true_test=np.vstack(x_true_te_parts),
        z_latent_train=np.vstack(z_tr_parts),
        z_latent_test=z_te_all,
        bio_corr=bio_corr,
        is_patient_test=np.concatenate(is_pat_te_parts),
        outlier_mask_test=np.vstack(out_mask_te_parts),
        mahalanobis_true_test=maha_true,
        feature_cols=fcols,
        metadata={"age_overlap": cfg.age_overlap, "tau_slope": cfg.tau_slope},
    )
