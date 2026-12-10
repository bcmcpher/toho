"""Unified, composable synthetic cohort simulator for testing and stress-testing `toho`.

Provides a single user-friendly entry point (`simulate_cohort`) backed by `SimulationSpec` and
14 curated presets spanning cross-sectional, PCNtoolkit-style HBR-SHASH, BARTharm tree/IQM drift,
covariate-varying covariance, constrained non-negative/bounded/zero-inflated domains, and crossed,
nested, or irregular/upgraded longitudinal study designs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.special import kv

StudyDesign = Literal[
    "cross_sectional",
    "longitudinal_crossed",
    "longitudinal_nested",
    "longitudinal_upgrades",
]
AgeOverlapMode = Literal["full", "partial", "disjoint"]
DiagnosisMode = Literal["none", "binary", "multiclass"]
DomainMode = Literal["continuous", "positive", "bounded", "zero_inflated", "mixed_constrained"]


def _shash_p(q: np.ndarray | float) -> np.ndarray:
    """Auxiliary Bessel moment factor P_q from Jones & Pewsey (2009) for SHASH distributions."""
    q_arr = np.asarray(q, dtype=np.float64)
    pref = float(np.exp(0.25) / np.sqrt(8.0 * np.pi))
    k_plus = np.asarray(kv((q_arr + 1.0) / 2.0, 0.25), dtype=np.float64)
    k_minus = np.asarray(kv((q_arr - 1.0) / 2.0, 0.25), dtype=np.float64)
    return np.asarray(pref * (k_plus + k_minus), dtype=np.float64)


def shash_b_moments(eps: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact analytical `(mean, std)` of unstandardized SHASHo(eps, delta)."""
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
    between_corr: float = 0.0,
) -> np.ndarray:
    """Construct an SPD block-structured correlation matrix mimicking ROI/gene networks."""
    corr = np.full((n_features, n_features), float(between_corr), dtype=np.float64)
    block_size = max(1, n_features // max(1, n_blocks))
    for b in range(n_blocks):
        lo = b * block_size
        hi = n_features if b == n_blocks - 1 else min(n_features, (b + 1) * block_size)
        if hi > lo:
            corr[lo:hi, lo:hi] = float(within_corr)
    np.fill_diagonal(corr, 1.0)
    return corr


def _unit_row_spd_rotation(
    rng: np.random.Generator,
    n_features: int,
    strength: float,
) -> np.ndarray:
    """Generate a cross-feature SPD correlation distortion matrix with unit L2 row norms."""
    if strength <= 0.0:
        return np.eye(n_features, dtype=np.float64)
    mat = rng.normal(0.0, 1.0, size=(n_features, n_features)) / np.sqrt(n_features)
    spd = np.eye(n_features, dtype=np.float64) + float(strength) * (mat @ mat.T)
    norms = np.linalg.norm(spd, axis=1, keepdims=True)
    return np.asarray(spd / np.maximum(norms, 1e-8), dtype=np.float64)


def _site_age_range(s_idx: int, n_sites: int, mode: AgeOverlapMode) -> tuple[float, float]:
    """Return `(age_lo, age_hi)` for site `s_idx` under full, partial, or disjoint overlap."""
    if mode == "full" or n_sites <= 1:
        return (12.0, 82.0)
    if mode == "disjoint":
        edges = np.linspace(8.0, 84.0, n_sites + 1)
        return (float(edges[s_idx]), float(edges[s_idx + 1] - 0.5))
    starts = np.linspace(10.0, 46.0, n_sites)
    return (float(starts[s_idx]), float(starts[s_idx] + 38.0))


def _eval_bart_tree_ensemble(
    rng: np.random.Generator,
    u_mat: np.ndarray,
    n_features: int,
    *,
    n_trees: int = 32,
    leaf_scale: float = 1.5,
) -> np.ndarray:
    """Evaluate a deterministic BART-like sum of depth-2 trees over continuous nuisance features."""
    n_rows, n_u = u_mat.shape
    out = np.zeros((n_rows, n_features), dtype=np.float64)
    for _ in range(n_trees):
        f1 = int(rng.integers(0, n_u))
        f2 = int(rng.integers(0, n_u))
        t1 = float(np.quantile(u_mat[:, f1], rng.uniform(0.2, 0.8)))
        t2_l = float(np.quantile(u_mat[:, f2], rng.uniform(0.2, 0.8)))
        t2_r = float(np.quantile(u_mat[:, f2], rng.uniform(0.2, 0.8)))
        leaves = rng.normal(0.0, leaf_scale / np.sqrt(n_trees), size=(4, n_features))

        left = u_mat[:, f1] <= t1
        out[left & (u_mat[:, f2] <= t2_l)] += leaves[0]
        out[left & (u_mat[:, f2] > t2_l)] += leaves[1]
        out[(~left) & (u_mat[:, f2] <= t2_r)] += leaves[2]
        out[(~left) & (u_mat[:, f2] > t2_r)] += leaves[3]
    return out


def _apply_domain_mapping(
    rng: np.random.Generator,
    x_true: np.ndarray,
    x_obs: np.ndarray,
    age_z: np.ndarray,
    domain: DomainMode,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Map unconstrained continuous latent features onto positive, bounded, or zero-inflated domains."""
    if domain == "continuous":
        return (x_true, x_obs, {})

    n_rows, n_p = x_true.shape
    if domain == "positive":
        # Strictly positive right-skewed LogNormal (e.g., radiomics / IQMs)
        return (
            np.exp(0.35 * np.clip(x_true, -6.0, 6.0) + 1.0),
            np.exp(0.35 * np.clip(x_obs, -6.0, 6.0) + 1.0),
            {"domain": "positive"},
        )
    if domain == "bounded":
        # Strictly bounded (0, 1) logistic-normal ratios (e.g., FA / tissue fractions)
        return (
            1.0 / (1.0 + np.exp(-0.7 * x_true)),
            1.0 / (1.0 + np.exp(-0.7 * x_obs)),
            {"domain": "bounded"},
        )
    if domain == "zero_inflated":
        p_nz = 1.0 / (1.0 + np.exp(-(0.15 + 0.55 * age_z[:, None])))
        mask_nz = (rng.random(size=(n_rows, n_p)) < p_nz).astype(np.float64)
        return (
            mask_nz * np.exp(0.35 * np.clip(x_true, -6.0, 6.0) + 0.3),
            mask_nz * np.exp(0.35 * np.clip(x_obs, -6.0, 6.0) + 0.3),
            {"domain": "zero_inflated"},
        )

    # mixed_constrained: split features into 3 equal blocks (positive, bounded [0,1], zero-inflated)
    n_pos = max(1, n_p // 3)
    n_bnd = max(1, n_p // 3)
    n_zi = max(0, n_p - n_pos - n_bnd)
    xt = np.empty_like(x_true)
    xo = np.empty_like(x_obs)

    xt[:, :n_pos] = np.exp(0.35 * np.clip(x_true[:, :n_pos], -6.0, 6.0) + 1.0)
    xo[:, :n_pos] = np.exp(0.35 * np.clip(x_obs[:, :n_pos], -6.0, 6.0) + 1.0)

    i_bnd_end = n_pos + n_bnd
    xt[:, n_pos:i_bnd_end] = 1.0 / (1.0 + np.exp(-0.7 * x_true[:, n_pos:i_bnd_end]))
    xo[:, n_pos:i_bnd_end] = 1.0 / (1.0 + np.exp(-0.7 * x_obs[:, n_pos:i_bnd_end]))

    if n_zi > 0:
        p_nz = 1.0 / (1.0 + np.exp(-(0.15 + 0.55 * age_z[:, None])))
        mask_nz = (rng.random(size=(n_rows, n_zi)) < p_nz).astype(np.float64)
        xt[:, i_bnd_end:] = mask_nz * np.exp(0.35 * np.clip(x_true[:, i_bnd_end:], -6.0, 6.0) + 0.3)
        xo[:, i_bnd_end:] = mask_nz * np.exp(0.35 * np.clip(x_obs[:, i_bnd_end:], -6.0, 6.0) + 0.3)

    return (
        xt,
        xo,
        {
            "domain": "mixed_constrained",
            "pos_indices": list(range(0, n_pos)),
            "bnd_indices": list(range(n_pos, i_bnd_end)),
            "zi_indices": list(range(i_bnd_end, n_p)),
        },
    )


@dataclass(frozen=True)
class SimulationSpec:
    """Composable specification for generating synthetic multi-site and longitudinal cohorts."""

    # Study design & dimensions
    design: StudyDesign = "cross_sectional"
    n_sites: int = 5
    n_features: int = 12
    n_train_per_site: int = 60
    n_test_per_site: int = 40
    # Longitudinal options (used when design != "cross_sectional")
    n_subjects: int = 100
    visits_per_subject: int = 3
    train_subject_frac: float = 0.75
    upgrade_frac: float = 0.35
    irregular_visits: bool = False
    informative_dropout: bool = False
    random_slope_sd: float = 0.08
    # Biological signal & demographics
    age_overlap: AgeOverlapMode = "partial"
    nonlinear_age: bool = True
    include_dx: DiagnosisMode = "none"
    heteroscedastic: bool = False
    cov_drift: bool = False
    n_blocks: int = 4
    within_block_corr: float = 0.45
    bio_shash_eps: float = 0.0
    bio_shash_delta: float = 1.0
    # Normative extreme-tail anomalies injected into test set
    patient_frac: float = 0.0
    outlier_feature_frac: float = 0.20
    outlier_z_shift: float = -3.0
    # Site / batch distortion mechanisms
    site_shift_sd: float = 1.4
    site_log_scale_sd: float = 0.25
    site_cov_rot: float = 0.40
    site_age_slope_sd: float = 0.0
    site_shash_eps_sd: float = 0.0
    site_shash_log_delta_sd: float = 0.0
    bart_iqm_drift: bool = False
    bart_leaf_scale: float = 1.5
    domain: DomainMode = "continuous"
    # Metadata & seed
    seed: int = 42
    name: str | None = None


@dataclass(frozen=True)
class SimulatedCohort:
    """Unified output returned by `simulate_cohort()`, with observed tables and exact ground truth."""

    name: str
    spec: SimulationSpec
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    x_true_train: np.ndarray
    x_true_test: np.ndarray
    feature_cols: list[str]
    site_col: str = "site_id"
    covar_cols: list[str] = field(default_factory=list)
    spline_cols: list[str] = field(default_factory=list)
    subject_col: str | None = None
    random_slope_col: str | None = None
    z_latent_train: np.ndarray | None = None
    z_latent_test: np.ndarray | None = None
    bio_corr: np.ndarray | None = None
    is_patient_test: np.ndarray | None = None
    outlier_mask_test: np.ndarray | None = None
    mahalanobis_true_test: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_df(self) -> pd.DataFrame:
        """Return concatenated train + test DataFrame (useful for pooled longitudinal analyses)."""
        return pd.concat([self.train_df, self.test_df], ignore_index=True)

    @property
    def x_true_full(self) -> np.ndarray:
        """Return concatenated ground-truth biological matrix matching `full_df`."""
        return np.vstack([self.x_true_train, self.x_true_test])

    def summary(self) -> str:
        """Return a concise human-readable summary of the simulated cohort and active stress factors."""
        flags: list[str] = []
        if self.spec.heteroscedastic:
            flags.append("heteroscedastic")
        if self.spec.cov_drift:
            flags.append("cov_drift")
        if self.spec.bio_shash_eps > 0 or self.spec.site_shash_eps_sd > 0 or self.spec.site_shash_log_delta_sd > 0:
            flags.append("shash_nongaussian")
        if self.spec.site_age_slope_sd > 0:
            flags.append(f"site_age_slope={self.spec.site_age_slope_sd:.2f}")
        if self.spec.bart_iqm_drift:
            flags.append("bart_iqm_drift")
        if self.spec.patient_frac > 0:
            flags.append(f"tail_outliers={self.spec.patient_frac:.0%}")
        if self.spec.domain != "continuous":
            flags.append(f"domain={self.spec.domain}")
        if self.spec.irregular_visits:
            flags.append("irregular_visits")
        if self.spec.informative_dropout:
            flags.append("informative_dropout")

        lines = [
            f"SimulatedCohort({self.name!r}, design={self.spec.design})",
            f"  Shapes     : train={len(self.train_df)}x{len(self.feature_cols)}, "
            f"test={len(self.test_df)}x{len(self.feature_cols)}, sites={self.spec.n_sites}",
            f"  Covariates : covar_cols={self.covar_cols}, spline_cols={self.spline_cols}, "
            f"age_overlap={self.spec.age_overlap}",
        ]
        if self.subject_col is not None:
            n_tr_s = int(self.train_df[self.subject_col].nunique())
            n_te_s = int(self.test_df[self.subject_col].nunique())
            lines.append(
                f"  Longitudinal: subject_col={self.subject_col!r} (train_subj={n_tr_s}, test_subj={n_te_s}), "
                f"random_slope_col={self.random_slope_col!r}"
            )
        lines.append(f"  Mechanisms : {', '.join(flags) if flags else 'standard Gaussian affine'}")
        return "\n".join(lines)


SIMULATION_PRESETS: dict[str, SimulationSpec] = {
    "balanced_gaussian": SimulationSpec(
        name="balanced_gaussian",
        age_overlap="full",
        nonlinear_age=False,
        site_shift_sd=1.2,
        site_log_scale_sd=0.20,
        site_cov_rot=0.35,
    ),
    "small_n": SimulationSpec(
        name="small_n",
        n_sites=5,
        n_features=12,
        n_train_per_site=10,
        n_test_per_site=40,
        include_dx="binary",
        site_shash_eps_sd=0.30,
        site_shash_log_delta_sd=0.12,
    ),
    "high_dim": SimulationSpec(
        name="high_dim",
        n_sites=6,
        n_features=120,
        n_train_per_site=15,
        n_test_per_site=40,
        n_blocks=6,
        site_cov_rot=0.45,
        site_shash_eps_sd=0.35,
        site_shash_log_delta_sd=0.15,
    ),
    "confounded": SimulationSpec(
        name="confounded",
        n_sites=4,
        n_features=12,
        n_train_per_site=80,
        n_test_per_site=40,
        age_overlap="partial",
        nonlinear_age=True,
        include_dx="multiclass",
        site_shift_sd=1.5,
    ),
    "disjoint_age": SimulationSpec(
        name="disjoint_age",
        n_sites=4,
        n_features=16,
        n_train_per_site=70,
        n_test_per_site=45,
        age_overlap="disjoint",
        nonlinear_age=True,
        site_shash_eps_sd=0.25,
        site_shash_log_delta_sd=0.10,
    ),
    "heteroscedastic": SimulationSpec(
        name="heteroscedastic",
        n_sites=4,
        n_features=12,
        n_train_per_site=100,
        n_test_per_site=60,
        age_overlap="partial",
        heteroscedastic=True,
        site_shift_sd=1.3,
        site_cov_rot=0.40,
    ),
    "pcn_shash": SimulationSpec(
        name="pcn_shash",
        n_sites=5,
        n_features=20,
        n_train_per_site=80,
        n_test_per_site=70,
        heteroscedastic=True,
        bio_shash_eps=0.35,
        bio_shash_delta=0.80,
        site_shash_eps_sd=0.50,
        site_shash_log_delta_sd=0.22,
        site_cov_rot=0.50,
        patient_frac=0.20,
        outlier_feature_frac=0.20,
        outlier_z_shift=-3.0,
    ),
    "site_age_slope": SimulationSpec(
        name="site_age_slope",
        n_sites=5,
        n_features=16,
        n_train_per_site=70,
        n_test_per_site=50,
        site_age_slope_sd=0.50,
        site_shash_eps_sd=0.30,
        site_shash_log_delta_sd=0.12,
    ),
    "bart_iqm": SimulationSpec(
        name="bart_iqm",
        n_sites=5,
        n_features=16,
        n_train_per_site=70,
        n_test_per_site=50,
        age_overlap="full",
        site_shift_sd=0.8,
        bart_iqm_drift=True,
        bart_leaf_scale=1.6,
    ),
    "cov_drift": SimulationSpec(
        name="cov_drift",
        n_sites=4,
        n_features=12,
        n_train_per_site=90,
        n_test_per_site=60,
        age_overlap="partial",
        cov_drift=True,
        site_cov_rot=0.45,
    ),
    "constrained_domains": SimulationSpec(
        name="constrained_domains",
        n_sites=4,
        n_features=18,
        n_train_per_site=80,
        n_test_per_site=50,
        age_overlap="full",
        site_shift_sd=1.0,
        domain="mixed_constrained",
    ),
    "longitudinal_crossed": SimulationSpec(
        name="longitudinal_crossed",
        design="longitudinal_crossed",
        n_sites=4,
        n_features=12,
        n_subjects=60,
        train_subject_frac=0.70,
        site_shift_sd=1.8,
        site_cov_rot=0.40,
    ),
    "longitudinal_nested": SimulationSpec(
        name="longitudinal_nested",
        design="longitudinal_nested",
        n_sites=4,
        n_features=10,
        n_subjects=120,
        visits_per_subject=3,
        include_dx="binary",
        random_slope_sd=0.08,
        site_shift_sd=1.5,
        site_cov_rot=0.35,
    ),
    "longitudinal_upgrades": SimulationSpec(
        name="longitudinal_upgrades",
        design="longitudinal_upgrades",
        n_sites=4,
        n_features=10,
        n_subjects=140,
        visits_per_subject=3,
        include_dx="binary",
        upgrade_frac=0.35,
        irregular_visits=True,
        informative_dropout=True,
        random_slope_sd=0.08,
        site_shift_sd=1.4,
        site_cov_rot=0.35,
    ),
}


def list_simulation_presets() -> list[str]:
    """Return sorted names of all built-in simulation presets accepted by `simulate_cohort()`."""
    return sorted(SIMULATION_PRESETS.keys())


def _simulate_cross_sectional(spec: SimulationSpec, rng: np.random.Generator) -> SimulatedCohort:
    p = spec.n_features
    fcols = [f"feat_{j}" for j in range(p)]

    bio_corr = _block_correlation_matrix(
        p, n_blocks=spec.n_blocks, within_corr=spec.within_block_corr
    )
    bio_chol = np.linalg.cholesky(bio_corr)
    bio_prec = np.linalg.inv(bio_corr)

    # Optional age-varying Cholesky stack for lifespan network dedifferentiation (cov_drift)
    n_age_lvls = 8
    drift_chols: list[np.ndarray] = []
    if spec.cov_drift:
        for k in range(n_age_lvls):
            frac = k / (n_age_lvls - 1)
            r_in = 0.72 - 0.54 * frac
            r_out = 0.04 + 0.14 * frac
            drift_chols.append(
                np.linalg.cholesky(
                    _block_correlation_matrix(
                        p, n_blocks=spec.n_blocks, within_corr=r_in, between_corr=r_out
                    )
                )
            )

    # Biological mean, scale, and SHASH trajectories
    w_age1 = rng.normal(0.0, 0.70, size=p)
    w_age2 = rng.normal(0.0, 0.45, size=p) if spec.nonlinear_age else np.zeros(p)
    w_age3 = rng.normal(0.0, 0.20, size=p) if spec.nonlinear_age else np.zeros(p)
    w_sex = np.array([0.65 if j % 2 == 0 else -0.65 for j in range(p)], dtype=np.float64)

    w_dx_bin = np.array([0.85 if (j // 2) % 2 == 0 else -0.85 for j in range(p)], dtype=np.float64)
    dx_mc_map = {
        "CN": np.zeros(p, dtype=np.float64),
        "MCI": np.array([0.75 if (j // 2) % 2 == 0 else -0.75 for j in range(p)]),
        "AD": np.array([1.55 if (j // 2) % 2 == 0 else -1.55 for j in range(p)]),
    }

    s_age = rng.uniform(0.14, 0.30, size=p) if spec.heteroscedastic else np.zeros(p)
    s_age2 = rng.uniform(0.04, 0.15, size=p) if spec.heteroscedastic else np.zeros(p)
    s_sex = (
        rng.uniform(0.16, 0.36, size=p) * rng.choice([-1.0, 1.0], size=p)
        if spec.heteroscedastic
        else np.zeros(p)
    )

    eps_bio_base = rng.normal(0.0, spec.bio_shash_eps, size=p)
    eps_bio_age = rng.normal(0.0, 0.10, size=p) if spec.bio_shash_eps > 0.0 else np.zeros(p)
    delta_bio_base = np.full(p, spec.bio_shash_delta, dtype=np.float64)

    # First sample demographics, latent Z, and site parameters across all sites
    site_names = [f"Site_{s}" for s in range(spec.n_sites)]
    site_params: dict[str, dict[str, np.ndarray]] = {}
    for s_name in site_names:
        site_params[s_name] = {
            "mu": rng.normal(0.0, spec.site_shift_sd, size=p),
            "sigma": np.exp(rng.normal(0.0, spec.site_log_scale_sd, size=p)),
            "beta_slope": rng.normal(0.0, spec.site_age_slope_sd, size=p),
            "eps": rng.normal(0.0, spec.site_shash_eps_sd, size=p),
            "delta_mult": np.exp(rng.normal(0.0, spec.site_shash_log_delta_sd, size=p)),
            "rot": _unit_row_spd_rotation(rng, p, spec.site_cov_rot),
        }

    age_parts: list[np.ndarray] = []
    sex_parts: list[np.ndarray] = []
    dx_parts: list[np.ndarray] = []
    site_parts: list[np.ndarray] = []
    is_tr_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    x_true_parts: list[np.ndarray] = []
    x_obs_parts: list[np.ndarray] = []
    iqm_parts: list[np.ndarray] = []
    is_pat_te_parts: list[np.ndarray] = []
    out_mask_te_parts: list[np.ndarray] = []

    iqm_cols = ["snr", "cnr", "motion_fd", "field_t", "sw_drift"]
    site_snr_mu = np.linspace(18.0, 34.0, spec.n_sites)
    site_cnr_mu = np.linspace(2.2, 4.4, spec.n_sites)
    site_field = np.array([1.5 if s % 2 == 0 else 3.0 for s in range(spec.n_sites)])

    for s_idx, s_name in enumerate(site_names):
        n_tr = spec.n_train_per_site
        n_te = spec.n_test_per_site
        n_tot = n_tr + n_te

        age_lo, age_hi = _site_age_range(s_idx, spec.n_sites, spec.age_overlap)
        age = rng.uniform(age_lo, age_hi, size=n_tot)
        age_z = (age - 47.0) / 19.0
        age_norm = np.clip((age - 12.0) / 70.0, 0.0, 1.0)

        p_female = 0.5 if spec.age_overlap == "full" else float(np.clip(0.68 - 0.12 * s_idx, 0.28, 0.72))
        sex = rng.choice(["F", "M"], size=n_tot, p=[p_female, 1.0 - p_female])
        sex_num = (sex == "M").astype(np.float64)

        dx_eff = np.zeros((n_tot, p), dtype=np.float64)
        dx_arr: np.ndarray = np.zeros(n_tot, dtype=np.int64)
        if spec.include_dx == "binary":
            p_dx = 0.45 if spec.age_overlap == "full" else float(np.clip(0.25 + 0.12 * s_idx, 0.2, 0.7))
            dx_arr = rng.binomial(1, p_dx, size=n_tot)
            dx_eff = dx_arr[:, None] * w_dx_bin
        elif spec.include_dx == "multiclass":
            frac_s = s_idx / max(spec.n_sites - 1, 1)
            probs = np.array([0.65 - 0.50 * frac_s, 0.25 + 0.10 * frac_s, 0.10 + 0.40 * frac_s])
            probs /= probs.sum()
            dx_arr = rng.choice(["CN", "MCI", "AD"], size=n_tot, p=probs)
            dx_eff = np.vstack([dx_mc_map[str(d)] for d in dx_arr])

        # Draw correlated latent normative centiles
        z_raw = rng.normal(0.0, 1.0, size=(n_tot, p))
        if spec.cov_drift:
            z_lat = np.empty_like(z_raw)
            lvl_idx = np.clip(np.round(age_norm * (n_age_lvls - 1)).astype(int), 0, n_age_lvls - 1)
            for k in range(n_age_lvls):
                mk = lvl_idx == k
                if np.any(mk):
                    z_lat[mk] = z_raw[mk] @ drift_chols[k].T
        else:
            z_lat = z_raw @ bio_chol.T

        # Inject sparse clinical extreme-tail anomalies strictly into test patients
        is_pat_te = np.zeros(n_te, dtype=bool)
        out_mask_te = np.zeros((n_te, p), dtype=bool)
        if spec.patient_frac > 0.0:
            n_pat = max(1, int(round(n_te * spec.patient_frac)))
            is_pat_te[:n_pat] = True
            rng.shuffle(is_pat_te)
            n_dev = max(1, int(round(p * spec.outlier_feature_frac)))
            for idx_te in np.where(is_pat_te)[0]:
                chosen = rng.choice(p, size=n_dev, replace=False)
                out_mask_te[idx_te, chosen] = True
                shifts = rng.uniform(spec.outlier_z_shift - 0.5, spec.outlier_z_shift + 0.5, size=n_dev)
                z_lat[n_tr + idx_te, chosen] += shifts

        mu_bio = (
            age_z[:, None] * w_age1
            + (age_z**2 - 0.8)[:, None] * w_age2
            + (age_z**3)[:, None] * w_age3
            + sex_num[:, None] * w_sex
            + dx_eff
        )
        sigma_bio = np.exp(
            age_z[:, None] * s_age
            + (age_z**2 - 0.8)[:, None] * s_age2
            + (sex_num - 0.5)[:, None] * s_sex
        )
        eps_bio = eps_bio_base[None, :] + age_z[:, None] * eps_bio_age[None, :]
        delta_bio = np.broadcast_to(delta_bio_base[None, :], (n_tot, p))

        # Ground-truth biological observation (no site distortions)
        if spec.bio_shash_eps > 0.0 or abs(spec.bio_shash_delta - 1.0) > 1e-8:
            w_true = shash_b_warp(z_lat, eps_bio, delta_bio)
        else:
            w_true = z_lat
        x_true = mu_bio + sigma_bio * w_true

        # Site-distorted observation
        sp = site_params[s_name]
        z_site = z_lat @ sp["rot"].T
        has_obs_shash = (
            spec.bio_shash_eps > 0.0
            or abs(spec.bio_shash_delta - 1.0) > 1e-8
            or spec.site_shash_eps_sd > 0.0
            or spec.site_shash_log_delta_sd > 0.0
        )
        if has_obs_shash:
            eps_obs = eps_bio + sp["eps"][None, :]
            delta_obs = np.clip(delta_bio * sp["delta_mult"][None, :], 0.45, 2.2)
            w_obs = shash_b_warp(z_site, eps_obs, delta_obs)
        else:
            w_obs = z_site

        x_obs = (
            mu_bio
            + sp["mu"][None, :]
            + age_z[:, None] * sp["beta_slope"][None, :]
            + (sigma_bio * sp["sigma"][None, :]) * w_obs
        )

        if spec.bart_iqm_drift:
            snr = rng.normal(site_snr_mu[s_idx], 3.0, size=n_tot)
            cnr = rng.normal(site_cnr_mu[s_idx], 0.45, size=n_tot)
            motion_fd = np.exp(-1.5 + 0.35 * age_z + 0.25 * (s_idx - 2) + rng.normal(0.0, 0.35, size=n_tot))
            field_t = np.full(n_tot, site_field[s_idx], dtype=np.float64)
            sw_drift = rng.normal(0.0, 1.0, size=n_tot) + 0.6 * (rng.random(n_tot) > 0.5).astype(np.float64)
            iqm_parts.append(np.column_stack([snr, cnr, motion_fd, field_t, sw_drift]))

        is_tr = np.zeros(n_tot, dtype=bool)
        is_tr[:n_tr] = True
        age_parts.append(age)
        sex_parts.append(sex)
        dx_parts.append(dx_arr)
        site_parts.append(np.full(n_tot, s_name))
        is_tr_parts.append(is_tr)
        z_parts.append(z_lat)
        x_true_parts.append(x_true)
        x_obs_parts.append(x_obs)
        is_pat_te_parts.append(is_pat_te)
        out_mask_te_parts.append(out_mask_te)

    age_all = np.concatenate(age_parts)
    age_z_all = (age_all - 47.0) / 19.0
    sex_all = np.concatenate(sex_parts)
    site_all = np.concatenate(site_parts)
    is_tr_all = np.concatenate(is_tr_parts)
    z_all = np.vstack(z_parts)
    x_true_all = np.vstack(x_true_parts)
    x_obs_all = np.vstack(x_obs_parts)

    meta: dict[str, Any] = {}
    if spec.bart_iqm_drift:
        iqm_all = np.vstack(iqm_parts)
        u_tree = np.column_stack([iqm_all, age_z_all])
        bart_shift = _eval_bart_tree_ensemble(rng, u_tree, p, n_trees=32, leaf_scale=spec.bart_leaf_scale)
        x_obs_all = x_obs_all + bart_shift
        meta["iqm_cols"] = iqm_cols
    else:
        iqm_all = None

    x_true_all, x_obs_all, dom_meta = _apply_domain_mapping(
        rng, x_true_all, x_obs_all, age_z_all, spec.domain
    )
    meta.update(dom_meta)

    df_all = pd.DataFrame(x_obs_all, columns=fcols)
    df_all["site_id"] = site_all
    df_all["age"] = age_all
    df_all["sex"] = sex_all
    covar_cols = ["age", "sex"]
    spline_cols = ["age"] if spec.nonlinear_age else []

    if spec.include_dx != "none":
        dx_col = "dx_group" if spec.include_dx == "multiclass" else "dx"
        df_all[dx_col] = np.concatenate(dx_parts)
        covar_cols.append(dx_col)

    if iqm_all is not None:
        for k, col in enumerate(iqm_cols):
            df_all[col] = iqm_all[:, k]

    z_te = z_all[~is_tr_all]
    maha_te = np.sqrt(np.einsum("ij,jk,ik->i", z_te, bio_prec, z_te))

    return SimulatedCohort(
        name=spec.name or f"sim_{spec.design}",
        spec=spec,
        train_df=df_all.loc[is_tr_all].reset_index(drop=True),
        test_df=df_all.loc[~is_tr_all].reset_index(drop=True),
        x_true_train=x_true_all[is_tr_all],
        x_true_test=x_true_all[~is_tr_all],
        feature_cols=fcols,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        z_latent_train=z_all[is_tr_all],
        z_latent_test=z_te,
        bio_corr=bio_corr,
        is_patient_test=np.concatenate(is_pat_te_parts),
        outlier_mask_test=np.vstack(out_mask_te_parts),
        mahalanobis_true_test=maha_te,
        metadata=meta,
    )


def _simulate_longitudinal(spec: SimulationSpec, rng: np.random.Generator) -> SimulatedCohort:
    p = spec.n_features
    fcols = [f"feat_{j}" for j in range(p)]
    site_names = [f"Site_{s}" for s in range(spec.n_sites)]

    site_shifts = {s: rng.normal(0.0, spec.site_shift_sd, size=p) for s in site_names}
    site_scales = {s: np.exp(rng.normal(0.0, spec.site_log_scale_sd, size=p)) for s in site_names}
    site_rots = {s: _unit_row_spd_rotation(rng, p, spec.site_cov_rot) for s in site_names}
    site_eps = {s: rng.normal(0.0, spec.site_shash_eps_sd, size=p) for s in site_names}
    site_dmult = {s: np.exp(rng.normal(0.0, spec.site_shash_log_delta_sd, size=p)) for s in site_names}

    has_shash = (
        spec.bio_shash_eps > 0.0
        or abs(spec.bio_shash_delta - 1.0) > 1e-8
        or spec.site_shash_eps_sd > 0.0
        or spec.site_shash_log_delta_sd > 0.0
    )
    bio_corr = _block_correlation_matrix(
        p, n_blocks=spec.n_blocks, within_corr=spec.within_block_corr
    )
    bio_chol = np.linalg.cholesky(bio_corr)

    n_train_subj = max(1, int(round(spec.n_subjects * spec.train_subject_frac)))
    tr_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    x_true_tr: list[np.ndarray] = []
    x_true_te: list[np.ndarray] = []

    if spec.design == "longitudinal_crossed":
        subj_traits = rng.normal(0.0, 1.4, size=(spec.n_subjects, p))
        subj_ages = rng.uniform(22.0, 68.0, size=spec.n_subjects)
        w_age = rng.normal(0.0, 0.35, size=p)
        for i in range(spec.n_subjects):
            age_z = (subj_ages[i] - 45.0) / 15.0
            for s_name in site_names:
                z_eps = rng.normal(0.0, 1.0, size=p) @ bio_chol.T
                eps_true = 0.35 * z_eps
                z_s = z_eps @ site_rots[s_name].T
                w_obs = (
                    shash_b_warp(
                        z_s,
                        np.full(p, spec.bio_shash_eps) + site_eps[s_name],
                        np.clip(spec.bio_shash_delta * site_dmult[s_name], 0.45, 2.2),
                    )
                    if has_shash
                    else z_s
                )
                bio = subj_traits[i] + age_z * w_age
                x_t = bio + eps_true
                x_o = bio + (0.35 * site_scales[s_name]) * w_obs + site_shifts[s_name]

                row: dict[str, Any] = {fcols[j]: float(x_o[j]) for j in range(p)}
                row["subject_id"] = f"sub_{i:03d}"
                row["site_id"] = s_name
                row["age"] = float(subj_ages[i])
                if i < n_train_subj:
                    tr_rows.append(row)
                    x_true_tr.append(x_t)
                else:
                    te_rows.append(row)
                    x_true_te.append(x_t)

        return SimulatedCohort(
            name=spec.name or "sim_longitudinal_crossed",
            spec=spec,
            train_df=pd.DataFrame(tr_rows),
            test_df=pd.DataFrame(te_rows),
            x_true_train=np.vstack(x_true_tr),
            x_true_test=np.vstack(x_true_te),
            feature_cols=fcols,
            covar_cols=["age"],
            spline_cols=[],
            subject_col="subject_id",
            bio_corr=bio_corr,
        )

    # Nested or mid-study scanner upgrades longitudinal cohort
    base_slope = rng.uniform(-0.20, -0.05, size=p)
    ad_baseline = rng.uniform(-0.90, -0.45, size=p)
    ad_extra_slope = rng.uniform(-0.24, -0.10, size=p)

    for i in range(spec.n_subjects):
        base_s = i % spec.n_sites
        upgraded = spec.design == "longitudinal_upgrades" and bool(rng.random() < spec.upgrade_frac)
        upgrade_s = (base_s + 1) % spec.n_sites
        is_ad = (
            int(rng.binomial(1, 0.36 + 0.10 * (base_s % 2)))
            if spec.include_dx != "none"
            else 0
        )
        dx_label = "AD" if is_ad else "CN"

        subj_int = rng.normal(0.0, 1.1, size=p)
        subj_slp = rng.normal(0.0, spec.random_slope_sd, size=p)

        if spec.informative_dropout:
            severity = float(-np.mean(subj_int)) + 0.8 * is_ad
            n_visits = (
                2
                if severity > 0.7 and rng.random() < 0.70
                else int(rng.choice([max(2, spec.visits_per_subject), max(3, spec.visits_per_subject + 1)], p=[0.55, 0.45]))
            )
        else:
            n_visits = max(2, spec.visits_per_subject)

        if spec.irregular_visits:
            dt = rng.uniform(0.7, 1.6, size=n_visits - 1)
            times = np.concatenate([[0.0], np.cumsum(dt)])
        else:
            times = np.arange(n_visits, dtype=np.float64)

        for v_idx, t in enumerate(times):
            s_name = site_names[upgrade_s] if (upgraded and v_idx >= 1) else site_names[base_s]
            bio = (
                subj_int
                + is_ad * ad_baseline
                + (base_slope + subj_slp + is_ad * ad_extra_slope) * float(t)
            )
            z_eps = rng.normal(0.0, 1.0, size=p) @ bio_chol.T
            z_s = z_eps @ site_rots[s_name].T
            w_obs = (
                shash_b_warp(
                    z_s,
                    np.full(p, spec.bio_shash_eps) + site_eps[s_name],
                    np.clip(spec.bio_shash_delta * site_dmult[s_name], 0.45, 2.2),
                )
                if has_shash
                else z_s
            )
            x_t = bio + 0.16 * z_eps
            x_o = bio + (0.16 * site_scales[s_name]) * w_obs + site_shifts[s_name]

            row = {fcols[j]: float(x_o[j]) for j in range(p)}
            row["subject_id"] = f"S{i:03d}"
            row["site_id"] = s_name
            row["time"] = float(t)
            if spec.include_dx != "none":
                row["dx"] = dx_label
            if i < n_train_subj:
                tr_rows.append(row)
                x_true_tr.append(x_t)
            else:
                te_rows.append(row)
                x_true_te.append(x_t)

    covar_cols = ["time", "dx"] if spec.include_dx != "none" else ["time"]
    return SimulatedCohort(
        name=spec.name or f"sim_{spec.design}",
        spec=spec,
        train_df=pd.DataFrame(tr_rows),
        test_df=pd.DataFrame(te_rows),
        x_true_train=np.vstack(x_true_tr),
        x_true_test=np.vstack(x_true_te),
        feature_cols=fcols,
        covar_cols=covar_cols,
        spline_cols=[],
        subject_col="subject_id",
        random_slope_col="time",
        bio_corr=bio_corr,
    )


def simulate_cohort(
    preset: str | SimulationSpec | None = None,
    **overrides: Any,
) -> SimulatedCohort:
    """Generate a synthetic multi-site or longitudinal cohort with known biological ground truth.

    Parameters
    ----------
    preset : str, SimulationSpec, or None, optional
        Either a built-in preset name (see `list_simulation_presets()`), a `SimulationSpec`
        instance, or `None` to start from the default `SimulationSpec()`.
    **overrides
        Any field of `SimulationSpec` to override on top of the selected preset/spec (e.g.,
        `n_sites=6`, `n_features=50`, `age_overlap="disjoint"`, `heteroscedastic=True`,
        `site_shash_eps_sd=0.4`, `bart_iqm_drift=True`, `seed=123`).

    Examples
    --------
    >>> from toho.simulation import simulate_cohort, list_simulation_presets
    >>> coh = simulate_cohort("pcn_shash", n_features=20, seed=7)
    >>> coh_custom = simulate_cohort(
    ...     n_sites=4, n_features=16, age_overlap="disjoint",
    ...     heteroscedastic=True, bart_iqm_drift=True,
    ... )
    """
    if preset is None:
        base = SimulationSpec()
    elif isinstance(preset, SimulationSpec):
        base = preset
    elif isinstance(preset, str):
        key = preset.strip().lower()
        if key not in SIMULATION_PRESETS:
            available = ", ".join(list_simulation_presets())
            raise ValueError(f"Unknown simulation preset {preset!r}. Available presets: {available}")
        base = SIMULATION_PRESETS[key]
    else:
        raise TypeError(f"preset must be a str, SimulationSpec, or None; got {type(preset)!r}.")

    valid_fields = set(SimulationSpec.__dataclass_fields__.keys())
    unknown = sorted(set(overrides.keys()) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown SimulationSpec override(s): {unknown}")

    spec = replace(base, **overrides) if overrides else base
    if spec.n_sites < 1 or spec.n_features < 1:
        raise ValueError("n_sites and n_features must both be >= 1.")

    rng = np.random.default_rng(spec.seed)
    if spec.design == "cross_sectional":
        return _simulate_cross_sectional(spec, rng)
    return _simulate_longitudinal(spec, rng)
