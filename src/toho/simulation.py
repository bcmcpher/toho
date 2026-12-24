"""Unified, composable synthetic cohort simulator for testing and stress-testing `toho`.

Provides a single user-friendly entry point (`simulate_cohort`) backed by `SimulationSpec` and
curated presets spanning cross-sectional, PCNtoolkit-style HBR-SHASH, BARTharm tree/IQM drift,
covariate-varying covariance, constrained non-negative/bounded/zero-inflated domains, very small
sites, and crossed, nested, or irregular/upgraded longitudinal study designs.
"""

from __future__ import annotations

from collections.abc import Sequence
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


def _resolve_site_counts(
    n_per_site: int | tuple[int, ...],
    n_sites: int,
    *,
    imbalance: float = 0.0,
) -> list[int]:
    """Resolve per-site sample counts from an int, explicit sequence, or power-law imbalance."""
    if isinstance(n_per_site, tuple):
        if len(n_per_site) != n_sites:
            raise ValueError(
                f"Length of per-site counts ({len(n_per_site)}) must match n_sites ({n_sites})."
            )
        if any(c < 1 for c in n_per_site):
            raise ValueError("All per-site sample counts must be >= 1.")
        return [int(c) for c in n_per_site]

    base_n = int(n_per_site)
    if base_n < 1:
        raise ValueError("Per-site sample count must be >= 1.")
    if imbalance <= 0.0 or n_sites <= 1:
        return [base_n] * n_sites

    # Power-law / Zipf weights keeping total N ≈ n_sites * base_n with realistic hub + tiny sites
    ranks = np.arange(1, n_sites + 1, dtype=np.float64)
    weights = ranks ** (-float(imbalance))
    weights /= np.sum(weights)
    total = base_n * n_sites
    counts = np.maximum(3, np.round(weights * total).astype(int))
    return [int(c) for c in counts]


@dataclass(frozen=True)
class SimulationSpec:
    """Composable specification for generating synthetic multi-site and longitudinal cohorts.

    Controls study design (`cross_sectional`, `longitudinal_crossed`, `longitudinal_nested`,
    `longitudinal_upgrades`), sample-size balance (`n_train_per_site`, `site_size_imbalance`,
    `n_subjects_per_site`), biological signal complexity (cubic lifespan curves, heteroscedasticity,
    age-varying network correlation `cov_drift`, SHASH non-Gaussianity, unobserved confounders,
    multimodal subtypes, sparse clinical tail outliers), hierarchical/adversarial batch mechanisms
    (`n_vendors`, sparse `site_affected_feature_frac`, HBR `site_age_slope_sd`, site SHASH skew/tails,
    `bart_iqm_drift`, constrained domains), and real-world measurement imperfections (`qc_outlier_frac`,
    `age_bin_width`, `site_mislabel_frac`, `lod_quantile`, `feature_scale_log10_sd`,
    `collinear_feature_pairs`).

    `coil_site_imbalance` (0 to 1) is the share of rows that use the preferred coil of their site. The
    other rows use a random coil. At 0 the coils are balanced; at 1 the site determines the coil. Coils
    exist only in the `cross_sectional` design.
    """

    # Study design & dimensions
    design: StudyDesign = "cross_sectional"
    n_sites: int = 5
    n_features: int = 12
    n_train_per_site: int | tuple[int, ...] = 60
    n_test_per_site: int | tuple[int, ...] = 40
    site_size_imbalance: float = 0.0
    # Longitudinal options (used when design != "cross_sectional")
    n_subjects: int = 100
    n_subjects_per_site: tuple[int, ...] | None = None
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
    n_subtypes: int = 1
    subtype_sep: float = 1.8
    unobserved_confounder_sd: float = 0.0
    # Normative extreme-tail anomalies injected into test set
    patient_frac: float = 0.0
    outlier_feature_frac: float = 0.20
    outlier_z_shift: float = -3.0
    # Site / batch distortion mechanisms
    n_vendors: int = 0
    vendor_shift_sd: float = 0.8
    vendor_log_scale_sd: float = 0.12
    vendor_cov_rot: float = 0.0
    vendor_crossed: bool = False
    n_coils: int = 0
    coil_shift_sd: float = 0.7
    coil_log_scale_sd: float = 0.0
    coil_cov_rot: float = 0.0
    coil_site_imbalance: float = 0.0
    n_unseen_sites: int = 0
    n_unseen_per_site: int = 40
    site_affected_feature_frac: float = 1.0
    site_shift_sd: float = 1.4
    site_log_scale_sd: float = 0.25
    site_cov_rot: float = 0.40
    site_age_slope_sd: float = 0.0
    site_shash_eps_sd: float = 0.0
    site_shash_log_delta_sd: float = 0.0
    bart_iqm_drift: bool = False
    bart_leaf_scale: float = 1.5
    domain: DomainMode = "continuous"
    # Feature geometry & real-world measurement imperfections
    feature_scale_log10_sd: float = 0.0
    collinear_feature_pairs: int = 0
    qc_outlier_frac: float = 0.0
    qc_outlier_sd: float = 6.0
    age_bin_width: float = 0.0
    site_mislabel_frac: float = 0.0
    lod_quantile: float = 0.0
    # Metadata & seed
    seed: int = 42
    name: str | None = None
    description: str = ""


@dataclass(frozen=True)
class SimulatedCohort:
    """Unified output returned by `simulate_cohort()`, with observed tables and exact ground truth.

    For a `cross_sectional` design with `domain="continuous"`, `metadata` holds the true batch offsets as
    tables with one row per level and one column per feature: `site_shifts`, and `vendor_shifts` and
    `coil_shifts` if the cohort has these columns. They are in the units of the observed features. The
    site offset is that at age 47, and it includes the offset of a nested vendor. It does not include the
    offset of a crossed vendor or a coil, or the image quality drift.
    """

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
    nuisance_cols: list[str] = field(default_factory=list)
    unseen_df: pd.DataFrame | None = None
    x_true_unseen: np.ndarray | None = None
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
        if self.spec.n_vendors > 0:
            flags.append(
                f"vendors={self.spec.n_vendors}({'crossed' if self.spec.vendor_crossed else 'nested'})"
            )
        if self.spec.n_coils > 0:
            flags.append(f"coils={self.spec.n_coils}")
            if self.spec.coil_site_imbalance > 0:
                flags.append(f"coil_site_imbalance={self.spec.coil_site_imbalance:.0%}")
        if self.spec.n_unseen_sites > 0:
            flags.append(f"unseen_sites={self.spec.n_unseen_sites}")
        if self.spec.site_affected_feature_frac < 1.0:
            flags.append(f"sparse_site={self.spec.site_affected_feature_frac:.0%}")
        if self.spec.qc_outlier_frac > 0:
            flags.append(f"qc_outliers={self.spec.qc_outlier_frac:.0%}")
        if self.spec.unobserved_confounder_sd > 0:
            flags.append("unobserved_confounder")
        if self.spec.feature_scale_log10_sd > 0:
            flags.append(f"scale_10^{self.spec.feature_scale_log10_sd:.1f}")
        if self.spec.collinear_feature_pairs > 0:
            flags.append(f"collinear_pairs={self.spec.collinear_feature_pairs}")
        if self.spec.age_bin_width > 0:
            flags.append(f"age_bin={self.spec.age_bin_width:g}y")
        if self.spec.site_mislabel_frac > 0:
            flags.append(f"mislabel={self.spec.site_mislabel_frac:.0%}")
        if self.spec.lod_quantile > 0:
            flags.append(f"lod_q={self.spec.lod_quantile:.2f}")
        if self.spec.n_subtypes > 1:
            flags.append(f"subtypes={self.spec.n_subtypes}")

        lines = [
            f"SimulatedCohort({self.name!r}, design={self.spec.design})",
        ]
        if self.spec.description:
            lines.append(f"  Preset     : {self.spec.description}")
        lines.extend(
            [
                f"  Shapes     : train={len(self.train_df)}x{len(self.feature_cols)}, "
                f"test={len(self.test_df)}x{len(self.feature_cols)}, sites={self.spec.n_sites}",
                f"  Covariates : covar_cols={self.covar_cols}, spline_cols={self.spline_cols}, "
                f"age_overlap={self.spec.age_overlap}",
            ]
        )
        if self.subject_col is not None:
            n_tr_s = int(self.train_df[self.subject_col].nunique())
            n_te_s = int(self.test_df[self.subject_col].nunique())
            lines.append(
                f"  Longitudinal: subject_col={self.subject_col!r} (train_subj={n_tr_s}, test_subj={n_te_s}), "
                f"random_slope_col={self.random_slope_col!r}"
            )
        lines.append(f"  Mechanisms : {', '.join(flags) if flags else 'standard Gaussian affine'}")
        return "\n".join(lines)


# Five large sites and one site with 3 rows. The sites differ only in their mean offset, by a small amount,
# so that the best correction of the small site is much smaller than its sample offset.
_SMALL_SITE = SimulationSpec(
    n_sites=6,
    n_features=20,
    n_train_per_site=(200, 200, 200, 200, 200, 3),
    n_test_per_site=200,
    age_overlap="full",
    nonlinear_age=False,
    site_shift_sd=0.3,
    site_log_scale_sd=0.0,
    site_cov_rot=0.0,
)

SIMULATION_PRESETS: dict[str, SimulationSpec] = {
    "balanced_gaussian": SimulationSpec(
        name="balanced_gaussian",
        description="Clean homoscedastic Gaussian baseline with full age overlap across balanced sites and moderate mean/covariance shifts.",
        age_overlap="full",
        nonlinear_age=False,
        site_shift_sd=1.2,
        site_log_scale_sd=0.20,
        site_cov_rot=0.35,
    ),
    "small_n": SimulationSpec(
        name="small_n",
        description="Small-N training sites (n=10/site, P=12) with mild SHASH skewness to test small-N double-shrinkage and auto quantile guardrails.",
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
        description="High-dimensional P >> N regime (P=120, n=15/site across 6 sites) with block ROI networks and SHASH skewness testing double covariance shrinkage.",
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
        description="Strongly age-, sex-, and 3-class diagnosis-imbalanced hospitals with nonlinear cubic lifespan trajectories testing biological preservation.",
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
        description="Zero age overlap across 4 sites (pediatric through senior spans) with cubic age trends testing B-spline boundary extrapolation.",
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
        description="Age- and sex-dependent biological variance (ComBatLS-style heteroscedasticity) testing BW-OT-LS scale preservation.",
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
        description="PCNtoolkit-inspired HBR-SHASH normative cohort with heteroscedastic biology, site-varying skew/kurtosis, and 20% test patients with sparse -3 SD tail deviations.",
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
        description="HBR site x age random slopes (tau=0.5) deliberately violating the shared biological slope assumption across sites.",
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
        description="BARTharm-style 32-tree nonlinear acquisition-physics (IQM) drift with age-motion coupling and within-site software heterogeneity.",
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
        description="Lifespan network dedifferentiation where true biological correlation weakens with age (0.72 -> 0.18) under site covariance rotations.",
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
        description="Mixed non-neuroimaging tabular domains combining strictly positive LogNormal, bounded [0, 1] logistic-normal, and zero-inflated features.",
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
        description="Traveling-subjects design where every subject is scanned across all 4 sites, split strictly by unseen test subjects for 1-NN fingerprinting.",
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
        description="Strictly nested longitudinal cohort (subject subset of site, 3 visits) with individual random slopes and AD vs. CN atrophy progression.",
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
        description="Clinical longitudinal cohort with continuous irregular visit times, 35% mid-study scanner upgrades, and severity-driven informative dropout.",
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
    "imbalanced_sites": SimulationSpec(
        name="imbalanced_sites",
        description="Hub-and-spoke multi-center consortium (n=160 down to n=4 across 7 sites) nested under 3 parent scanner vendors with SHASH skewness.",
        n_sites=7,
        n_features=16,
        n_train_per_site=(160, 90, 50, 28, 14, 7, 4),
        n_test_per_site=35,
        n_vendors=3,
        vendor_shift_sd=0.9,
        age_overlap="partial",
        site_shash_eps_sd=0.35,
        site_shash_log_delta_sd=0.14,
    ),
    "sparse_artifacts": SimulationSpec(
        name="sparse_artifacts",
        description="Localized site effects on 40% of features (60% strictly site-free), multi-order feature scales (10^4 span), and near-collinear feature pairs.",
        n_sites=5,
        n_features=20,
        n_train_per_site=60,
        n_test_per_site=40,
        site_affected_feature_frac=0.40,
        feature_scale_log10_sd=2.0,
        collinear_feature_pairs=3,
        site_shift_sd=1.6,
        site_cov_rot=0.50,
    ),
    "dirty_qc": SimulationSpec(
        name="dirty_qc",
        description="Messy real-world registry with 4% +/-6 SD gross QC spikes, 4% mislabeled site IDs, 5-year binned ages, and an unobserved biological confounder.",
        n_sites=5,
        n_features=16,
        n_train_per_site=70,
        n_test_per_site=45,
        qc_outlier_frac=0.04,
        qc_outlier_sd=6.0,
        site_mislabel_frac=0.04,
        age_bin_width=5.0,
        unobserved_confounder_sd=0.8,
        site_shash_eps_sd=0.25,
    ),
    "multimodal_subtypes": SimulationSpec(
        name="multimodal_subtypes",
        description="Three unobserved biological subpopulations (multimodality) combined with biological heteroscedasticity and 5% limit-of-detection left-censoring.",
        n_sites=5,
        n_features=16,
        n_train_per_site=80,
        n_test_per_site=50,
        n_subtypes=3,
        subtype_sep=2.0,
        heteroscedastic=True,
        lod_quantile=0.05,
        site_shash_eps_sd=0.30,
    ),
    "hierarchical_small_n": SimulationSpec(
        name="hierarchical_small_n",
        description="Hub-and-spoke consortium (n=100, 80, and tiny n=6 sites) nested under 3 scanner vendors sharing strong covariance rotations, plus 3 held-out unseen sites from known vendors for testing Hierarchical BW-OT and zero-shot parent fallback.",
        n_sites=9,
        n_features=16,
        n_train_per_site=(100, 100, 100, 80, 80, 80, 6, 6, 6),
        n_test_per_site=50,
        n_unseen_sites=3,
        n_unseen_per_site=50,
        n_vendors=3,
        vendor_shift_sd=1.4,
        vendor_log_scale_sd=0.38,
        vendor_cov_rot=0.95,
        site_shift_sd=0.45,
        site_log_scale_sd=0.08,
        site_cov_rot=0.10,
        age_overlap="partial",
        nonlinear_age=True,
    ),
    "crossed_multibatch": SimulationSpec(
        name="crossed_multibatch",
        description="Crossed multi-batch cohort (3 vendors x 2 head coils x 4 hospitals) with covariance rotations on vendor and coil and mean-only shifts on site_id for testing joint additive mean + covariance-gated BW-OT.",
        n_sites=4,
        n_features=12,
        n_train_per_site=120,
        n_test_per_site=60,
        n_vendors=3,
        vendor_shift_sd=1.1,
        vendor_log_scale_sd=0.35,
        vendor_cov_rot=0.80,
        vendor_crossed=True,
        n_coils=2,
        coil_shift_sd=0.75,
        coil_log_scale_sd=0.25,
        coil_cov_rot=0.50,
        site_shift_sd=0.65,
        site_log_scale_sd=0.0,
        site_cov_rot=0.0,
        age_overlap="partial",
        nonlinear_age=True,
    ),
    "unseen_iqm_sparse": SimulationSpec(
        name="unseen_iqm_sparse",
        description="Nonlinear acquisition-physics (IQM) drift affecting 50% of features (50% strictly clean), age-motion coupling, and 3 held-out unseen sites for testing P3.1 zero-shot IQM removal, FWL biological protection, and SVD-GCV null-feature immunity.",
        n_sites=6,
        n_features=16,
        n_train_per_site=70,
        n_test_per_site=40,
        n_unseen_sites=3,
        n_unseen_per_site=50,
        bart_iqm_drift=True,
        bart_leaf_scale=1.8,
        site_affected_feature_frac=0.50,
        site_shift_sd=0.20,
        site_log_scale_sd=0.08,
        site_cov_rot=0.15,
        age_overlap="partial",
        nonlinear_age=True,
    ),
    "small_site_shrinkage": replace(
        _SMALL_SITE,
        name="small_site_shrinkage",
        description="Five sites of n=200 and one site of n=3 with small mean offsets (SD 0.3) testing empirical Bayes shrinkage of the site mean.",
    ),
    "small_site_heteroscedastic": replace(
        _SMALL_SITE,
        name="small_site_heteroscedastic",
        description="The small_site_shrinkage cohort with age- and sex-dependent biological variance, for models with a heteroscedastic stage.",
        heteroscedastic=True,
    ),
    "small_site_skewed": replace(
        _SMALL_SITE,
        name="small_site_skewed",
        description="The small_site_shrinkage cohort with skewed, heavy-tailed SHASH biology, for models with a quantile stage.",
        bio_shash_eps=0.5,
        bio_shash_delta=0.8,
    ),
    "small_site_crossed": replace(
        _SMALL_SITE,
        name="small_site_crossed",
        description="The small_site_shrinkage cohort crossed with 2 head coils (mean offset SD 1) testing coil removal at a site with few rows.",
        n_coils=2,
        coil_shift_sd=1.0,
    ),
    "small_site_crossed_parents": replace(
        _SMALL_SITE,
        name="small_site_crossed_parents",
        description="The small_site_crossed cohort with sites nested under 2 scanner vendors, for a crossed batch column that has a parent column.",
        n_coils=2,
        coil_shift_sd=1.0,
        n_vendors=2,
        vendor_shift_sd=1.0,
        vendor_log_scale_sd=0.0,
    ),
}


def list_simulation_presets() -> list[str]:
    """Return sorted names of all built-in simulation presets accepted by `simulate_cohort()`."""
    return sorted(SIMULATION_PRESETS.keys())


def describe_simulation_presets() -> dict[str, str]:
    """Return an ordered mapping of `{preset_name: description}` for all built-in simulation presets."""
    return {name: SIMULATION_PRESETS[name].description for name in list_simulation_presets()}


def _simulate_cross_sectional(spec: SimulationSpec, rng: np.random.Generator) -> SimulatedCohort:
    p = spec.n_features
    fcols = [f"feat_{j}" for j in range(p)]

    train_counts = _resolve_site_counts(
        spec.n_train_per_site, spec.n_sites, imbalance=spec.site_size_imbalance
    )
    test_counts = _resolve_site_counts(spec.n_test_per_site, spec.n_sites, imbalance=0.0)

    n_aff = (
        p
        if spec.site_affected_feature_frac >= 1.0
        else max(1, min(p, int(round(p * spec.site_affected_feature_frac))))
    )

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

    # Biological mean, scale, SHASH, unobserved confounder, and latent subtype trajectories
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

    w_unobs = (
        rng.normal(0.0, spec.unobserved_confounder_sd, size=p)
        if spec.unobserved_confounder_sd > 0.0
        else np.zeros(p)
    )
    subtype_centers = np.zeros((max(1, spec.n_subtypes), p), dtype=np.float64)
    if spec.n_subtypes > 1:
        raw_centers = rng.normal(0.0, spec.subtype_sep * 0.55, size=(spec.n_subtypes, p))
        subtype_centers = raw_centers - np.mean(raw_centers, axis=0, keepdims=True)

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

    # Hierarchical or crossed vendor effects (optional) + crossed coil effects (optional)
    site_names = [f"Site_{s}" for s in range(spec.n_sites)]
    unseen_site_names = [f"Unseen_{u}" for u in range(max(0, int(spec.n_unseen_sites)))]
    all_site_names = site_names + unseen_site_names

    vendor_mu: list[np.ndarray] = []
    vendor_log_sd: list[np.ndarray] = []
    vendor_rots: list[np.ndarray] = []
    if spec.n_vendors > 0:
        for _ in range(spec.n_vendors):
            v_m = rng.normal(0.0, spec.vendor_shift_sd, size=p)
            v_s = rng.normal(0.0, spec.vendor_log_scale_sd, size=p)
            v_m[n_aff:] = 0.0
            v_s[n_aff:] = 0.0
            vendor_mu.append(v_m)
            vendor_log_sd.append(v_s)
            v_rot = np.eye(p, dtype=np.float64)
            if spec.vendor_cov_rot > 0.0:
                v_rot[:n_aff, :n_aff] = _unit_row_spd_rotation(rng, n_aff, spec.vendor_cov_rot)
            vendor_rots.append(v_rot)

    coil_mu: list[np.ndarray] = []
    coil_log_sd: list[np.ndarray] = []
    coil_rots: list[np.ndarray] = []
    if spec.n_coils > 0:
        for _ in range(spec.n_coils):
            c_m = rng.normal(0.0, spec.coil_shift_sd, size=p)
            c_s = rng.normal(0.0, spec.coil_log_scale_sd, size=p)
            c_m[n_aff:] = 0.0
            c_s[n_aff:] = 0.0
            coil_mu.append(c_m)
            coil_log_sd.append(c_s)
            c_rot = np.eye(p, dtype=np.float64)
            if spec.coil_cov_rot > 0.0:
                c_rot[:n_aff, :n_aff] = _unit_row_spd_rotation(rng, n_aff, spec.coil_cov_rot)
            coil_rots.append(c_rot)

    site_params: dict[str, dict[str, np.ndarray]] = {}
    site_to_vendor: dict[str, str] = {}
    for s_idx, s_name in enumerate(all_site_names):
        mu_s = rng.normal(0.0, spec.site_shift_sd, size=p)
        log_sig_s = rng.normal(0.0, spec.site_log_scale_sd, size=p)
        beta_slp_s = rng.normal(0.0, spec.site_age_slope_sd, size=p)
        eps_s = rng.normal(0.0, spec.site_shash_eps_sd, size=p)
        log_del_s = rng.normal(0.0, spec.site_shash_log_delta_sd, size=p)

        rot_s = np.eye(p, dtype=np.float64)
        rot_s[:n_aff, :n_aff] = _unit_row_spd_rotation(rng, n_aff, spec.site_cov_rot)

        if spec.n_vendors > 0 and not spec.vendor_crossed:
            v_idx = s_idx % spec.n_vendors
            site_to_vendor[s_name] = f"Vendor_{v_idx}"
            mu_s = mu_s + vendor_mu[v_idx]
            log_sig_s = log_sig_s + vendor_log_sd[v_idx]
            if spec.vendor_cov_rot > 0.0:
                rot_s = rot_s @ vendor_rots[v_idx]

        # Enforce exact site-free clean features when site_affected_feature_frac < 1.0
        mu_s[n_aff:] = 0.0
        log_sig_s[n_aff:] = 0.0
        beta_slp_s[n_aff:] = 0.0
        eps_s[n_aff:] = 0.0
        log_del_s[n_aff:] = 0.0

        site_params[s_name] = {
            "mu": mu_s,
            "sigma": np.exp(log_sig_s),
            "beta_slope": beta_slp_s,
            "eps": eps_s,
            "delta_mult": np.exp(log_del_s),
            "rot": rot_s,
        }

    age_parts: list[np.ndarray] = []
    sex_parts: list[np.ndarray] = []
    dx_parts: list[np.ndarray] = []
    site_parts: list[np.ndarray] = []
    vendor_parts: list[np.ndarray] = []
    coil_parts: list[np.ndarray] = []
    split_parts: list[np.ndarray] = []  # 0=train, 1=test, 2=unseen
    z_parts: list[np.ndarray] = []
    x_true_parts: list[np.ndarray] = []
    x_obs_parts: list[np.ndarray] = []
    iqm_parts: list[np.ndarray] = []
    unobs_parts: list[np.ndarray] = []
    subtype_parts: list[np.ndarray] = []
    is_pat_te_parts: list[np.ndarray] = []
    out_mask_te_parts: list[np.ndarray] = []

    iqm_cols = ["snr", "cnr", "motion_fd", "field_t", "sw_drift"]
    seen_snr_mu = np.linspace(18.0, 34.0, spec.n_sites)
    seen_cnr_mu = np.linspace(2.2, 4.4, spec.n_sites)
    seen_field = np.array([1.5 if s % 2 == 0 else 3.0 for s in range(spec.n_sites)])
    if unseen_site_names:
        # Held-out unseen scanners span the same physical acquisition range as seen scanners
        n_un = len(unseen_site_names)
        un_snr_mu = np.linspace(19.0, 33.0, n_un)
        un_cnr_mu = np.linspace(2.3, 4.3, n_un)
        un_field = np.array([1.5 if u % 2 == 0 else 3.0 for u in range(n_un)])
        site_snr_mu = np.concatenate([seen_snr_mu, un_snr_mu])
        site_cnr_mu = np.concatenate([seen_cnr_mu, un_cnr_mu])
        site_field = np.concatenate([seen_field, un_field])
    else:
        site_snr_mu = seen_snr_mu
        site_cnr_mu = seen_cnr_mu
        site_field = seen_field

    for s_idx, s_name in enumerate(all_site_names):
        is_unseen_site = s_idx >= spec.n_sites
        if is_unseen_site:
            n_tr = 0
            n_te = int(spec.n_unseen_per_site)
            n_tot = n_te
            age_idx = s_idx % max(1, spec.n_sites)
        else:
            n_tr = train_counts[s_idx]
            n_te = test_counts[s_idx]
            n_tot = n_tr + n_te
            age_idx = s_idx

        age_lo, age_hi = _site_age_range(age_idx, spec.n_sites, spec.age_overlap)
        age = rng.uniform(age_lo, age_hi, size=n_tot)
        age_z = (age - 47.0) / 19.0
        age_norm = np.clip((age - 12.0) / 70.0, 0.0, 1.0)

        p_female = 0.5 if spec.age_overlap == "full" else float(np.clip(0.68 - 0.12 * age_idx, 0.28, 0.72))
        sex = rng.choice(["F", "M"], size=n_tot, p=[p_female, 1.0 - p_female])
        sex_num = (sex == "M").astype(np.float64)

        dx_eff = np.zeros((n_tot, p), dtype=np.float64)
        dx_arr: np.ndarray = np.zeros(n_tot, dtype=np.int64)
        if spec.include_dx == "binary":
            p_dx = 0.45 if spec.age_overlap == "full" else float(np.clip(0.25 + 0.12 * age_idx, 0.2, 0.7))
            dx_arr = rng.binomial(1, p_dx, size=n_tot)
            dx_eff = dx_arr[:, None] * w_dx_bin
        elif spec.include_dx == "multiclass":
            frac_s = age_idx / max(spec.n_sites - 1, 1)
            probs = np.array([0.65 - 0.50 * frac_s, 0.25 + 0.10 * frac_s, 0.10 + 0.40 * frac_s])
            probs /= probs.sum()
            dx_arr = rng.choice(["CN", "MCI", "AD"], size=n_tot, p=probs)
            dx_eff = np.vstack([dx_mc_map[str(d)] for d in dx_arr])

        # Optional unobserved biological confounder (differs across sites, omitted from covar_cols)
        u_site_shift = 0.45 * (age_idx - 0.5 * (spec.n_sites - 1)) if spec.n_sites > 1 else 0.0
        u_unobs = rng.normal(u_site_shift, 1.0, size=n_tot) if spec.unobserved_confounder_sd > 0.0 else np.zeros(n_tot)
        unobs_eff = u_unobs[:, None] * w_unobs

        # Optional latent biological subpopulations (multimodality)
        if spec.n_subtypes > 1:
            sub_ids = rng.integers(0, spec.n_subtypes, size=n_tot)
            sub_eff = subtype_centers[sub_ids]
        else:
            sub_ids = np.zeros(n_tot, dtype=np.int64)
            sub_eff = np.zeros((n_tot, p), dtype=np.float64)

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

        # Inject sparse clinical extreme-tail anomalies strictly into test patients (seen sites)
        is_pat_te = np.zeros(n_te, dtype=bool)
        out_mask_te = np.zeros((n_te, p), dtype=bool)
        if (not is_unseen_site) and spec.patient_frac > 0.0:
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
            + unobs_eff
            + sub_eff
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

        # Site-distorted observation (+ optional crossed vendor / coil distortions)
        sp = site_params[s_name]
        z_site = z_lat @ sp["rot"].T
        extra_mu = np.zeros((n_tot, p), dtype=np.float64)
        extra_sigma = np.ones((n_tot, p), dtype=np.float64)

        if spec.n_vendors > 0 and spec.vendor_crossed:
            v_ids = rng.integers(0, spec.n_vendors, size=n_tot)
            vendor_arr_s = np.array([f"Vendor_{v}" for v in v_ids])
            for v_i in range(spec.n_vendors):
                mv = v_ids == v_i
                if np.any(mv):
                    if spec.vendor_cov_rot > 0.0:
                        z_site[mv] = z_site[mv] @ vendor_rots[v_i].T
                    extra_sigma[mv] *= np.exp(vendor_log_sd[v_i])[None, :]
                    extra_mu[mv] += vendor_mu[v_i][None, :]
            vendor_parts.append(vendor_arr_s)
        elif spec.n_vendors > 0:
            vendor_parts.append(np.full(n_tot, site_to_vendor[s_name]))

        if spec.n_coils > 0:
            c_ids = rng.integers(0, spec.n_coils, size=n_tot)
            if spec.coil_site_imbalance > 0.0:
                c_ids[rng.random(n_tot) < spec.coil_site_imbalance] = s_idx % spec.n_coils
            coil_arr_s = np.array([f"Coil_{c}" for c in c_ids])
            for c_i in range(spec.n_coils):
                mc = c_ids == c_i
                if np.any(mc):
                    if spec.coil_cov_rot > 0.0:
                        z_site[mc] = z_site[mc] @ coil_rots[c_i].T
                    extra_sigma[mc] *= np.exp(coil_log_sd[c_i])[None, :]
                    extra_mu[mc] += coil_mu[c_i][None, :]
            coil_parts.append(coil_arr_s)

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
            + extra_mu
            + age_z[:, None] * sp["beta_slope"][None, :]
            + (sigma_bio * sp["sigma"][None, :] * extra_sigma) * w_obs
        )

        if spec.bart_iqm_drift:
            snr = rng.normal(site_snr_mu[s_idx], 3.0, size=n_tot)
            cnr = rng.normal(site_cnr_mu[s_idx], 0.45, size=n_tot)
            motion_fd = np.exp(-1.5 + 0.35 * age_z + 0.25 * (s_idx - 2) + rng.normal(0.0, 0.35, size=n_tot))
            field_t = np.full(n_tot, site_field[s_idx], dtype=np.float64)
            sw_drift = rng.normal(0.0, 1.0, size=n_tot) + 0.6 * (rng.random(n_tot) > 0.5).astype(np.float64)
            iqm_parts.append(np.column_stack([snr, cnr, motion_fd, field_t, sw_drift]))

        if is_unseen_site:
            split_code = np.full(n_tot, 2, dtype=np.int64)
        else:
            split_code = np.ones(n_tot, dtype=np.int64)
            split_code[:n_tr] = 0
        age_parts.append(age)
        sex_parts.append(sex)
        dx_parts.append(dx_arr)
        site_parts.append(np.full(n_tot, s_name))
        split_parts.append(split_code)
        z_parts.append(z_lat)
        x_true_parts.append(x_true)
        x_obs_parts.append(x_obs)
        unobs_parts.append(u_unobs)
        subtype_parts.append(sub_ids)
        if not is_unseen_site:
            is_pat_te_parts.append(is_pat_te)
            out_mask_te_parts.append(out_mask_te)

    age_all = np.concatenate(age_parts)
    age_z_all = (age_all - 47.0) / 19.0
    sex_all = np.concatenate(sex_parts)
    site_true_all = np.concatenate(site_parts)
    split_all = np.concatenate(split_parts)
    is_tr_all = split_all == 0
    is_te_all = split_all == 1
    is_unseen_all = split_all == 2
    z_all = np.vstack(z_parts)
    x_true_all = np.vstack(x_true_parts)
    x_obs_all = np.vstack(x_obs_parts)

    meta: dict[str, Any] = {
        "site_train_counts": dict(zip(site_names, train_counts, strict=True)),
        "site_test_counts": dict(zip(site_names, test_counts, strict=True)),
    }
    if unseen_site_names:
        meta["unseen_site_names"] = unseen_site_names
    if n_aff < p:
        meta["affected_feature_cols"] = fcols[:n_aff]
        meta["clean_feature_cols"] = fcols[n_aff:]
    if spec.n_vendors > 0:
        meta["vendor_col"] = "vendor"
    if spec.n_coils > 0:
        meta["coil_col"] = "coil"
    if spec.unobserved_confounder_sd > 0.0:
        unobs_all = np.concatenate(unobs_parts)
        meta["unobserved_confounder_train"] = unobs_all[is_tr_all]
        meta["unobserved_confounder_test"] = unobs_all[is_te_all]
    if spec.n_subtypes > 1:
        sub_all = np.concatenate(subtype_parts)
        meta["subtype_train"] = sub_all[is_tr_all]
        meta["subtype_test"] = sub_all[is_te_all]

    if spec.bart_iqm_drift:
        iqm_all = np.vstack(iqm_parts)
        u_tree = np.column_stack([iqm_all, age_z_all])
        bart_shift = _eval_bart_tree_ensemble(rng, u_tree, p, n_trees=32, leaf_scale=spec.bart_leaf_scale)
        bart_shift[:, n_aff:] = 0.0
        x_obs_all = x_obs_all + bart_shift
        meta["iqm_cols"] = iqm_cols
    else:
        iqm_all = None

    # True batch offsets. The linear feature changes below also apply to them.
    true_shifts = {"site_shifts": pd.DataFrame({s: site_params[s]["mu"] for s in all_site_names}).T}
    if spec.n_vendors > 0:
        true_shifts["vendor_shifts"] = pd.DataFrame({f"Vendor_{v}": m for v, m in enumerate(vendor_mu)}).T
    if spec.n_coils > 0:
        true_shifts["coil_shifts"] = pd.DataFrame({f"Coil_{c}": m for c, m in enumerate(coil_mu)}).T
    for table in true_shifts.values():
        table.columns = pd.Index(fcols)

    # Optional near-collinear feature pairs (kept within affected block to preserve clean features)
    if spec.collinear_feature_pairs > 0:
        pool_size = n_aff if n_aff >= 2 else p
        n_pairs = min(spec.collinear_feature_pairs, pool_size // 2)
        for j in range(n_pairs):
            src = j
            dst = pool_size - 1 - j
            x_true_all[:, dst] = 0.985 * x_true_all[:, src] + 0.05 * x_true_all[:, dst]
            x_obs_all[:, dst] = 0.985 * x_obs_all[:, src] + 0.05 * x_obs_all[:, dst]
            for table in true_shifts.values():
                table[fcols[dst]] = 0.985 * table[fcols[src]] + 0.05 * table[fcols[dst]]

    x_true_all, x_obs_all, dom_meta = _apply_domain_mapping(
        rng, x_true_all, x_obs_all, age_z_all, spec.domain
    )
    meta.update(dom_meta)

    # Optional extreme mixed feature scales (spanning multiple orders of magnitude)
    if spec.feature_scale_log10_sd > 0.0 and spec.domain in ("continuous", "positive"):
        scales = 10.0 ** rng.uniform(-spec.feature_scale_log10_sd, spec.feature_scale_log10_sd, size=p)
        x_true_all = x_true_all * scales[None, :]
        x_obs_all = x_obs_all * scales[None, :]
        true_shifts = {key: table * scales for key, table in true_shifts.items()}
        meta["feature_scales"] = scales
    if spec.domain == "continuous":
        meta.update(true_shifts)

    # Optional gross QC / technical outliers injected strictly into x_obs (x_true remains clean)
    if spec.qc_outlier_frac > 0.0:
        n_all = len(x_obs_all)
        site_odd = np.array([int(s.split("_")[1]) % 2 == 1 for s in site_true_all], dtype=bool)
        row_probs = np.where(site_odd, 1.5 * spec.qc_outlier_frac, 0.5 * spec.qc_outlier_frac)
        row_probs = np.clip(row_probs, 0.0, 0.5)
        qc_mask = rng.random(n_all) < row_probs
        if np.any(qc_mask):
            feat_sd = np.maximum(np.std(x_obs_all, axis=0), 1e-6)
            n_qc = int(np.sum(qc_mask))
            signs = rng.choice([-1.0, 1.0], size=(n_qc, p))
            mags = rng.uniform(0.75 * spec.qc_outlier_sd, 1.25 * spec.qc_outlier_sd, size=(n_qc, p))
            x_obs_all[qc_mask] = x_obs_all[qc_mask] + signs * mags * feat_sd[None, :]
        meta["qc_outlier_mask_train"] = qc_mask[is_tr_all]
        meta["qc_outlier_mask_test"] = qc_mask[is_te_all]

    # Optional limit-of-detection (LOD) left-censoring on observed features
    if spec.lod_quantile > 0.0:
        lod_floors = np.quantile(x_obs_all, spec.lod_quantile, axis=0)
        x_obs_all = np.maximum(x_obs_all, lod_floors[None, :])
        meta["lod_floors"] = lod_floors

    # Optional coarse age discretization and site mislabeling on observed metadata columns
    age_obs = (
        np.round(age_all / spec.age_bin_width) * spec.age_bin_width
        if spec.age_bin_width > 0.0
        else age_all
    )
    site_obs = site_true_all.copy()
    if spec.site_mislabel_frac > 0.0 and spec.n_sites > 1:
        flip_mask = (rng.random(len(site_obs)) < spec.site_mislabel_frac) & (~is_unseen_all)
        for idx in np.where(flip_mask)[0]:
            others = [s for s in site_names if s != site_obs[idx]]
            site_obs[idx] = str(rng.choice(others))
        meta["true_site_train"] = site_true_all[is_tr_all]
        meta["true_site_test"] = site_true_all[is_te_all]

    df_all = pd.DataFrame(x_obs_all, columns=fcols)
    df_all["site_id"] = site_obs
    if spec.n_vendors > 0:
        df_all["vendor"] = np.concatenate(vendor_parts)
    if spec.n_coils > 0:
        df_all["coil"] = np.concatenate(coil_parts)
    df_all["age"] = age_obs
    df_all["sex"] = sex_all
    covar_cols = ["age", "sex"]
    spline_cols = ["age"] if spec.nonlinear_age else []

    if spec.include_dx != "none":
        dx_col = "dx_group" if spec.include_dx == "multiclass" else "dx"
        df_all[dx_col] = np.concatenate(dx_parts)
        covar_cols.append(dx_col)

    nuisance_cols_out: list[str] = []
    if iqm_all is not None:
        for k, col in enumerate(iqm_cols):
            df_all[col] = iqm_all[:, k]
        nuisance_cols_out = list(iqm_cols)

    z_te = z_all[is_te_all]
    maha_te = np.sqrt(np.einsum("ij,jk,ik->i", z_te, bio_prec, z_te))

    unseen_df_out = df_all.loc[is_unseen_all].reset_index(drop=True) if np.any(is_unseen_all) else None
    x_true_unseen_out = x_true_all[is_unseen_all] if np.any(is_unseen_all) else None

    return SimulatedCohort(
        name=spec.name or f"sim_{spec.design}",
        spec=spec,
        train_df=df_all.loc[is_tr_all].reset_index(drop=True),
        test_df=df_all.loc[is_te_all].reset_index(drop=True),
        x_true_train=x_true_all[is_tr_all],
        x_true_test=x_true_all[is_te_all],
        feature_cols=fcols,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        nuisance_cols=nuisance_cols_out,
        unseen_df=unseen_df_out,
        x_true_unseen=x_true_unseen_out,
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
    n_aff = (
        p
        if spec.site_affected_feature_frac >= 1.0
        else max(1, min(p, int(round(p * spec.site_affected_feature_frac))))
    )

    site_shifts: dict[str, np.ndarray] = {}
    site_scales: dict[str, np.ndarray] = {}
    site_rots: dict[str, np.ndarray] = {}
    site_eps: dict[str, np.ndarray] = {}
    site_dmult: dict[str, np.ndarray] = {}
    site_to_vendor: dict[str, str] = {}

    vendor_mu = [rng.normal(0.0, spec.vendor_shift_sd, size=p) for _ in range(spec.n_vendors)]
    for v_m in vendor_mu:
        v_m[n_aff:] = 0.0

    for s_idx, s_name in enumerate(site_names):
        sh = rng.normal(0.0, spec.site_shift_sd, size=p)
        lsc = rng.normal(0.0, spec.site_log_scale_sd, size=p)
        ep = rng.normal(0.0, spec.site_shash_eps_sd, size=p)
        ld = rng.normal(0.0, spec.site_shash_log_delta_sd, size=p)
        if spec.n_vendors > 0:
            v_idx = s_idx % spec.n_vendors
            site_to_vendor[s_name] = f"Vendor_{v_idx}"
            sh = sh + vendor_mu[v_idx]
        sh[n_aff:] = 0.0
        lsc[n_aff:] = 0.0
        ep[n_aff:] = 0.0
        ld[n_aff:] = 0.0
        rot = np.eye(p, dtype=np.float64)
        rot[:n_aff, :n_aff] = _unit_row_spd_rotation(rng, n_aff, spec.site_cov_rot)
        site_shifts[s_name] = sh
        site_scales[s_name] = np.exp(lsc)
        site_rots[s_name] = rot
        site_eps[s_name] = ep
        site_dmult[s_name] = np.exp(ld)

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

    # Optional per-site subject counts for nested/upgrades designs
    subj_base_sites: list[int]
    if spec.design != "longitudinal_crossed" and (
        spec.n_subjects_per_site is not None or spec.site_size_imbalance > 0.0
    ):
        if spec.n_subjects_per_site is not None:
            per_site_subjs = _resolve_site_counts(spec.n_subjects_per_site, spec.n_sites)
        else:
            avg_s = max(2, spec.n_subjects // max(1, spec.n_sites))
            per_site_subjs = _resolve_site_counts(
                avg_s, spec.n_sites, imbalance=spec.site_size_imbalance
            )
        subj_base_sites = [s_i for s_i, cnt in enumerate(per_site_subjs) for _ in range(cnt)]
        rng.shuffle(subj_base_sites)
        n_total_subjects = len(subj_base_sites)
    else:
        n_total_subjects = spec.n_subjects
        subj_base_sites = [i % spec.n_sites for i in range(n_total_subjects)]

    n_train_subj = max(1, int(round(n_total_subjects * spec.train_subject_frac)))
    tr_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    x_true_tr: list[np.ndarray] = []
    x_true_te: list[np.ndarray] = []

    if spec.design == "longitudinal_crossed":
        subj_traits = rng.normal(0.0, 1.4, size=(n_total_subjects, p))
        subj_ages = rng.uniform(22.0, 68.0, size=n_total_subjects)
        w_age = rng.normal(0.0, 0.35, size=p)
        for i in range(n_total_subjects):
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
                if spec.n_vendors > 0:
                    row["vendor"] = site_to_vendor[s_name]
                row["age"] = float(subj_ages[i])
                if i < n_train_subj:
                    tr_rows.append(row)
                    x_true_tr.append(x_t)
                else:
                    te_rows.append(row)
                    x_true_te.append(x_t)

        tr_df = pd.DataFrame(tr_rows)
        te_df = pd.DataFrame(te_rows)
        xt_tr_arr = np.vstack(x_true_tr)
        xt_te_arr = np.vstack(x_true_te)
        meta_c: dict[str, Any] = {}
        if spec.n_vendors > 0:
            meta_c["vendor_col"] = "vendor"
        if n_aff < p:
            meta_c["affected_feature_cols"] = fcols[:n_aff]
            meta_c["clean_feature_cols"] = fcols[n_aff:]
        return SimulatedCohort(
            name=spec.name or "sim_longitudinal_crossed",
            spec=spec,
            train_df=tr_df,
            test_df=te_df,
            x_true_train=xt_tr_arr,
            x_true_test=xt_te_arr,
            feature_cols=fcols,
            covar_cols=["age"],
            spline_cols=[],
            subject_col="subject_id",
            bio_corr=bio_corr,
            metadata=meta_c,
        )

    # Nested or mid-study scanner upgrades longitudinal cohort
    base_slope = rng.uniform(-0.20, -0.05, size=p)
    ad_baseline = rng.uniform(-0.90, -0.45, size=p)
    ad_extra_slope = rng.uniform(-0.24, -0.10, size=p)

    for i in range(n_total_subjects):
        base_s = subj_base_sites[i]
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
                else int(
                    rng.choice(
                        [max(2, spec.visits_per_subject), max(3, spec.visits_per_subject + 1)],
                        p=[0.55, 0.45],
                    )
                )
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
            if spec.n_vendors > 0:
                row["vendor"] = site_to_vendor[s_name]
            row["time"] = float(t)
            if spec.include_dx != "none":
                row["dx"] = dx_label
            if i < n_train_subj:
                tr_rows.append(row)
                x_true_tr.append(x_t)
            else:
                te_rows.append(row)
                x_true_te.append(x_t)

    tr_df = pd.DataFrame(tr_rows)
    te_df = pd.DataFrame(te_rows)
    xt_tr_arr = np.vstack(x_true_tr)
    xt_te_arr = np.vstack(x_true_te)

    meta_l: dict[str, Any] = {}
    if spec.n_vendors > 0:
        meta_l["vendor_col"] = "vendor"
    if n_aff < p:
        meta_l["affected_feature_cols"] = fcols[:n_aff]
        meta_l["clean_feature_cols"] = fcols[n_aff:]
    if spec.feature_scale_log10_sd > 0.0:
        scales = 10.0 ** rng.uniform(-spec.feature_scale_log10_sd, spec.feature_scale_log10_sd, size=p)
        tr_df[fcols] = tr_df[fcols].to_numpy(dtype=np.float64) * scales[None, :]
        te_df[fcols] = te_df[fcols].to_numpy(dtype=np.float64) * scales[None, :]
        xt_tr_arr = xt_tr_arr * scales[None, :]
        xt_te_arr = xt_te_arr * scales[None, :]
        meta_l["feature_scales"] = scales

    covar_cols = ["time", "dx"] if spec.include_dx != "none" else ["time"]
    return SimulatedCohort(
        name=spec.name or f"sim_{spec.design}",
        spec=spec,
        train_df=tr_df,
        test_df=te_df,
        x_true_train=xt_tr_arr,
        x_true_test=xt_te_arr,
        feature_cols=fcols,
        covar_cols=covar_cols,
        spline_cols=[],
        subject_col="subject_id",
        random_slope_col="time",
        bio_corr=bio_corr,
        metadata=meta_l,
    )


def _coerce_count_override(val: Any) -> int | tuple[int, ...]:
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (Sequence, np.ndarray)) and not isinstance(val, (str, bytes)):
        return tuple(int(v) for v in val)
    raise TypeError(f"Expected int or sequence of ints for per-site counts; got {type(val)!r}.")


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
        `n_train_per_site=[160, 80, 30, 10, 5]`, `site_size_imbalance=1.0`,
        `site_affected_feature_frac=0.4`, `qc_outlier_frac=0.04`, `n_vendors=3`,
        `age_overlap="disjoint"`, `heteroscedastic=True`, `bart_iqm_drift=True`, `seed=123`).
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

    norm_overrides = dict(overrides)
    for count_key in ("n_train_per_site", "n_test_per_site"):
        if count_key in norm_overrides:
            coerced = _coerce_count_override(norm_overrides[count_key])
            norm_overrides[count_key] = coerced
            if isinstance(coerced, tuple) and "n_sites" not in norm_overrides:
                norm_overrides["n_sites"] = len(coerced)
    if "n_subjects_per_site" in norm_overrides and norm_overrides["n_subjects_per_site"] is not None:
        coerced_sub = _coerce_count_override(norm_overrides["n_subjects_per_site"])
        if not isinstance(coerced_sub, tuple):
            raise TypeError("n_subjects_per_site must be a sequence of ints or None.")
        norm_overrides["n_subjects_per_site"] = coerced_sub
        if "n_sites" not in norm_overrides:
            norm_overrides["n_sites"] = len(coerced_sub)

    spec = replace(base, **norm_overrides) if norm_overrides else base
    if spec.n_sites < 1 or spec.n_features < 1:
        raise ValueError("n_sites and n_features must both be >= 1.")
    if not (0.0 < spec.site_affected_feature_frac <= 1.0):
        raise ValueError("site_affected_feature_frac must be in (0, 1].")
    if not (0.0 <= spec.qc_outlier_frac < 1.0):
        raise ValueError("qc_outlier_frac must be in [0, 1).")
    if not (0.0 <= spec.site_mislabel_frac < 1.0):
        raise ValueError("site_mislabel_frac must be in [0, 1).")
    if not (0.0 <= spec.lod_quantile < 0.5):
        raise ValueError("lod_quantile must be in [0, 0.5).")
    if not (0.0 <= spec.coil_site_imbalance <= 1.0):
        raise ValueError("coil_site_imbalance must be in [0, 1].")
    if spec.n_subtypes < 1:
        raise ValueError("n_subtypes must be >= 1.")

    rng = np.random.default_rng(spec.seed)
    if spec.design == "cross_sectional":
        return _simulate_cross_sectional(spec, rng)
    return _simulate_longitudinal(spec, rng)
