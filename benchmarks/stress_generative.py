"""Additional adversarial generative frameworks challenging `toho`'s assumptions.

Implements 4 independent non-BW-OT generative models:
  1. `generate_bart_iqm_cohort` (S1): BARTharm-style sum-of-trees nonlinear continuous-nuisance (IQM)
     scanner/motion drift, with partial nuisance-biology correlation and within-site heterogeneity.
  2. `generate_cov_drift_cohort` (S2): Covariate-varying biological covariance (lifespan network
     dedifferentiation where correlation structure R_bio(age) itself changes with age).
  3. `generate_nonnegative_domain_cohort` (S3): Strictly positive LogNormal/Gamma, bounded Beta [0, 1],
     and zero-inflated skewed features (IQMs, radiomics, omics) testing positivity/bounds distortion.
  4. `generate_irregular_longitudinal_cohort` (S4): Irregular continuous visit times, mid-study
     scanner upgrades (partially crossed/nested), and informative disease-severity dropout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StressCohort:
    """Generic container for adversarial stress-test cohorts with ground truth."""

    name: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    x_true_train: np.ndarray
    x_true_test: np.ndarray
    feature_cols: list[str]
    site_col: str = "site_id"
    covar_cols: list[str] = field(default_factory=list)
    spline_cols: list[str] = field(default_factory=list)
    subject_col: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _eval_random_tree_ensemble(
    rng: np.random.Generator,
    u_mat: np.ndarray,
    n_features: int,
    *,
    n_trees: int = 24,
    leaf_scale: float = 0.35,
) -> np.ndarray:
    """Evaluate a deterministic BART-like sum of depth-2 regression trees over continuous features."""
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
        m0 = left & (u_mat[:, f2] <= t2_l)
        m1 = left & (u_mat[:, f2] > t2_l)
        m2 = (~left) & (u_mat[:, f2] <= t2_r)
        m3 = (~left) & (u_mat[:, f2] > t2_r)
        out[m0] += leaves[0]
        out[m1] += leaves[1]
        out[m2] += leaves[2]
        out[m3] += leaves[3]
    return out


def generate_bart_iqm_cohort(
    *,
    n_sites: int = 5,
    n_train_per_site: int = 70,
    n_test_per_site: int = 50,
    n_features: int = 16,
    seed: int = 401,
) -> StressCohort:
    """S1: BARTharm-style nonlinear tree/IQM acquisition-drift cohort.

    Site/scanner effects combine categorical scanner offsets with nonlinear depth-2 tree
    interactions of continuous acquisition-physics IQMs (`snr`, `cnr`, `motion_fd`, `field_t`,
    `sw_drift`). `motion_fd` correlates with `age` (biological-nuisance coupling), and `sw_drift`
    introduces within-site protocol drift invisible to categorical `site_id`.
    """
    rng = np.random.default_rng(seed)
    fcols = [f"roi_{j}" for j in range(n_features)]
    iqm_cols = ["snr", "cnr", "motion_fd", "field_t", "sw_drift"]

    w_age = rng.normal(0.0, 0.65, size=n_features)
    w_age2 = rng.normal(0.0, 0.30, size=n_features)
    w_sex = rng.normal(0.0, 0.60, size=n_features)

    # Generate all rows together so BART split thresholds are shared across train & test
    rows_age: list[np.ndarray] = []
    rows_sex: list[np.ndarray] = []
    rows_site: list[np.ndarray] = []
    rows_iqm: list[np.ndarray] = []
    rows_is_train: list[np.ndarray] = []

    site_snr_mu = np.linspace(18.0, 34.0, n_sites)
    site_cnr_mu = np.linspace(2.2, 4.4, n_sites)
    site_field = np.array([1.5 if s % 2 == 0 else 3.0 for s in range(n_sites)])

    for s_idx in range(n_sites):
        n_tot = n_train_per_site + n_test_per_site
        age = rng.uniform(18.0, 78.0, size=n_tot)
        age_z = (age - 48.0) / 17.0
        sex = rng.choice(["F", "M"], size=n_tot)

        # Continuous IQMs: site-dependent SNR/CNR/field + age-coupled motion + within-site drift
        snr = rng.normal(site_snr_mu[s_idx], 3.0, size=n_tot)
        cnr = rng.normal(site_cnr_mu[s_idx], 0.45, size=n_tot)
        motion_fd = np.exp(-1.5 + 0.35 * age_z + 0.25 * (s_idx - 2) + rng.normal(0.0, 0.35, size=n_tot))
        field_t = np.full(n_tot, site_field[s_idx], dtype=np.float64)
        # Mid-study software drift inside each site
        sw_drift = rng.normal(0.0, 1.0, size=n_tot) + 0.6 * (rng.random(n_tot) > 0.5).astype(np.float64)

        iqm = np.column_stack([snr, cnr, motion_fd, field_t, sw_drift])
        is_tr = np.zeros(n_tot, dtype=bool)
        is_tr[:n_train_per_site] = True

        rows_age.append(age)
        rows_sex.append(sex)
        rows_site.append(np.full(n_tot, f"Scanner_{s_idx}"))
        rows_iqm.append(iqm)
        rows_is_train.append(is_tr)

    age_all = np.concatenate(rows_age)
    age_z_all = (age_all - 48.0) / 17.0
    sex_all = np.concatenate(rows_sex)
    sex_num_all = (sex_all == "M").astype(np.float64)
    site_all = np.concatenate(rows_site)
    iqm_all = np.vstack(rows_iqm)
    is_tr_all = np.concatenate(rows_is_train)

    bio = age_z_all[:, None] * w_age + (age_z_all**2 - 0.8)[:, None] * w_age2 + sex_num_all[:, None] * w_sex
    eps = rng.normal(0.0, 0.50, size=(len(age_all), n_features))
    x_true = bio + eps

    # BART-style nonlinear sum-of-trees nuisance effect driven by IQMs + age*motion interaction
    u_tree = np.column_stack([iqm_all, age_z_all])
    bart_shift = _eval_random_tree_ensemble(rng, u_tree, n_features, n_trees=32, leaf_scale=1.6)
    # Plus mild categorical site offset & scale
    cat_shifts = {f"Scanner_{s}": rng.normal(0.0, 0.8, size=n_features) for s in range(n_sites)}
    cat_scales = {f"Scanner_{s}": rng.uniform(0.8, 1.35, size=n_features) for s in range(n_sites)}
    x_obs = np.empty_like(x_true)
    for s_name, sh in cat_shifts.items():
        m = site_all == s_name
        x_obs[m] = bio[m] + eps[m] * cat_scales[s_name] + sh + bart_shift[m]

    df_all = pd.DataFrame(x_obs, columns=fcols)
    df_all["site_id"] = site_all
    df_all["age"] = age_all
    df_all["sex"] = sex_all
    for k, col in enumerate(iqm_cols):
        df_all[col] = iqm_all[:, k]

    return StressCohort(
        name="S1_bart_iqm_drift",
        train_df=df_all.loc[is_tr_all].reset_index(drop=True),
        test_df=df_all.loc[~is_tr_all].reset_index(drop=True),
        x_true_train=x_true[is_tr_all],
        x_true_test=x_true[~is_tr_all],
        feature_cols=fcols,
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        metadata={"iqm_cols": iqm_cols},
    )


def _age_varying_corr(age_norm: float, n_features: int, n_blocks: int = 4) -> np.ndarray:
    """Network dedifferentiation: strong within-module correlation in youth, weaker in older age."""
    # age_norm in [0, 1] -> within-block corr drops from 0.72 (young) to 0.18 (old)
    r_within = float(0.72 - 0.54 * np.clip(age_norm, 0.0, 1.0))
    r_between = float(0.04 + 0.14 * np.clip(age_norm, 0.0, 1.0))
    corr = np.full((n_features, n_features), r_between, dtype=np.float64)
    block = max(1, n_features // n_blocks)
    for b in range(n_blocks):
        lo = b * block
        hi = n_features if b == n_blocks - 1 else min(n_features, (b + 1) * block)
        corr[lo:hi, lo:hi] = r_within
    np.fill_diagonal(corr, 1.0)
    return corr


def generate_cov_drift_cohort(
    *,
    n_sites: int = 4,
    n_train_per_site: int = 90,
    n_test_per_site: int = 60,
    n_features: int = 12,
    seed: int = 402,
) -> StressCohort:
    """S2: Covariate-varying biological covariance (lifespan network dedifferentiation).

    Young subjects exhibit modular block correlation (r_within=0.72), while older subjects
    dedifferentiate (r_within=0.18). Sites are age-imbalanced and apply site covariance rotations.
    """
    rng = np.random.default_rng(seed)
    fcols = [f"net_{j}" for j in range(n_features)]
    w_age = rng.normal(0.0, 0.5, size=n_features)
    w_sex = rng.normal(0.0, 0.45, size=n_features)

    # Precompute Cholesky factors on 8 age bins for fast sampling
    n_age_levels = 8
    chols = [
        np.linalg.cholesky(_age_varying_corr(k / (n_age_levels - 1), n_features)) for k in range(n_age_levels)
    ]

    site_age_windows = [(18.0, 48.0), (25.0, 60.0), (38.0, 72.0), (50.0, 82.0)]
    tr_frames: list[pd.DataFrame] = []
    te_frames: list[pd.DataFrame] = []
    x_true_tr_parts: list[np.ndarray] = []
    x_true_te_parts: list[np.ndarray] = []

    for s_idx in range(n_sites):
        n_tot = n_train_per_site + n_test_per_site
        lo, hi = site_age_windows[s_idx % len(site_age_windows)]
        age = rng.uniform(lo, hi, size=n_tot)
        age_norm = np.clip((age - 18.0) / 64.0, 0.0, 1.0)
        age_z = (age - 50.0) / 18.0
        sex = rng.choice(["F", "M"], size=n_tot)
        sex_num = (sex == "M").astype(np.float64)

        bio = age_z[:, None] * w_age + sex_num[:, None] * w_sex
        eps_raw = rng.normal(0.0, 0.75, size=(n_tot, n_features))
        eps_true = np.empty_like(eps_raw)
        lvl_idx = np.clip(np.round(age_norm * (n_age_levels - 1)).astype(int), 0, n_age_levels - 1)
        for k in range(n_age_levels):
            m = lvl_idx == k
            if np.any(m):
                eps_true[m] = eps_raw[m] @ chols[k].T
        x_true = bio + eps_true

        # Site covariance rotation + shift
        mat = rng.normal(0.0, 1.0, size=(n_features, n_features)) / np.sqrt(n_features)
        rot = np.eye(n_features) + 0.45 * (mat @ mat.T)
        rot = rot / np.linalg.norm(rot, axis=1, keepdims=True)
        scale = rng.uniform(0.75, 1.4, size=n_features)
        shift = rng.normal(0.0, 1.3, size=n_features)
        x_obs = bio + (eps_true @ rot.T) * scale[None, :] + shift[None, :]

        df_s = pd.DataFrame(x_obs, columns=fcols)
        df_s["site_id"] = f"Site_{s_idx}"
        df_s["age"] = age
        df_s["sex"] = sex

        tr_frames.append(df_s.iloc[:n_train_per_site])
        te_frames.append(df_s.iloc[n_train_per_site:])
        x_true_tr_parts.append(x_true[:n_train_per_site])
        x_true_te_parts.append(x_true[n_train_per_site:])

    return StressCohort(
        name="S2_covariate_varying_cov",
        train_df=pd.concat(tr_frames, ignore_index=True),
        test_df=pd.concat(te_frames, ignore_index=True),
        x_true_train=np.vstack(x_true_tr_parts),
        x_true_test=np.vstack(x_true_te_parts),
        feature_cols=fcols,
        covar_cols=["age", "sex"],
        spline_cols=["age"],
    )


def generate_nonnegative_domain_cohort(
    *,
    n_sites: int = 4,
    n_train_per_site: int = 80,
    n_test_per_site: int = 50,
    n_pos: int = 6,
    n_bounded: int = 6,
    n_zi: int = 6,
    seed: int = 403,
) -> StressCohort:
    """S3: Positive (LogNormal/IQM), bounded [0, 1] (FA/proportion), and zero-inflated features."""
    rng = np.random.default_rng(seed)
    pos_cols = [f"pos_{j}" for j in range(n_pos)]
    bnd_cols = [f"bnd_{j}" for j in range(n_bounded)]
    zi_cols = [f"zi_{j}" for j in range(n_zi)]
    fcols = pos_cols + bnd_cols + zi_cols

    w_age_pos = rng.uniform(-0.25, 0.25, size=n_pos)
    w_age_bnd = rng.uniform(-0.45, 0.45, size=n_bounded)
    w_age_zi = rng.uniform(0.15, 0.45, size=n_zi)

    tr_frames: list[pd.DataFrame] = []
    te_frames: list[pd.DataFrame] = []
    x_true_tr_parts: list[np.ndarray] = []
    x_true_te_parts: list[np.ndarray] = []

    for s_idx in range(n_sites):
        n_tot = n_train_per_site + n_test_per_site
        age = rng.uniform(20.0, 80.0, size=n_tot)
        age_z = (age - 50.0) / 17.0
        sex = rng.choice(["F", "M"], size=n_tot)
        sex_num = (sex == "M").astype(np.float64)

        # 1. Strictly positive right-skewed LogNormal features (e.g., radiomics / IQMs)
        log_pos_true = (
            1.0
            + age_z[:, None] * w_age_pos
            + 0.15 * sex_num[:, None]
            + rng.normal(0.0, 0.45, size=(n_tot, n_pos))
        )
        pos_true = np.exp(log_pos_true)
        site_pos_mult = np.exp(rng.normal(0.0, 0.35, size=n_pos))
        pos_obs = pos_true * site_pos_mult[None, :] * np.exp(rng.normal(0.0, 0.12, size=(n_tot, n_pos)))

        # 2. Bounded [0, 1] logistic-normal ratio features (e.g., FA / tissue fractions)
        logit_bnd_true = -0.3 + age_z[:, None] * w_age_bnd + rng.normal(0.0, 0.65, size=(n_tot, n_bounded))
        bnd_true = 1.0 / (1.0 + np.exp(-logit_bnd_true))
        site_logit_shift = rng.normal(0.0, 0.55, size=n_bounded)
        site_logit_scale = rng.uniform(0.75, 1.35, size=n_bounded)
        bnd_obs = 1.0 / (
            1.0 + np.exp(-(logit_bnd_true * site_logit_scale[None, :] + site_logit_shift[None, :]))
        )

        # 3. Zero-inflated positive skewed features (e.g., white-matter lesion load / sparse omics)
        p_nonzero = 1.0 / (1.0 + np.exp(-(0.1 + 0.6 * age_z[:, None] - 0.1 * np.arange(n_zi)[None, :])))
        is_nz = (rng.random(size=(n_tot, n_zi)) < p_nonzero).astype(np.float64)
        zi_mag_true = np.exp(0.2 + age_z[:, None] * w_age_zi + rng.normal(0.0, 0.55, size=(n_tot, n_zi)))
        zi_true = is_nz * zi_mag_true
        site_zi_mult = np.exp(rng.normal(0.0, 0.40, size=n_zi))
        zi_obs = zi_true * site_zi_mult[None, :]

        x_true = np.hstack([pos_true, bnd_true, zi_true])
        x_obs = np.hstack([pos_obs, bnd_obs, zi_obs])

        df_s = pd.DataFrame(x_obs, columns=fcols)
        df_s["site_id"] = f"Site_{s_idx}"
        df_s["age"] = age
        df_s["sex"] = sex

        tr_frames.append(df_s.iloc[:n_train_per_site])
        te_frames.append(df_s.iloc[n_train_per_site:])
        x_true_tr_parts.append(x_true[:n_train_per_site])
        x_true_te_parts.append(x_true[n_train_per_site:])

    return StressCohort(
        name="S3_nonnegative_bounded_zi",
        train_df=pd.concat(tr_frames, ignore_index=True),
        test_df=pd.concat(te_frames, ignore_index=True),
        x_true_train=np.vstack(x_true_tr_parts),
        x_true_test=np.vstack(x_true_te_parts),
        feature_cols=fcols,
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        metadata={"pos_cols": pos_cols, "bnd_cols": bnd_cols, "zi_cols": zi_cols},
    )


def generate_irregular_longitudinal_cohort(
    *,
    n_subjects: int = 140,
    n_sites: int = 4,
    n_features: int = 10,
    upgrade_frac: float = 0.35,
    seed: int = 404,
) -> StressCohort:
    """S4: Irregular longitudinal cohort with mid-study scanner upgrades and informative dropout.

    Models ADNI/OASIS-like clinical reality:
      - Continuous irregular visit times spanning 0..4.5 years.
      - 35% of subjects undergo a mid-study scanner upgrade (partially crossed, partially nested).
      - Informative dropout: AD subjects with steeper baseline atrophy drop out after visit 2 at
        higher rates than CN subjects.
    """
    rng = np.random.default_rng(seed)
    fcols = [f"vol_{j}" for j in range(n_features)]

    base_slope = rng.uniform(-0.18, -0.05, size=n_features)
    ad_baseline = rng.uniform(-0.90, -0.45, size=n_features)
    ad_extra_slope = rng.uniform(-0.24, -0.10, size=n_features)

    # Site effects: n_sites base scanners + 1 upgraded scanner pool per half
    site_names = [f"Site_{s}" for s in range(n_sites)]
    site_shifts: dict[str, np.ndarray] = {}
    site_factors: dict[str, np.ndarray] = {}
    for s_name in site_names:
        site_shifts[s_name] = rng.normal(0.0, 1.4, size=n_features)
        mat = rng.normal(0.0, 1.0, size=(n_features, n_features)) / np.sqrt(n_features)
        rot = np.eye(n_features) + 0.35 * (mat @ mat.T)
        site_factors[s_name] = rot * rng.uniform(0.8, 1.35, size=n_features)[None, :]

    n_train_subj = int(round(n_subjects * 0.75))
    tr_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    x_true_tr: list[np.ndarray] = []
    x_true_te: list[np.ndarray] = []

    for i in range(n_subjects):
        base_s = i % n_sites
        upgraded = bool(rng.random() < upgrade_frac)
        upgrade_s = (base_s + 1) % n_sites
        is_ad = int(rng.binomial(1, 0.38 + 0.12 * (base_s % 2)))
        dx_label = "AD" if is_ad else "CN"

        subj_int = rng.normal(0.0, 1.05, size=n_features)
        subj_slope = rng.normal(0.0, 0.07, size=n_features)

        # Informative dropout: AD subjects with lower baseline drop out earlier (2 visits vs 3-4)
        severity = float(-np.mean(subj_int)) + 0.8 * is_ad
        n_visits = 2 if severity > 0.7 and rng.random() < 0.70 else int(rng.choice([3, 4], p=[0.55, 0.45]))

        # Irregular continuous visit intervals
        dt = rng.uniform(0.7, 1.6, size=n_visits - 1)
        times = np.concatenate([[0.0], np.cumsum(dt)])

        for v_idx, t in enumerate(times):
            s_name = site_names[upgrade_s] if (upgraded and v_idx >= 1) else site_names[base_s]
            bio = (
                subj_int + is_ad * ad_baseline + (base_slope + subj_slope + is_ad * ad_extra_slope) * float(t)
            )
            eps = rng.normal(0.0, 0.16, size=n_features)
            x_t = bio + eps
            x_o = bio + eps @ site_factors[s_name] + site_shifts[s_name]

            row: dict[str, Any] = {fcols[j]: float(x_o[j]) for j in range(n_features)}
            row["subject_id"] = f"S{i:03d}"
            row["site_id"] = s_name
            row["time"] = float(t)
            row["dx"] = dx_label
            if i < n_train_subj:
                tr_rows.append(row)
                x_true_tr.append(x_t)
            else:
                te_rows.append(row)
                x_true_te.append(x_t)

    return StressCohort(
        name="S4_irregular_longitudinal",
        train_df=pd.DataFrame(tr_rows),
        test_df=pd.DataFrame(te_rows),
        x_true_train=np.vstack(x_true_tr),
        x_true_test=np.vstack(x_true_te),
        feature_cols=fcols,
        covar_cols=["time", "dx"],
        subject_col="subject_id",
        metadata={"upgrade_frac": upgrade_frac},
    )
