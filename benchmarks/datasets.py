"""Deterministic synthetic multi-site and longitudinal cohorts with known biological ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BenchmarkCohort:
    """Container for a synthetic train/test harmonization benchmark cohort."""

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


def _random_site_transform(
    rng: np.random.Generator,
    n_features: int,
    *,
    shift_scale: float = 1.2,
    rotation_strength: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a site mean shift vector and SPD covariance distortion matrix."""
    shift = rng.normal(0.0, shift_scale, size=n_features)
    mat = rng.normal(0.0, 1.0, size=(n_features, n_features)) / np.sqrt(n_features)
    spd = np.eye(n_features) + rotation_strength * (mat @ mat.T)
    scale_diag = rng.uniform(0.75, 1.45, size=n_features)
    factor = spd * scale_diag[None, :]
    return (shift, factor)


def make_nongaussian_sweep_cohort(
    n_train_per_site: int,
    *,
    n_test_per_site: int = 40,
    n_sites: int = 5,
    n_features: int = 12,
    seed: int = 42,
) -> BenchmarkCohort:
    """B1: Cross-sectional multi-site cohort with rotated covariances and site-specific skewness.

    Keeps `n_test_per_site` fixed across training-size sweeps so OOS metrics stay low-variance
    even when `n_train_per_site` is small (e.g., 8 or 15).
    """
    rng = np.random.default_rng(seed)
    fcols = [f"roi_{j}" for j in range(n_features)]

    w_age = rng.normal(0.0, 0.55, size=n_features)
    w_age2 = rng.normal(0.0, 0.30, size=n_features)
    w_sex = rng.normal(0.0, 0.65, size=n_features)
    w_dx = rng.normal(0.0, 0.70, size=n_features)

    base_mat = rng.normal(0.0, 1.0, size=(n_features, n_features)) / np.sqrt(n_features)
    bio_cov_factor = 0.65 * np.eye(n_features) + 0.35 * (base_mat @ base_mat.T)

    tr_frames: list[pd.DataFrame] = []
    te_frames: list[pd.DataFrame] = []
    x_true_tr_parts: list[np.ndarray] = []
    x_true_te_parts: list[np.ndarray] = []

    for s_idx in range(n_sites):
        n_tot = n_train_per_site + n_test_per_site
        age = rng.uniform(18.0, 75.0, size=n_tot)
        age_z = (age - 46.5) / 16.0
        sex = rng.choice(["F", "M"], size=n_tot)
        sex_num = (sex == "M").astype(np.float64)
        dx = rng.binomial(1, 0.45, size=n_tot)

        bio = (
            age_z[:, None] * w_age
            + (age_z**2 - 1.0)[:, None] * w_age2
            + sex_num[:, None] * w_sex
            + dx[:, None] * w_dx
        )
        eps_true = rng.normal(0.0, 0.6, size=(n_tot, n_features)) @ bio_cov_factor
        x_true = bio + eps_true

        shift, site_factor = _random_site_transform(rng, n_features)
        site_noise = eps_true @ site_factor
        # Introduce realistic site-specific skewness / heavy tails on alternating sites
        if s_idx % 2 == 1:
            site_noise = np.sinh(0.45 * site_noise) / 0.45
        elif s_idx == 2:
            site_noise = np.sign(site_noise) * (np.abs(site_noise) ** 1.3)

        x_obs = bio + site_noise + shift[None, :]
        df_s = pd.DataFrame(x_obs, columns=fcols)
        df_s["site_id"] = f"Site_{s_idx}"
        df_s["age"] = age
        df_s["sex"] = sex
        df_s["dx"] = dx

        tr_frames.append(df_s.iloc[:n_train_per_site])
        te_frames.append(df_s.iloc[n_train_per_site:])
        x_true_tr_parts.append(x_true[:n_train_per_site])
        x_true_te_parts.append(x_true[n_train_per_site:])

    return BenchmarkCohort(
        name=f"B1_nongaussian_n{n_train_per_site}",
        train_df=pd.concat(tr_frames, ignore_index=True),
        test_df=pd.concat(te_frames, ignore_index=True),
        x_true_train=np.vstack(x_true_tr_parts),
        x_true_test=np.vstack(x_true_te_parts),
        feature_cols=fcols,
        covar_cols=["age", "sex", "dx"],
        spline_cols=["age"],
        metadata={"n_train_per_site": n_train_per_site, "n_sites": n_sites, "n_features": n_features},
    )


def make_confounded_cohort(
    n_train_per_site: int = 80,
    *,
    n_test_per_site: int = 40,
    n_features: int = 12,
    seed: int = 43,
) -> BenchmarkCohort:
    """B2: Strongly demographically imbalanced multi-site cohort with nonlinear lifespan curves."""
    rng = np.random.default_rng(seed)
    fcols = [f"roi_{j}" for j in range(n_features)]

    # Nonlinear inverted-U + cubic age trajectories, orthogonal sex and 3-class diagnosis patterns
    w_age1 = rng.normal(0.0, 0.7, size=n_features)
    w_age2 = rng.normal(0.0, 0.65, size=n_features)
    w_age3 = rng.normal(0.0, 0.30, size=n_features)
    w_sex = np.array([0.8 if j % 2 == 0 else -0.8 for j in range(n_features)], dtype=np.float64)
    dx_map = {
        "CN": np.zeros(n_features, dtype=np.float64),
        "MCI": np.array([0.75 if (j // 2) % 2 == 0 else -0.75 for j in range(n_features)]),
        "AD": np.array([1.55 if (j // 2) % 2 == 0 else -1.55 for j in range(n_features)]),
    }

    # Strongly site-confounded demographics (pediatric -> adult -> senior hospitals)
    site_specs = [
        ("Hospital_A", (15.0, 42.0), 0.70, [0.65, 0.25, 0.10]),
        ("Hospital_B", (25.0, 58.0), 0.50, [0.45, 0.35, 0.20]),
        ("Hospital_C", (42.0, 74.0), 0.40, [0.30, 0.40, 0.30]),
        ("Hospital_D", (55.0, 85.0), 0.30, [0.15, 0.35, 0.50]),
    ]
    dx_labels = ["CN", "MCI", "AD"]

    tr_frames: list[pd.DataFrame] = []
    te_frames: list[pd.DataFrame] = []
    x_true_tr_parts: list[np.ndarray] = []
    x_true_te_parts: list[np.ndarray] = []

    for site_name, (age_lo, age_hi), p_female, dx_probs in site_specs:
        n_tot = n_train_per_site + n_test_per_site
        age = rng.uniform(age_lo, age_hi, size=n_tot)
        age_z = (age - 50.0) / 18.0
        sex = rng.choice(["F", "M"], size=n_tot, p=[p_female, 1.0 - p_female])
        sex_num = (sex == "M").astype(np.float64)
        dx = rng.choice(dx_labels, size=n_tot, p=dx_probs)
        dx_eff = np.vstack([dx_map[d] for d in dx])

        bio = (
            age_z[:, None] * w_age1
            + (age_z**2 - 0.8)[:, None] * w_age2
            + (age_z**3)[:, None] * w_age3
            + sex_num[:, None] * w_sex
            + dx_eff
        )
        eps_true = rng.normal(0.0, 0.55, size=(n_tot, n_features))
        x_true = bio + eps_true

        shift, site_factor = _random_site_transform(rng, n_features, shift_scale=1.5)
        x_obs = bio + eps_true @ site_factor + shift[None, :]

        df_s = pd.DataFrame(x_obs, columns=fcols)
        df_s["site_id"] = site_name
        df_s["age"] = age
        df_s["sex"] = sex
        df_s["dx_group"] = dx

        tr_frames.append(df_s.iloc[:n_train_per_site])
        te_frames.append(df_s.iloc[n_train_per_site:])
        x_true_tr_parts.append(x_true[:n_train_per_site])
        x_true_te_parts.append(x_true[n_train_per_site:])

    return BenchmarkCohort(
        name="B2_demographic_confounding",
        train_df=pd.concat(tr_frames, ignore_index=True),
        test_df=pd.concat(te_frames, ignore_index=True),
        x_true_train=np.vstack(x_true_tr_parts),
        x_true_test=np.vstack(x_true_te_parts),
        feature_cols=fcols,
        covar_cols=["age", "sex", "dx_group"],
        spline_cols=["age"],
        metadata={"reference_site": "Hospital_B"},
    )


def make_heteroscedastic_cohort(
    n_train_per_site: int = 100,
    *,
    n_test_per_site: int = 60,
    n_sites: int = 4,
    n_features: int = 12,
    seed: int = 44,
) -> BenchmarkCohort:
    """B3: Cohort with strong covariate-dependent biological variance (pre-P2.1 BW-OT-LS baseline)."""
    rng = np.random.default_rng(seed)
    fcols = [f"roi_{j}" for j in range(n_features)]

    w_age = rng.normal(0.0, 0.5, size=n_features)
    w_sex = rng.normal(0.0, 0.5, size=n_features)

    # Biological log-scale parameters: sex variance gap + expanding age variance
    s_sex = rng.uniform(0.18, 0.42, size=n_features) * rng.choice([-1.0, 1.0], size=n_features)
    s_age = rng.uniform(0.15, 0.35, size=n_features)
    s_age2 = rng.uniform(0.05, 0.18, size=n_features)

    tr_frames: list[pd.DataFrame] = []
    te_frames: list[pd.DataFrame] = []
    x_true_tr_parts: list[np.ndarray] = []
    x_true_te_parts: list[np.ndarray] = []

    # Mildly imbalanced sex/age across sites so homoscedastic site scaling interacts with bio variance
    site_sex_probs = [0.65, 0.55, 0.45, 0.35]
    site_age_shifts = [-8.0, -2.0, 3.0, 9.0]

    for s_idx in range(n_sites):
        n_tot = n_train_per_site + n_test_per_site
        p_f = site_sex_probs[s_idx % len(site_sex_probs)]
        age = np.clip(rng.normal(48.0 + site_age_shifts[s_idx % 4], 14.0, size=n_tot), 18.0, 85.0)
        age_z = (age - 48.0) / 16.0
        sex = rng.choice(["F", "M"], size=n_tot, p=[p_f, 1.0 - p_f])
        sex_num = (sex == "M").astype(np.float64)

        bio_mean = age_z[:, None] * w_age + sex_num[:, None] * w_sex
        log_sigma_bio = (
            (sex_num - 0.5)[:, None] * s_sex + age_z[:, None] * s_age + (age_z**2 - 1.0)[:, None] * s_age2
        )
        sigma_bio = np.exp(log_sigma_bio)

        eps = rng.normal(0.0, 0.6, size=(n_tot, n_features))
        x_true = bio_mean + sigma_bio * eps

        shift, site_factor = _random_site_transform(rng, n_features, shift_scale=1.3)
        # Site effect acts multiplicatively & additively on the biologically heteroscedastic signal
        x_obs = bio_mean + (sigma_bio * eps) @ site_factor + shift[None, :]

        df_s = pd.DataFrame(x_obs, columns=fcols)
        df_s["site_id"] = f"Site_{s_idx}"
        df_s["age"] = age
        df_s["sex"] = sex

        tr_frames.append(df_s.iloc[:n_train_per_site])
        te_frames.append(df_s.iloc[n_train_per_site:])
        x_true_tr_parts.append(x_true[:n_train_per_site])
        x_true_te_parts.append(x_true[n_train_per_site:])

    return BenchmarkCohort(
        name="B3_heteroscedastic_scale",
        train_df=pd.concat(tr_frames, ignore_index=True),
        test_df=pd.concat(te_frames, ignore_index=True),
        x_true_train=np.vstack(x_true_tr_parts),
        x_true_test=np.vstack(x_true_te_parts),
        feature_cols=fcols,
        covar_cols=["age", "sex"],
        spline_cols=["age"],
    )


def make_longitudinal_crossed_cohort(
    n_subjects: int = 60,
    *,
    n_sites: int = 4,
    n_features: int = 12,
    train_frac: float = 0.7,
    seed: int = 45,
) -> BenchmarkCohort:
    """B4a: Traveling-subjects crossed longitudinal cohort split strictly by unseen subjects."""
    rng = np.random.default_rng(seed)
    fcols = [f"roi_{j}" for j in range(n_features)]

    subj_traits = rng.normal(0.0, 1.4, size=(n_subjects, n_features))
    subj_ages = rng.uniform(22.0, 68.0, size=n_subjects)
    w_age = rng.normal(0.0, 0.35, size=n_features)

    site_transforms = [_random_site_transform(rng, n_features, shift_scale=1.8) for _ in range(n_sites)]

    n_train_subj = int(round(n_subjects * train_frac))
    tr_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    x_true_tr: list[np.ndarray] = []
    x_true_te: list[np.ndarray] = []

    for i in range(n_subjects):
        age_z = (subj_ages[i] - 45.0) / 15.0
        for s_idx in range(n_sites):
            eps = rng.normal(0.0, 0.35, size=n_features)
            x_t = subj_traits[i] + age_z * w_age + eps
            shift, factor = site_transforms[s_idx]
            x_o = subj_traits[i] + age_z * w_age + eps @ factor + shift

            row: dict[str, Any] = {fcols[j]: float(x_o[j]) for j in range(n_features)}
            row["subject_id"] = f"sub_{i:03d}"
            row["site_id"] = f"Scanner_{s_idx}"
            row["age"] = float(subj_ages[i])
            if i < n_train_subj:
                tr_rows.append(row)
                x_true_tr.append(x_t)
            else:
                te_rows.append(row)
                x_true_te.append(x_t)

    return BenchmarkCohort(
        name="B4a_longitudinal_crossed",
        train_df=pd.DataFrame(tr_rows),
        test_df=pd.DataFrame(te_rows),
        x_true_train=np.vstack(x_true_tr),
        x_true_test=np.vstack(x_true_te),
        feature_cols=fcols,
        covar_cols=["age"],
        subject_col="subject_id",
        metadata={"n_train_subjects": n_train_subj, "n_test_subjects": n_subjects - n_train_subj},
    )


def make_longitudinal_nested_cohort(
    n_subjects: int = 120,
    *,
    n_sites: int = 4,
    visits_per_subject: int = 3,
    n_features: int = 10,
    train_frac: float = 0.75,
    seed: int = 46,
) -> BenchmarkCohort:
    """B4b: Strictly nested longitudinal cohort (`subject ⊂ site`) with random slopes & group atrophy."""
    rng = np.random.default_rng(seed)
    fcols = [f"vol_{j}" for j in range(n_features)]

    base_slope = rng.uniform(-0.22, -0.05, size=n_features)
    ad_baseline_shift = rng.uniform(-0.95, -0.45, size=n_features)
    ad_extra_slope = rng.uniform(-0.25, -0.10, size=n_features)
    site_transforms = [
        _random_site_transform(rng, n_features, shift_scale=1.5, rotation_strength=0.35)
        for _ in range(n_sites)
    ]

    n_train_subj = int(round(n_subjects * train_frac))
    tr_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    x_true_tr: list[np.ndarray] = []
    x_true_te: list[np.ndarray] = []

    for i in range(n_subjects):
        s_idx = i % n_sites
        is_ad = int(rng.binomial(1, 0.35 + 0.1 * (s_idx % 2)))
        dx_label = "AD" if is_ad else "CN"
        subj_int = rng.normal(0.0, 1.1, size=n_features)
        subj_slope = rng.normal(0.0, 0.08, size=n_features)
        shift, factor = site_transforms[s_idx]

        for v in range(visits_per_subject):
            t = float(v)
            bio = (
                subj_int + is_ad * ad_baseline_shift + (base_slope + subj_slope + is_ad * ad_extra_slope) * t
            )
            eps = rng.normal(0.0, 0.15, size=n_features)
            x_t = bio + eps
            x_o = bio + eps @ factor + shift

            row: dict[str, Any] = {fcols[j]: float(x_o[j]) for j in range(n_features)}
            row["subject_id"] = f"S{i:03d}"
            row["site_id"] = f"Site_{s_idx}"
            row["time"] = t
            row["dx"] = dx_label
            if i < n_train_subj:
                tr_rows.append(row)
                x_true_tr.append(x_t)
            else:
                te_rows.append(row)
                x_true_te.append(x_t)

    return BenchmarkCohort(
        name="B4b_longitudinal_nested",
        train_df=pd.DataFrame(tr_rows),
        test_df=pd.DataFrame(te_rows),
        x_true_train=np.vstack(x_true_tr),
        x_true_test=np.vstack(x_true_te),
        feature_cols=fcols,
        covar_cols=["time", "dx"],
        subject_col="subject_id",
        metadata={"visits_per_subject": visits_per_subject},
    )
