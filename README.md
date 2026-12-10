# `toho` — Transport-Optimal Harmonization Operator

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](pyproject.toml)

**`toho`** (**T**ransport-**O**ptimal **H**armonization **O**perator) is a lightweight, leakage-free, multivariate multi-site / multi-batch harmonization library for tabular scientific data (neuroimaging IDPs/IQMs, clinical biomarkers, radiomics, omics, and longitudinal cohorts).

It implements **Double-Shrinkage Bures-Wasserstein Optimal Transport (`BW-OT`)**, **Empirical-Bayes Shrink-Quantile + `BW-OT`**, and **Longitudinal `BW-OT`** with a native `scikit-learn` estimator API, functional table helper, diagnostics suite, and CLI—requiring only `numpy`, `scipy`, `scikit-learn`, and `pandas`.

---

## Why `toho`?

1. **Full multivariate covariance alignment with minimum biological distortion:** Aligns every site's mean and $P \times P$ covariance onto the unique Bures-Wasserstein Fréchet barycenter $\mathbf{B}$ (or a user-specified `reference_site`) using the symmetric positive-definite Monge-Brenier optimal transport map $\mathbf{A}_s = \tilde{\Sigma}_s^{-1/2}(\tilde{\Sigma}_s^{1/2}\mathbf{B}\tilde{\Sigma}_s^{1/2})^{1/2}\tilde{\Sigma}_s^{-1/2}$, minimizing $\mathbb{E}\|\mathbf{Z} - T_s(\mathbf{Z})\|_2^2$.
2. **Small-$N$ out-of-sample stability:** Double covariance shrinkage (per-site Ledoit-Wolf shrinkage blended with pooled global Ledoit-Wolf covariance by $\alpha_s = \min(1, n_s / \max(2P, 12))$) prevents covariance collapse when $n_{\text{site}} \ll P$.
3. **Automatic non-Gaussian regime guardrail (`quantile_pre="auto"`):** Automatically applies monotone Empirical-Bayes shrunk 1D Wasserstein-1 marginal quantile pre-alignment (`Shrink-Quantile`) when $\min_s n_s \ge 25$, and falls back safely to pure affine `BW-OT` when small sites are present.
4. **Strict train/test isolation by default:** Native `sklearn` `BaseEstimator` / `TransformerMixin` plugs directly into `Pipeline` and `cross_val_score` with zero test leakage; longitudinal mode restores random intercepts only for returning subjects (`u = 0` for unseen test subjects).
5. **Exact analytical invertibility & safe serialization:** Supports `.inverse_transform()` and pickle-free `.toho` / `.npz` model serialization (`save()` / `TohoHarmonizer.load()`).

---

## Installation

```bash
uv pip install -e ".[dev]"
# or
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Leakage-Free `scikit-learn` Pipeline (Cross-Validation & Prediction)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from toho import TohoHarmonizer

pipe = Pipeline([
    ("harmonize", TohoHarmonizer(
        feature_cols=roi_cols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        quantile_pre="auto",
        return_features_only=True,
    )),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])

scores = cross_val_score(pipe, df, y, cv=5)
```

### 2. One-Line Pooled Table Harmonization & Diagnostics

```python
from toho import harmonize_table

harm_df, audit = harmonize_table(
    df,
    feature_cols=roi_cols,
    site_col="site_id",
    covar_cols=["age", "sex", "diagnosis"],
    spline_cols=["age"],
    subject_col="subject_id",  # optional: enables Longitudinal BW-OT
    return_diagnostics=True,
)
print(audit.summary())
```

### 3. Stateful Fit / Transform / Save / Load

```python
from toho import TohoHarmonizer

harm = TohoHarmonizer(
    feature_cols=roi_cols,
    site_col="site_id",
    covar_cols=["age", "sex"],
    spline_cols=["age"],
    quantile_pre="auto",
    reference_site=None,  # None = Bures-Wasserstein barycenter; or pin e.g. "Site_A"
)
train_h = harm.fit_transform(train_df)
test_h = harm.transform(test_df)

harm.save("cohort_model.toho")
reloaded = TohoHarmonizer.load("cohort_model.toho")
```

### 4. Command-Line Interface

```bash
toho fit-transform \
  --input cohort.tsv \
  --features-prefix "roi_" \
  --site-col site_id \
  --covar-cols age,sex \
  --spline-cols age \
  --quantile-pre auto \
  --out cohort_harmonized.tsv \
  --audit-json cohort_audit.json \
  --save-model cohort_model.toho

# Apply frozen model to a held-out split
toho transform --model cohort_model.toho --input test.tsv --out test_harmonized.tsv
```

---

## Regime Guide

| Regime | Recommended Configuration |
| :--- | :--- |
| **Small-$N$ sites** ($\min_s n_s < 25$) | `quantile_pre=False` (or `"auto"`) + `cov_shrinkage="double"` |
| **Skewed / non-Gaussian features** ($\min_s n_s \ge 25$) | `quantile_pre="auto"` (skewness-aware `Shrink-Quantile + BW-OT`) |
| **Heteroscedastic biological variance** (lifespan/sex) | Add `heteroscedastic=True` (`BW-OT-LS`) |
| **Longitudinal / repeated measures** | Add `subject_col="subject_id"` (+ `lme_solver="reml"`, `random_slope_col="time"`) |
| **Onboard a brand-new unseen site** ($n_{\text{cal}} \ge 3$) | Call `harm.adapt_unseen_site(cal_df)` or `toho adapt` |
| **Pin to a canonical scanner/site** | Set `reference_site="Site_Ref"` |

---

## Synthetic Cohort Simulator (`toho.simulation`)

`toho` ships a composable, zero-extra-dependency simulator (`simulate_cohort`) for stress-testing harmonization assumptions against known biological ground truth (`x_true_train`, `x_true_test`, latent normative centiles, and outlier masks):

```python
from toho import describe_simulation_presets, simulate_cohort

# Inspect all built-in presets and their descriptions
for name, desc in describe_simulation_presets().items():
    print(f"{name:22s}  {desc}")

# Generate from a preset with optional overrides
coh = simulate_cohort("pcn_shash", n_sites=6, n_features=30, seed=7)
print(coh.summary())

# Or compose arbitrary stress mechanisms directly
custom = simulate_cohort(
    n_train_per_site=[160, 80, 35, 12, 5],
    n_features=20,
    age_overlap="disjoint",
    heteroscedastic=True,
    site_shash_eps_sd=0.4,
    qc_outlier_frac=0.04,
)
```

### Built-in Presets

| Preset | What It Sets Up & Stress-Tests |
| :--- | :--- |
| `balanced_gaussian` | Clean homoscedastic Gaussian baseline with full age overlap across balanced sites and moderate mean/covariance shifts. |
| `small_n` | Small-$N$ training sites (`n=10/site`, `P=12`) with mild SHASH skewness testing double shrinkage and small-$N$ quantile guardrails. |
| `high_dim` | High-dimensional $P \gg N$ (`P=120`, `n=15/site`, 6 sites) with block ROI networks and SHASH skewness testing double covariance shrinkage. |
| `confounded` | Strongly age-, sex-, and 3-class diagnosis-imbalanced hospitals with nonlinear cubic lifespan curves testing biological preservation. |
| `disjoint_age` | Zero age overlap across 4 sites (pediatric through senior spans) with cubic age trends testing B-spline boundary extrapolation. |
| `heteroscedastic` | Age- and sex-dependent biological variance (`ComBatLS`-style heteroscedasticity) testing `BW-OT-LS` scale preservation. |
| `pcn_shash` | `PCNtoolkit`-inspired HBR-SHASH normative cohort with heteroscedastic biology, site-varying skew/kurtosis, and 20% test patients with sparse `-3 SD` tail deviations. |
| `site_age_slope` | HBR site $\times$ age random slopes ($\tau=0.5$) violating the shared biological slope assumption across sites. |
| `bart_iqm` | `BARTharm`-style 32-tree nonlinear acquisition-physics (IQM) drift with age–motion coupling and within-site software heterogeneity. |
| `cov_drift` | Lifespan network dedifferentiation where true biological correlation weakens with age (`0.72 → 0.18`) under site covariance rotations. |
| `constrained_domains` | Mixed non-neuroimaging tabular domains combining strictly positive LogNormal, bounded `[0, 1]` logistic-normal, and zero-inflated features. |
| `longitudinal_crossed` | Traveling-subjects design (every subject scanned at all 4 sites), split strictly by unseen test subjects for cross-scanner `1-NN` fingerprinting. |
| `longitudinal_nested` | Strictly nested longitudinal cohort (`subject ⊂ site`, 3 visits) with individual random slopes and `AD` vs. `CN` atrophy progression. |
| `longitudinal_upgrades` | Clinical longitudinal cohort with continuous irregular visit times, 35% mid-study scanner upgrades, and severity-driven informative dropout. |
| `imbalanced_sites` | Hub-and-spoke consortium (`n=160` down to `n=4` across 7 sites) nested under 3 parent scanner vendors with SHASH skewness. |
| `sparse_artifacts` | Localized site effects on 40% of features (60% strictly site-free), multi-order feature scales (`10^4` span), and near-collinear pairs. |
| `dirty_qc` | Messy registry with 4% `±6 SD` gross QC spikes, 4% mislabeled site IDs, 5-year binned ages, and an unobserved biological confounder. |
| `multimodal_subtypes` | Three unobserved biological subpopulations (multimodality) with biological heteroscedasticity and 5% limit-of-detection left-censoring. |

---

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full architecture and Phase 2–3 development plan (`BW-OT-LS` heteroscedastic scale preservation, pure-SciPy REML longitudinal solver + random slopes, `adapt_unseen_site` calibration, exact 2-round federated `BW-OT`, continuous nuisance/IQM hybrid mode, and sequential multi-batch harmonization).

---

## License

MIT License — see [LICENSE](LICENSE).
