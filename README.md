# `toho` — Transport-Optimal Harmonization Operator

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](pyproject.toml)

**`toho`** (**T**ransport-**O**ptimal **H**armonization **O**perator) is a lightweight, leakage-free, multivariate multi-site / multi-batch harmonization library for tabular scientific data (neuroimaging IDPs/IQMs, clinical biomarkers, radiomics, omics, and longitudinal cohorts).

It implements **Double-Shrinkage Bures-Wasserstein Optimal Transport (`BW-OT`)**, **Empirical-Bayes Shrink-Quantile + `BW-OT`**, **Heteroscedastic `BW-OT-LS`**, **Longitudinal `BW-OT`** (`ridge_blup` / exact Profile `reml` + optional random slopes), **Unseen-Site Calibration (`adapt_unseen_site`)**, **2-Round Federated `BW-OT`** (experimental), **Continuous Nuisance / IQM Conditioning (`nuisance_cols` / `nuisance_spline_cols`)**, and **Sequential Multi-Batch Harmonization (`site_col=[...]`)** with a native `scikit-learn` estimator API, functional table helper, diagnostics & optional plotting suite, and CLI—requiring only `numpy`, `scipy`, `scikit-learn`, and `pandas`.

---

## Why `toho`?

1. **Full multivariate covariance alignment with minimum biological distortion:** Aligns every site's mean and $P \times P$ covariance onto the unique Bures-Wasserstein Fréchet barycenter $\mathbf{B}$ (or a user-specified `reference_site`) using the symmetric positive-definite Monge-Brenier optimal transport map $\mathbf{A}_s = \tilde{\Sigma}_s^{-1/2}(\tilde{\Sigma}_s^{1/2}\mathbf{B}\tilde{\Sigma}_s^{1/2})^{1/2}\tilde{\Sigma}_s^{-1/2}$, minimizing $\mathbb{E}\|\mathbf{Z} - T_s(\mathbf{Z})\|_2^2$.
2. **Small-$N$ out-of-sample stability:** Double covariance shrinkage (per-site Ledoit-Wolf shrinkage blended with pooled global Ledoit-Wolf covariance by $\alpha_s = \min(1, n_s / \max(2P, 12))$) prevents covariance collapse when $n_{\text{site}} \ll P$. The pooled covariance is computed within site. Empirical-Bayes shrinkage of the site means (`mean_shrinkage="eb"`) moves a small site only as far as its rows support.
3. **Automatic non-Gaussian regime guardrail (`quantile_pre="auto"`):** Automatically applies monotone Empirical-Bayes shrunk 1D Wasserstein-1 marginal quantile pre-alignment (`Shrink-Quantile`) when $\min_s n_s \ge 25$, and falls back safely to pure affine `BW-OT` when small sites are present.
4. **Strict train/test isolation by default:** Native `sklearn` `BaseEstimator` / `TransformerMixin` plugs directly into `Pipeline` and `cross_val_score`. `transform()` changes no fitted parameter. With `subject_col`, it predicts the effect of a new subject from that subject's own rows. A prediction target must be in `fit_only_covar_cols`, not in `covar_cols` (see [Prediction targets](#prediction-targets)).
5. **Exact analytical invertibility & safe serialization:** Supports `.inverse_transform()` and pickle-free `.toho` / `.npz` model serialization (`save()` / `TohoHarmonizer.load()`).

---

## Installation

```bash
uv pip install -e ".[dev]"
# or with optional matplotlib visual diagnostics
uv pip install -e ".[dev,plot]"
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
        fit_only_covar_cols=["diagnosis"],  # the target: used in fit(), never in transform()
        quantile_pre="auto",
        return_features_only=True,
    )),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])

scores = cross_val_score(pipe, df, df["diagnosis"], cv=5)
```

#### Prediction targets

Do not list a prediction target in `covar_cols`, `spline_cols`, `nuisance_cols` or `nuisance_spline_cols`.
For the first two, `transform()`
subtracts the covariate effect, applies the site map, and restores the effect. The restored effect
depends on the row's own value. Each harmonized test row then contains a function of its own label,
and the test score is wrong in either direction. For a nuisance column, `transform()` subtracts the effect
and does not restore it, which has the same result.

Use `fit_only_covar_cols` for the target:

- `fit()` uses these columns to estimate the site effects and the other slopes. A different case mix
  per site is then not removed as a site effect.
- `transform()` and `inverse_transform()` do not use these columns, and they can be absent.
- The site map also rescales the effect of the target, because the effect stays in the data.
- Numeric columns enter linearly.
- `fit()` raises an error if `y` holds the same information as a protected covariate or a nuisance
  column. It does not detect a target that is only derived from a covariate, such as an age group.
- With `subject_col`, the random effect of a training subject does not contain that subject's label. Still
  put all rows of a subject in one fold, because its rows resemble each other.
- `adapt_unseen_site()` uses these columns if the calibration data have them. It warns, and uses the
  training average, if a value is missing or was not seen in `fit()`.
- A model from `extract_site_harmonizer()` does not contain the effect of these columns.
- `fit_federated()` accepts these columns if each site table is a DataFrame. Each site then sends its
  number of patients and the cross-products of the diagnosis (see the federated section).


#### Input checks

`fit()` tests whether each protected covariate can be separated from site.

- A covariate that varies only between sites raises an error. Harmonization would remove its effect.
  Pass `on_confounded="warn"` to continue.
- A covariate with less than 20% of its variance independent of site gives a `TohoRegimeWarning`.
  A spline covariate, or a category with several levels, is judged by its least separable combination.
- If there are too few rows to test all covariates together, `fit()` warns and tests each one alone.

`transform()` warns when a site or a category was not in the training data. `feature_cols` is
required for DataFrame input.

Save models as `.toho`. A `.joblib` model from an earlier version raises an error, and you must refit it.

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

This example protects `diagnosis` for a group comparison. Do not use its output to predict
`diagnosis`. See [Prediction targets](#prediction-targets).

If a subject has more than one row, give `subject_col` to `audit_harmonization` or
`toho audit --subject-col`. All rows of a subject then stay in one cross-validation fold.
Without it, the classifiers recognize subjects, and the audit reports this as site signal.
`harmonize_table` and `toho fit-transform` pass their subject column to the audit.

These audits use the rows that the harmonizer was fitted on. To measure the performance on new
rows, use `audit_with_refit`. It fits the harmonizer once per fold, on the training rows only:

```python
from toho import TohoHarmonizer, audit_with_refit

harmonizer = TohoHarmonizer(feature_cols=roi_cols, site_col="site_id", covar_cols=["age", "sex"])
print(audit_with_refit(df, harmonizer, subject_col="subject_id").summary())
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

harm.save("cohort_model.toho")  # without the subject IDs and effects of a longitudinal model
reloaded = TohoHarmonizer.load("cohort_model.toho")

# Onboard a brand-new unseen hospital using a small local calibration batch (no training data needed)
adapted = reloaded.adapt_unseen_site(new_site_cal_df, inplace=False)
new_site_h = adapted.transform(new_site_test_df)
```

With `subject_col`, the model holds the ID and the effect of each training subject. `save()` leaves these
out by default, and `load()` then gives a warning. The loaded model predicts the effect of a training
subject from the rows in the call. The output is the same if the call has all training rows of the
subject. To keep the subjects, use `save(path, include_subjects=True)` or `--include-subjects`. Do this if
you want to invert output that the model gave for only some visits of a subject. Also do this to save a site
export with subjects who were at another site too.

### 4. 2-Round Federated Harmonization (Experimental)

This is a proof of concept, not a vetted privacy tool. It has no secure aggregation and no
differential privacy. Get a review by a privacy specialist before you use it with real patient data.

```python
from toho import TohoHarmonizer, extract_site_harmonizer

# Runs the protocol in one process. Each table is used only to compute the statistics of that hospital.
fed_harm, report = TohoHarmonizer.fit_federated(
    {"Hospital_A": df_a, "Hospital_B": df_b, "Hospital_C": df_c},
    feature_cols=roi_cols,
    site_col="site_id",
    covar_cols=["age", "sex"],
    spline_cols=["age"],
    fit_only_covar_cols=["diagnosis"],  # optional: a prediction target, never used in transform()
    quantile_pre="auto",
    min_site_n=5,  # smallest site
    min_cell_n=5,  # smallest group that a covariate may single out
    spline_bounds={"age": (20, 90)},  # optional; the default is the rounded range of each site
)
# Export a model without the statistics, site names and subjects of the other hospitals
harm_a = extract_site_harmonizer(fed_harm, "Hospital_A")
```

**What a site sends:** the number of rows, the category names and the spline bounds; the sums of the
features and their squares, the covariate means, and the cross-products of covariates and features
(all including `fit_only_covar_cols`);
the mean, covariance, scatter and fourth-order norm of the standardized residuals. With an active
quantile stage, it also sends a few quantiles per feature, the mean skewness, and the sums of the
aligned residuals and their squares.

**Limits:**

- A site with a rare category gets an error, because `C^T X` would contain the features of those people.
  The same applies to any covariate column that singles out fewer than `min_cell_n` rows, or in which one
  person gives more than 80% of the variation.
- A spline often has such a column, because few people are in its first or last segment. In simulations with
  normally distributed ages, 71% of sites with 30 rows and 32% with 100 rows got this error. Use the
  covariate in `covar_cols` only, or give narrower `spline_bounds` that leave several people outside at each
  end. The spline continues linearly there. With one person outside, narrower bounds do not help.
- A site sends fewer quantiles if it has fewer than about `min_cell_n * n_quantiles` rows. A site with fewer
  than `4 * min_cell_n` rows sends none. The quantile stage needs at least two sites that send quantiles.

**Remaining risks:**

- The difference between two fits, with and without a person, gives the data of that person.
- The cross-products give the size of each combination of two categories, however small.
  With a diagnosis, this includes the number of male patients at a site, even if it is one.
- The cross-products give the mean features of each category at each site, such as those of the patients.
- The statistics of a site with few rows and many features constrain its rows strongly.
- A quantile can be the exact value of one person.
- The coordinator sees the statistics of each site separately.
- Two to four people who are far from all others in a covariate are not detected.
- An export keeps the names of all covariate categories, also of those that occur only at other hospitals.
- An export keeps pooled values. With few sites, or few sites per vendor, these allow conclusions about the others.

**Relation to a pooled fit:** the federated estimates are not robust to outliers. The result equals
`TohoHarmonizer(robust=False).fit()` if `spline_bounds` are the range of the pooled data and no site had its
number of quantiles limited. The pooled default is `robust="auto"`.

### 5. Continuous Nuisance / IQM Conditioning & Multi-Batch Harmonization

```python
from toho import TohoHarmonizer

# Site-ID-free or hybrid continuous IQM conditioning (SVD-GCV ridge + biological orthogonalization)
iqm_harm = TohoHarmonizer(
    feature_cols=roi_cols,
    site_col="site_id",                      # or None for zero-shot site-ID-free mode
    covar_cols=["age", "sex"],
    spline_cols=["age"],
    nuisance_cols=["cnr", "motion_fd"],
    nuisance_spline_cols=["snr"],            # nonlinear B-spline nuisance basis
    nuisance_ridge_alpha="gcv",              # closed-form per-feature SVD-GCV (auto null shrinkage)
    orthogonalize_nuisance=True,             # keeps covariate effects (exact only on training rows, see below)
).fit(train_df)

# Topology-aware multi-batch harmonization:
# - Strictly nested (e.g., ["vendor", "site_id"]) -> single-pass Hierarchical BW-OT
#   with Empirical-Bayes parent covariance shrinkage + zero-shot parent fallback for unseen sites
# - Crossed (e.g., ["vendor", "coil", "site_id"]) -> Joint Additive Mean + Wishart Covariance-Gated BW-OT
mb_harm = TohoHarmonizer(
    feature_cols=roi_cols,
    site_col=["vendor", "coil", "site_id"],
    covar_cols=["age", "sex"],
    multibatch_strategy="auto",              # "auto" (topology-aware), "hierarchical", or "sequential"
    batch_min_cov_relevance=0.15,            # skips pure mean-only crossed factors after joint mean removal
).fit(train_df)
print(mb_harm.multibatch_topology_, mb_harm.batch_order_, mb_harm.batch_skipped_)
```

With `orthogonalize_nuisance=True`, the nuisance effect that `transform()` removes is uncorrelated with the
protected covariates on the training rows. This is exact only for rows without out-of-distribution damping,
which shrinks the effect for unusual nuisance values. On new rows, the removed effect can contain a small part
of a covariate effect.

### 6. Command-Line Interface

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
  --plot-out cohort_report.png \
  --save-model cohort_model.toho

# Apply frozen model to a held-out split
toho transform --model cohort_model.toho --input test.tsv --out test_harmonized.tsv

# Calibrate an unseen site onto a frozen model
toho adapt --model cohort_model.toho --calibration new_site_cal.tsv --out-model cohort_adapted.toho
```

---

## Regime Guide

| Regime | Recommended Configuration |
| :--- | :--- |
| **Small-$N$ sites** ($\min_s n_s < 25$) | `quantile_pre=False` (or `"auto"`) + `cov_shrinkage="double"`. Shrunk means leave part of a small site's offset in place, so its site $\eta^2$ can rise while its error falls. Use `mean_shrinkage="none"` to remove the full sample offset. The shrinkage is not applied with an active quantile stage, `heteroscedastic=True` or a crossed multi-batch model. Sites with fewer than 5 rows give a warning. |
| **Skewed / non-Gaussian features** ($\min_s n_s \ge 25$) | `quantile_pre="auto"` (skewness-aware `Shrink-Quantile + BW-OT`) |
| **Heteroscedastic biological variance** (lifespan/sex) | Add `heteroscedastic=True` (`BW-OT-LS`) |
| **Longitudinal / repeated measures** | Add `subject_col="subject_id"` (+ `lme_solver="reml"`, `random_slope_col="time"`). For a subject that was not in training, pass all visits in one `transform()` call, and the same visits to `inverse_transform()`. The output of such a subject depends on these visits, but not on other subjects. If most new subjects have one visit, or if subjects differ little from each other, harmonize without `subject_col`. |
| **Onboard a brand-new unseen site** ($n_{\text{cal}} \ge 3$) | Call `harm.adapt_unseen_site(cal_df)` or `toho adapt` |
| **Federated prototype across hospitals** (experimental) | Call `TohoHarmonizer.fit_federated(...)` + `extract_site_harmonizer(...)` |
| **Continuous acquisition drift / unseen scanners (IQMs)** | Set `nuisance_cols=[...]` / `nuisance_spline_cols=[...]` (with `site_col=None` or hybrid `site_col="site_id"`) |
| **Multiple nested or crossed batch factors** | Pass `site_col=["vendor", "coil", "site_id"]` (`batch_order="auto"`, `batch_min_eta2=0.005`) |
| **Pin to a canonical scanner/site** | Set `reference_site="Site_Ref"` (or `{batch_col: ref}` in multi-batch mode) |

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
| `hierarchical_small_n` | Hub-and-spoke consortium (`n=100, 80, 6`) nested under 3 scanner vendors sharing strong covariance rotations, plus 3 unseen sites from known vendors (`unseen_df`) for testing Hierarchical `BW-OT` and zero-shot parent fallback. |
| `crossed_multibatch` | Crossed `vendor × coil × site_id` cohort with covariance rotations on `vendor`/`coil` and mean-only shifts on `site_id` for testing joint additive mean + Wishart covariance-gated `BW-OT`. |
| `unseen_iqm_sparse` | Nonlinear acquisition-physics (IQM) drift on 50% of features (50% strictly clean), age–motion coupling, and 3 held-out unseen sites (`unseen_df`) for testing `P3.1` zero-shot IQM removal, FWL biological protection, and SVD-GCV null-feature immunity. |
| `small_site_shrinkage` | Five sites of `n=200` and one of `n=3` with small mean offsets (`SD 0.3`), testing shrinkage of the site mean. |
| `small_site_heteroscedastic` | The same cohort with age- and sex-dependent biological variance. |
| `small_site_skewed` | The same cohort with skewed, heavy-tailed biology, for models with a quantile stage. |
| `small_site_crossed` | The same cohort crossed with 2 head coils, testing coil removal at a site with few rows. |
| `small_site_crossed_parents` | The crossed cohort with sites nested under 2 scanner vendors. |

For cross-sectional cohorts with continuous features, `coh.metadata` holds the true batch offsets: `site_shifts`, `vendor_shifts` and `coil_shifts`. Set `coil_site_imbalance` (0 to 1) to make some coils more common at some sites. `python -m benchmarks.small_sites` measures the offset that is left at the small site.

---

## Visual Diagnostics (`toho.plotting`)

Install the optional plotting extra (`pip install "toho[plot]"`) to inspect how harmonization impacts both real and simulated (`SimulatedCohort`) cohorts before and after correction. Every scatter/trajectory helper supports arbitrary `color_by`, `shape_by`, and `size_by` mappings—accepting either DataFrame column names or external 1D arrays (e.g., ground-truth outlier masks, Mahalanobis distances, or per-feature tags):

```python
from toho import (
    TohoHarmonizer,
    plot_covariate_trajectory,
    plot_feature_impact,
    plot_harmonization_report,
    plot_pca_alignment,
    plot_simulated_cohort_comparison,
    simulate_cohort,
)

coh = simulate_cohort("pcn_shash", seed=7)
harm = TohoHarmonizer(
    feature_cols=coh.feature_cols,
    site_col="site_id",
    covar_cols=coh.covar_cols,
    spline_cols=coh.spline_cols,
    heteroscedastic=True,
).fit(coh.train_df)
harm_test = harm.transform(coh.test_df)

# Raw vs. Harmonized vs. Ground Truth PC1-PC2 with arbitrary aesthetics
fig = plot_pca_alignment(
    coh.test_df,
    harm_test,
    coh.feature_cols,
    x_true=coh.x_true_test,
    color_by="site_id",
    shape_by=coh.is_patient_test,         # external boolean array
    size_by=coh.mahalanobis_true_test,    # external continuous array
    shape_label="Patient status",
    size_label="Mahalanobis D",
    save_path="pca_before_after.png",
)

# One-line 2x2 diagnostic dashboard for any SimulatedCohort
fig_dash = plot_simulated_cohort_comparison(coh, harm_test, split="test")
```

The CLI also supports `--plot-out report.png` on both `toho fit-transform` and `toho audit`.

---

## Roadmap

Phase 1 (core `BW-OT`, `Shrink-Quantile`, diagnostics, CLI), Phase 2 (`BW-OT-LS` heteroscedasticity, exact Profile REML + random slopes, `adapt_unseen_site`, and an experimental 2-round federated `BW-OT`), and Phase 3 (continuous nuisance/IQM conditioning with SVD-GCV & biological orthogonalization, plus variance-gated sequential multi-batch harmonization) are all complete. See [docs/ROADMAP.md](docs/ROADMAP.md) for the full architecture and planned `ghibli` integration notes.

---

## License

MIT License — see [LICENSE](LICENSE).
