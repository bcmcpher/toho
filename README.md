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
| **Moderate / large-$N$ skewed features** ($\min_s n_s \ge 25$) | `quantile_pre="auto"` (`Shrink-Quantile + BW-OT`, `quantile_shrinkage_n0=25.0`) |
| **Longitudinal / repeated measures** | Add `subject_col="subject_id"` (`Longitudinal [Shrink-Quantile +] BW-OT`) |
| **Pin to a canonical scanner/site** | Set `reference_site="Site_Ref"` |

---

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full architecture and Phase 2–3 development plan (`BW-OT-LS` heteroscedastic scale preservation, pure-SciPy REML longitudinal solver + random slopes, `adapt_unseen_site` calibration, exact 2-round federated `BW-OT`, continuous nuisance/IQM hybrid mode, and sequential multi-batch harmonization).

---

## License

MIT License — see [LICENSE](LICENSE).
