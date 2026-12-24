# `toho` — Architecture & Scientific Roadmap

> **Package:** `toho` (**T**ransport-**O**ptimal **H**armonization **O**perator)  
> **Origin:** Extracted from `ghibli.harmonization.distributional` into an independent, zero-imaging-dependency Python package.  
> **Scope:** Domain-agnostic, leakage-free, multivariate multi-batch / multi-site statistical harmonization for tabular scientific data (neuroimaging IDPs/IQMs, multi-center clinical biomarkers, omics, and longitudinal cohorts).

---

## 1. Core Algorithm & Modular Pipeline

Every variant in `toho` shares a unified 4-stage pipeline where **every parameter is fit strictly on `train` data** and applied deterministically (and invertibly) to `test` data:

```text
Input X (N × P), site s, optional covariates C, optional subject u
  │
  ├─► [Stage 1] Biological & Longitudinal Residualization
  │     • Cross-sectional: Ridge-OLS joint fit of [Site_OH | C (numeric + one-hot cat + cubic B-splines)]
  │                        -> subtract C·β̂
  │     • Longitudinal:    Adaptive 2-pass ridge-BLUP LME [Site_OH | C | Subject_u] -> subtract C·β̂ + û_i
  │                        (û_i of a new subject is predicted from its own rows)
  │
  ├─► [Stage 2] Optional Marginal Quantile Alignment (auto-enabled when min(n_site) >= 25)
  │     • Raw Quantile W1:    Monotone piecewise-linear map q_{s,p} -> q̄_p (IQR-bounded tail slope)
  │     • Shrink-Quantile W1: Convex blend of standardized site CDF shape with target shape by
  │                           w_s = n_s / (n_s + n_0), guaranteeing monotonicity & affine small-N fallback
  │
  ├─► [Stage 3] Double-Shrinkage Site Covariance Estimation (standardized residuals Z)
  │     • Per-site Ledoit-Wolf Σ̂_s^LW + Global Ledoit-Wolf Σ̂_glob^LW of residuals centered within site
  │     • Site mean μ̂_s shrunk toward the pooled or parent mean by τ² / (τ² + σ² / n_s)
  │     • Blend: Σ̃_s = α_s Σ̂_s^LW + (1 - α_s) Σ̂_glob^LW,   α_s = min(1, n_s / max(2P, 12))
  │
  ├─► [Stage 4] Bures-Wasserstein Barycenter (or Reference Site) & Monge-Brenier Pushforward
  │     • Fixed-point barycenter B (Alvarez-Esteban et al., 2016; 12 iterations), or pinned Σ̃_ref
  │     • Unique SPD map A_s = Σ̃_s^{-1/2} (Σ̃_s^{1/2} B Σ̃_s^{1/2})^{1/2} Σ̃_s^{-1/2}
  │     • Transport: Z_harm = μ_target + (Z - μ̂_s) A_s^T
  │
  └─► [Restore] Invert scaling and add back biological effects C·β̂ (+ subject effect û_i)
```

### Summary of Core Variants

| Variant | Stage 1 | Stage 2 | Stages 3–4 | Best Regime |
| :--- | :--- | :--- | :--- | :--- |
| **`BW-OT`** *(Base)* | Covariate Ridge / B-spline | None | Double-Shrinkage BW-OT | Small-$N$ sites ($n_{\text{site}} < 25$), Gaussian-like features, max biological scale fidelity |
| **`Quantile + BW-OT`** | Covariate Ridge / B-spline | Empirical 1D W1 quantiles | Double-Shrinkage BW-OT | Large-$N$ skewed/heavy-tailed features needing strongest nonlinear site erasure |
| **`Shrink-Quantile + BW-OT`** | Covariate Ridge / B-spline | EB-shrunk W1 quantiles ($n_0=25$) | Double-Shrinkage BW-OT | Default cross-sectional choice for $n_{\text{site}} \ge 25$ (best site removal + biological preservation) |
| **`Longitudinal BW-OT`** | LME random intercepts (`u_i`) | None | Double-Shrinkage BW-OT | Repeated measures / traveling subjects prioritizing individual fingerprinting & small $n_{\text{site}}$ |
| **`Longitudinal Shrink-Quantile + BW-OT`** | LME random intercepts (`u_i`) | EB-shrunk W1 quantiles | Double-Shrinkage BW-OT | Repeated measures / upgrades / nested longitudinal cohorts with $n_{\text{site}} \ge 25$ |

---

## 2. Development Roadmap (Phases 1–3)

### Phase 1 — Clean Standalone Core & `scikit-learn` Release (`v0.1.0`) — *Completed*

| Task ID | Deliverable | Technical Specification | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **P1.1** | Repo scaffold & packaging | `pyproject.toml` (`hatchling`/`uv`), runtime deps strictly `numpy`, `scipy`, `scikit-learn`, `pandas`; MIT license; `ruff`, `mypy --strict`, `pytest` | Fresh `uv sync` installs in <10s with zero imaging/torch deps |
| **P1.2** | `TohoHarmonizer(BaseEstimator, TransformerMixin)` (alias `BWOTHarmonizer`) | Stateful `.fit()`, `.transform()`, `.fit_transform()`, `.inverse_transform()`; supports DataFrame or NumPy + `sites`; `reference_site` target (barycenter $\mathbf{B}$ vs. pinned site $\Sigma_{\text{ref}}$); pickle-free `.toho`/`.npz` and `.joblib` `save()`/`load()` | Passes `sklearn` `Pipeline` & `cross_val_score` zero-leakage checks; bit-identical save/load round-trip (`atol=1e-12`); exact analytical `inverse_transform()` |
| **P1.3** | Automatic covariate & regime guardrails | Auto-detect categorical vs. numeric covariates (strict train-only one-hot with `handle_unknown="ignore"`), cubic B-spline option (`spline_cols`), and `quantile_pre="auto"` (enables `Shrink-Quantile` when $\min_s n_s \ge 25$, disables with informative warning when $\min_s n_s < 25$) | Zero small-$N$ quantile degradation on `Sim BOLD/DWI` (`R² >= 0.84`) AND automatic nonlinear gain on `ABIDE-I`/`IXI` |
| **P1.4** | Functional API, CLI & built-in diagnostics | `harmonize_table(..., return_diagnostics=True)`, `toho` CLI (`fit-transform`, `transform`, `audit`), and `audit_harmonization()` reporting `Site η²`, `CovFrob`, strict OOS `RF`/`LR` site AUC, biological preservation, and small-$N$ conditioning warnings | End-to-end CLI smoke test on TSV/CSV + JSON audit report |

---

### Phase 2 — High-Impact Algorithmic Extensions (`v0.2.0`) — *Completed*

**Goal:** Close every empirical gap exposed in official-tool benchmarks (`ComBatLS` heteroscedasticity, nested `longCombat` REML, unseen-site adaptation, and a federated prototype) inside the same unified `TohoHarmonizer` framework.

#### P2.1 — Heteroscedastic Scale-Preserving `BW-OT-LS` (Inspired by `ComBatLS`) — *Completed*
- **Gap addressed:** Base `BW-OT` residualizes covariates (`age`, `sex`) in the *mean* only; real biological features exhibit covariate-dependent *variance* (heteroscedasticity across lifespan and sex), where official `ComBatLS` slightly edged `Shrink-Quantile + BW-OT` on `IXI` `Sex log-var MAE` (`0.0955` vs. `0.1071`).
- **Mathematical formulation:**
  1. Fit mean covariate model $\hat{m}_p(\mathbf{c}_i)$ jointly with site indicators on train (`Stage 1a`), forming mean residuals $r_{i,p} = x_{i,p} - \hat{m}_p(\mathbf{c}_i)$.
  2. Fit a smooth, regularized log-scale model $\log \hat{\sigma}_p(\mathbf{c}_i)$ on $\log(r_{i,p}^2 + \epsilon)$ jointly with site log-variance intercepts (via Ridge-penalized B-splines on train — closed-form, convex, ~50× faster than `gamlss` iterative RS/CG).
  3. Whiten biological heteroscedasticity: $\tilde{r}_{i,p} = r_{i,p} / \hat{\sigma}_p(\mathbf{c}_i)$.
  4. Apply `Shrink-Quantile` (optional) + Double-Shrinkage `BW-OT` strictly to $\tilde{\mathbf{r}}_i$, producing $\tilde{\mathbf{r}}_i^{\text{harm}}$.
  5. Restore *both* biological scale and mean: $x_{i,p}^{\text{harm}} = \hat{m}_p(\mathbf{c}_i) + \hat{\sigma}_p(\mathbf{c}_i)\,\tilde{r}_{i,p}^{\text{harm}}$.
- **Acceptance benchmark:** Match or beat official `ComBatLS` on `IXI SynthSeg n=204` (`Sex log-var MAE <= 0.095`, `Age-het MAE <= 0.047`) and `ABIDE-I FS6 n=1,034` while retaining `BW-OT`'s superior `RF Site AUC`, `CovFrob`, `+10%` statistical power, and `>30×` speedup.

#### P2.2 — Exact Nested Longitudinal REML & Random Slopes (`Longitudinal BW-OT v2`) — *Completed*
- **Gap addressed:** In strictly nested longitudinal designs (`subject ⊂ site`, `OASIS-2`), `Longitudinal Shrink-Quantile + BW-OT` achieved `2.05×` lower individual slope MAE (`0.00288` vs. `0.00591`) and higher slope $\rho$ (`0.736` vs. `0.726`), while official REML `longCombat` stayed slightly closer to raw group `AD vs CN d` (`-0.638` vs. `-0.589`).
- **Technical specification:**
  - Add `lme_solver="ridge_blup" | "reml"` (exact sparse-Cholesky / `scipy.optimize` profile REML log-likelihood per feature in pure Python/SciPy — zero R dependency).
  - Support optional **random slopes** (`random_slope_col="time"`, i.e. `(1 + time | subject)`), preserving individual biological trajectories while preventing nested site-subject aliasing.
- **Acceptance benchmark:** Match official `longCombat` on nested `OASIS-2` `AD vs CN d` (`<= -0.63`) while preserving `Longitudinal BW-OT`'s `~2×` lower slope MAE and crossed `ON-Harmony` Pareto dominance (`RF <= 0.74`, `1-NN >= 59%`).

#### P2.3 — Unseen-Site Small-$N$ Calibration (`adapt_unseen_site`, Inspired by `PCNtoolkit` Mode B) — *Completed*
- **Gap addressed:** Pure categorical `BW-OT` passes scans from a brand-new site unchanged; clinical deployments routinely onboard new hospitals with $n_{\text{cal}} = 5\text{--}20$ local calibration scans.
- **Mathematical formulation:**
  - Given a frozen `TohoHarmonizer` storing $(\hat{\boldsymbol{\beta}}, \hat{\sigma}_{\text{bio}}, \bar{\boldsymbol{\mu}}, \mathbf{B}, \hat{\Sigma}_{\text{glob}}^{\text{LW}}, \bar{\mathbf{q}})$ and a small calibration batch $\mathbf{X}_{\text{new}}$ ($n_{\text{cal}}$ scans) from unseen site $s^*$:
    1. Residualize biological mean/scale using frozen $(\hat{\boldsymbol{\beta}}, \hat{\sigma}_{\text{bio}})$.
    2. Compute double-shrunk $(\hat{\boldsymbol{\mu}}_{s^*}, \tilde{\Sigma}_{s^*})$ blending $\hat{\Sigma}_{s^*}^{\text{LW}}$ with frozen $\hat{\Sigma}_{\text{glob}}^{\text{LW}}$ via $\alpha_{s^*} = \min(1, n_{\text{cal}} / \max(2P, 12))$.
    3. Compute the closed-form Monge-Brenier map $\mathbf{A}_{s^*} = \tilde{\Sigma}_{s^*}^{-1/2}(\tilde{\Sigma}_{s^*}^{1/2}\mathbf{B}\tilde{\Sigma}_{s^*}^{1/2})^{1/2}\tilde{\Sigma}_{s^*}^{-1/2}$ in milliseconds—**zero access to original training sites required**.
    4. Optionally register shrunk quantile knots for $s^*$ once $n_{\text{cal}} \ge 25$.
- **Acceptance benchmark:** Sweep $n_{\text{cal}} \in \{3, 5, 8, 12, 20, 30\}$ on held-out `ABIDE-I` unseen sites (`LEUVEN`, `UCLA`, `USM`) & `ON-Harmony`; verify monotonic `Site η²` and `RF Site AUC` reduction without degrading biological `Age R²` or `Sex AUC`.

#### P2.4 — Federated `BW-OT` (`fit_federated`) — *Experimental proof of concept*
- **Gap addressed:** Multi-center consortia (including `Nipoppy` + `FedBioMed`) cannot pool raw subject rows across hospital firewalls, yet need exact multi-site covariance harmonization.
- **Mathematical formulation (2 communication rounds of per-site statistics):**
  - *Round 1 (Covariate sufficient statistics):* Each site $s$ computes and sends only aggregate cross-products $(n_s, \mathbf{C}_s^\top\mathbf{C}_s, \mathbf{C}_s^\top\mathbf{X}_s, \sum \mathbf{C}_s, \sum \mathbf{X}_s)$. Aggregator solves exact pooled Ridge $(\hat{\boldsymbol{\beta}}, \hat{\boldsymbol{\gamma}}_s)$ and broadcasts $\hat{\boldsymbol{\beta}}$ (plus pooled residual mean/SD for standardization).
  - *Round 2 (Covariance & optional quantile moments):* Each site computes local residualized Ledoit-Wolf moments $(n_s, \hat{\boldsymbol{\mu}}_s, \hat{\Sigma}_s^{\text{LW}})$ (and up to 101 quantiles per feature $\mathbf{q}_s$, limited by the site size, if `quantile_pre` applies). Aggregator computes exact pooled $\hat{\Sigma}_{\text{glob}}^{\text{LW}}$, double-shrunk $\tilde{\Sigma}_s$, fixed-point barycenter $(\bar{\boldsymbol{\mu}}, \mathbf{B})$, and sends each site its private $P \times P$ map $\mathbf{A}_s$ (plus $\bar{\mathbf{q}}$).
  - *Disclosure limits:* minimum site size (`min_site_n`) and minimum group size (`min_cell_n`). There is no secure aggregation or differential privacy. The docstring of `toho.federated` lists what is sent and the remaining risks.
- **Acceptance benchmark:** Assert **equivalence (`max_abs_diff < 1e-6`)** between pooled `BW-OT` with `robust=False` and federated `BW-OT` with equal spline bounds and quantiles across `ABIDE-I` (17 sites), `IXI` (3 sites), and `ON-Harmony` (8 sites).

---

### Phase 3 — Continuous Nuisance Conditioning & Multi-Batch Nesting (`v0.3.0`) — *Completed*

#### P3.1 — Continuous Nuisance / IQM-Conditioned Hybrid `BW-OT` (Inspired by `BARTharm`) — *Completed*
- **Gap addressed:** When categorical `site_id` is missing, unknown (brand-new scanner), or drifts mid-study due to software/coil changes, `BARTharm` showed that continuous acquisition-physics features (e.g., `ghibli` IQMs) remove ~60% of site variance zero-shot.
- **Technical specification:**
  - Support `nuisance_cols=[...]` alongside or instead of `site_col`:
    - *Site-ID-free mode (`site_col=None, nuisance_cols=iqm_cols`):* Fit regularized additive spline / ridge nuisance model $\hat{\mu}(\mathbf{M}_{\text{nuis}})$ jointly with biological covariates $\hat{\tau}(\mathbf{C}_{\text{bio}})$ (explicitly orthogonalizing nuisance features against protected biological covariates so `Sex AUC` is not attenuated).
    - *Hybrid mode (`site_col` + `nuisance_cols`):* Remove continuous within-site acquisition drift first, then apply `BW-OT` across sites.
- **Acceptance benchmark:** Match or beat official `BARTharm` on `ABIDE-I` FS6 (`n=1,034` + 3 unseen sites `LEUVEN`/`UCLA`/`USM`) zero-shot unseen-site `Site η²` reduction while running `>100×` faster and preserving `Sex AUC`.

#### P3.2 — Topology-Aware Nested / Multi-Batch Harmonization (Hierarchical & Crossed Joint-Mean `BW-OT`) — *Completed*
- **Gap addressed:** Multi-center studies frequently carry multiple batch variables (e.g., `vendor`, `head_coil`, `site_id`), spanning both **nested hierarchies** (`site_id ⊂ vendor`) and **crossed designs** (`vendor × coil × hospital`).
- **Technical specification:**
  - Accept `site_col=["vendor", "coil", "site_id"]` with `multibatch_strategy="auto" | "hierarchical" | "sequential"` and automatic $O(N)$ topology detection:
    - *Nested hierarchies (`nested_hierarchical`):* Single-pass **Hierarchical `BW-OT`** with a nested-ANOVA Empirical-Bayes parent covariance ladder ($\tilde{\Sigma}_s = \alpha_s \hat{\Sigma}_s^{\text{LW}} + (1 - \alpha_s)\tilde{\Sigma}_{v(s)}$) and automatic zero-shot parent fallback for unseen sites from known vendors (falling back to global shrinkage when parent labels carry no real covariance structure).
    - *Crossed designs (`crossed_joint_mean`):* Joint additive mean deconfounding across all crossed factors simultaneously (eliminating stage-order mean bounce-back) followed by Wishart covariance-gated `BW-OT` passes (`batch_min_cov_relevance=0.15`), skipping mean-only factors automatically.
    - *Explicit sequential (`sequential`):* Optional `OPNested`-style greedy/user-ordered chaining with `batch_min_eta2` redundant-level skipping and per-level `audit_harmonization()` reporting.
- **Acceptance benchmark:** Verified on `hierarchical_small_n` (`tiny_R2`: `0.716 → 0.815`, zero-shot unseen `R2`: `-0.006 → 0.737`) and `crossed_multibatch` (`true_R2`: `0.829` sequential → `0.869` joint-mean + cov-gated, with mean-only `site_id` OT auto-skipped).

---

## 3. Planned Integration Back into `ghibli` (Deferred Until Mature)

Once `toho` reaches maturity (`v0.1.0`–`v0.2.0`), `ghibli` can optionally declare `toho` as a dependency and keep `fit_transform_bures_wasserstein_ot_split` as a thin compatibility wrapper with zero breaking changes to existing `ghibli` users or benchmarks.
