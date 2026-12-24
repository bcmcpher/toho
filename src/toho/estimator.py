"""Scikit-learn compatible Transport-Optimal Harmonization Operator (`TohoHarmonizer`) and functional API.

Provides:
- `TohoHarmonizer` (alias `BWOTHarmonizer`): stateful `BaseEstimator` / `TransformerMixin`
  implementing strictly train-fitted multi-site harmonization with exact analytical
  `inverse_transform()`, unseen-site calibration (`adapt_unseen_site()`), and pickle-free
  `.toho` / `.npz` serialization (`save()` / `load()`).
- `harmonize_table()`: one-line pooled DataFrame harmonization with optional diagnostic audit.
- `TohoRegimeWarning`: warning emitted when small-N site counts trigger safety guardrails.
"""

from __future__ import annotations

import copy
import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from toho.covariates import (
    ConfoundedMode,
    CovariateDesignEncoder,
    _huber_location,
    check_site_confounding,
    compute_robust_outlier_stats,
    fit_covariate_and_site_effects,
    fit_covariate_effects,
    fit_log_scale_effects,
)
from toho.diagnostics import HarmonizationAudit, _mean_site_eta2, audit_harmonization
from toho.domains import DomainLinkTransform, DomainMode, FeatureDomain
from toho.longitudinal import LMESolverMode, LongitudinalLMEEffects
from toho.nuisance import ContinuousNuisanceModel, NuisanceAlphaMode
from toho.quantile import QuantileBarycenterMap
from toho.transport import (
    BuresWassersteinMap,
    CovShrinkageMode,
    compute_batch_cov_relevance,
)

if TYPE_CHECKING:
    from toho.federated import FederatedFitReport

_EPS = 1e-8
_SCHEMA_VERSION = "0.3.1"
_SUPPORTED_SCHEMA_MAJOR = 0
_MAX_SUPPORTED_SCHEMA_MINOR = 3

BatchOrderMode = Literal["auto", "given"]
MultibatchStrategy = Literal["auto", "hierarchical", "sequential"]
RobustMode = bool | Literal["auto"]


def _is_nested_in(child_arr: np.ndarray, parent_arr: np.ndarray) -> bool:
    """Return True if every unique value in `child_arr` maps to exactly one value in `parent_arr`."""
    mapping: dict[str, str] = {}
    for c_val, p_val in zip(child_arr, parent_arr, strict=True):
        cs = str(c_val)
        ps = str(p_val)
        prev = mapping.get(cs)
        if prev is None:
            mapping[cs] = ps
        elif prev != ps:
            return False
    return True


def _analyze_batch_topology(
    batch_dict: dict[str, np.ndarray],
) -> tuple[bool, list[list[str]]]:
    """Detect nested chains vs. crossed factors across batch columns in O(N * B^2).

    Returns
    -------
    tuple[bool, list[list[str]]]
        `(is_purely_nested, chains)` where each chain is ordered coarsest -> finest
        (strictly increasing cardinality). If `is_purely_nested` is True, `len(chains) == 1`
        and every column belongs to a single nested hierarchy (e.g., `["vendor", "site_id"]`).
    """
    cols = list(batch_dict.keys())
    n_uniq = {c: int(len(np.unique(batch_dict[c]))) for c in cols}
    ordered = sorted(cols, key=lambda c: (n_uniq[c], cols.index(c)))

    # Purely nested check along cardinality-sorted order
    if all(_is_nested_in(batch_dict[ordered[i + 1]], batch_dict[ordered[i]]) for i in range(len(ordered) - 1)):
        # Drop exact 1-to-1 alias parents with identical cardinality (keep finest label)
        dedup: list[str] = []
        for c in ordered:
            if dedup and n_uniq[c] == n_uniq[dedup[-1]] and _is_nested_in(batch_dict[dedup[-1]], batch_dict[c]):
                dedup[-1] = c
            else:
                dedup.append(c)
        return (True, [dedup])

    # Partially nested / crossed: group any strictly nested parent -> child pairs into chains
    # For each column c, find its finest strict parent p (largest n_uniq[p] < n_uniq[c] with c nested in p)
    direct_parent: dict[str, str | None] = {}
    children_of: dict[str, list[str]] = {c: [] for c in ordered}
    for idx, c in enumerate(ordered):
        best_p: str | None = None
        for p in reversed(ordered[:idx]):
            if n_uniq[p] < n_uniq[c] and _is_nested_in(batch_dict[c], batch_dict[p]):
                best_p = p
                break
        direct_parent[c] = best_p
        if best_p is not None:
            children_of[best_p].append(c)

    # Leaves are columns with no children; each leaf traces its unique chain up to its root
    leaves = [c for c in ordered if not children_of[c]]
    chains: list[list[str]] = []
    for leaf in leaves:
        chain = [leaf]
        cur = direct_parent[leaf]
        while cur is not None:
            chain.append(cur)
            cur = direct_parent[cur]
        chain.reverse()
        chains.append(chain)
    return (False, chains)


def _normalize_site_col(
    site_col: str | Sequence[str] | None,
) -> tuple[str | None, list[str] | None]:
    """Normalize `site_col` into `(single_site_col, multi_batch_cols)`.

    Returns:
      - `(None, None)` for site-ID-free mode (`site_col=None`).
      - `(col, None)` for single-batch mode (`str` or length-1 sequence).
      - `(None, cols)` for multi-batch sequential mode (sequence of >= 2 unique column names).
    """
    if site_col is None:
        return (None, None)
    if isinstance(site_col, str):
        return (site_col, None)
    if isinstance(site_col, Sequence):
        cols = list(dict.fromkeys(str(c) for c in site_col))
        if len(cols) == 0:
            raise ValueError(
                "site_col sequence must not be empty; pass site_col=None for site-ID-free mode."
            )
        if len(cols) == 1:
            return (cols[0], None)
        return (None, cols)
    raise TypeError(
        f"site_col must be a str, a sequence of str, or None; got {type(site_col)!r}."
    )


def _coerce_id_array(
    values: pd.Series | Sequence[Any] | np.ndarray,
    name: str,
) -> np.ndarray:
    """Validate that an identifier column/array has no missing values and return a string ndarray."""
    if isinstance(values, pd.Series):
        if bool(values.isna().any()):
            raise ValueError(f"{name} contains missing (NaN/None) values.")
        return values.astype(str).to_numpy()
    arr_obj = np.asarray(values, dtype=object)
    if bool(np.any(pd.isna(arr_obj))):
        raise ValueError(f"{name} contains missing (NaN/None) values.")
    return arr_obj.astype(str)


def _validate_schema_version(raw_version: Any) -> tuple[int, int, int]:
    """Parse and validate `.toho` archive schema version for compatibility."""
    if not isinstance(raw_version, str):
        raise ValueError(
            f"Invalid or missing schema_version in toho model archive: {raw_version!r}."
        )
    parts = raw_version.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Malformed schema_version in toho model archive: {raw_version!r}.")
    major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
    if major != _SUPPORTED_SCHEMA_MAJOR or minor > _MAX_SUPPORTED_SCHEMA_MINOR:
        raise ValueError(
            f"Unsupported toho model schema_version {raw_version!r}; "
            f"this version of toho supports schema versions "
            f"{_SUPPORTED_SCHEMA_MAJOR}.0.x–{_SUPPORTED_SCHEMA_MAJOR}.{_MAX_SUPPORTED_SCHEMA_MINOR}.x."
        )
    return (major, minor, patch)


def _compute_site_skew_excess(
    resid: np.ndarray,
    sites: np.ndarray,
    *,
    min_site_n: int = 4,
) -> float:
    """Return max across eligible sites of mean_feature(|skewness|) above Gaussian floor sqrt(6/n_s)."""
    uniq_sites = np.unique(sites)
    if len(uniq_sites) == 0 or resid.shape[1] == 0:
        return 0.0
    min_req = max(4, int(min_site_n))
    best = 0.0
    for s in uniq_sites:
        xs = resid[sites == s]
        n_s = int(xs.shape[0])
        if n_s < min_req:
            continue
        centered = xs - np.mean(xs, axis=0, keepdims=True)
        m2 = np.mean(centered**2, axis=0)
        m3 = np.mean(centered**3, axis=0)
        valid = m2 > (_EPS**2)
        sk = np.zeros(resid.shape[1], dtype=np.float64)
        sk[valid] = np.abs(m3[valid] / (m2[valid] ** 1.5))
        excess_s = float(np.mean(sk)) - float(np.sqrt(6.0 / float(n_s)))
        if excess_s > best:
            best = excess_s
    return best


class TohoRegimeWarning(UserWarning):
    """Warning emitted when small-N site counts trigger a harmonization regime guardrail."""


class TohoHarmonizer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Transport-Optimal Harmonization Operator (`toho`) via Regularized Bures-Wasserstein OT.

    Implements a strictly train-fitted, leakage-free multi-stage harmonization pipeline:
      1. **Biological & longitudinal residualization (`Stage 1a`):** Joint Ridge-OLS (cross-sectional)
         or block-diagonal mixed-effects (`subject_col`, `lme_solver="ridge_blup" | "reml"`,
         optional `random_slope_col`) over `[Site_OH | C]` using numeric, auto-categorical, and
         cubic B-spline covariates.
      2. **Optional biological log-scale whitening (`Stage 1b`, `heteroscedastic=True`):**
         Penalized Gamma-GLM Fisher scoring (`BW-OT-LS`) estimating smooth covariate-dependent
         variance so lifespan/sex heteroscedasticity is preserved through transport.
      3. **Optional marginal quantile pre-alignment (`Stage 2`):** Monotone 1D Wasserstein-1 /
         Empirical-Bayes `Shrink-Quantile` transport (`quantile_pre="auto"` activates when
         `min_site_n >= quantile_auto_min_n` and excess site skewness >= `quantile_auto_min_skew`,
         falling back safely to affine `BW-OT` on small-N or symmetric Gaussian regimes).
      4. **Double-shrinkage covariance & Monge-Brenier transport (`Stages 3–4`):** Per-site
         Ledoit-Wolf covariance blended toward pooled global Ledoit-Wolf covariance by
         `alpha_s = min(1, n_s / max(2*P, 12))`, aligned onto the Bures-Wasserstein Fréchet
         barycenter (or pinned `reference_site`) via the unique SPD pushforward `A_s`.

    Parameters
    ----------
    feature_cols : Sequence[str], optional
        Feature columns to harmonize. Required when `X` is a `DataFrame`. Ignored for arrays.
    site_col : str, Sequence[str], or None, default="site_id"
        Batch column specification:
        - `str`: standard single categorical batch / site harmonization.
        - `None`: site-ID-free mode using continuous nuisance covariates (`nuisance_cols` /
          `nuisance_spline_cols`) for zero-shot harmonization of unseen scanners.
        - `Sequence[str]` (>= 2 names): sequential multi-batch harmonization (`P3.2`) over
          nested or crossed batch factors (e.g., `["vendor", "coil", "site_id"]`).
    covar_cols : Sequence[str], optional
        Biological covariates whose effects should be preserved during harmonization. Numeric
        and categorical/boolean columns are detected automatically.
    spline_cols : Sequence[str], optional
        Numeric covariates modeled with cubic B-splines (linear boundary extrapolation) rather
        than linear slopes.
    nuisance_cols : Sequence[str], optional
        Continuous or categorical acquisition-nuisance covariates (e.g., image quality metrics /
        IQMs) whose effects should be removed (`P3.1`). Works in both site-ID-free mode
        (`site_col=None`) and hybrid mode (`site_col` + `nuisance_cols`).
    nuisance_spline_cols : Sequence[str], optional
        Numeric nuisance columns expanded with cubic B-splines (linear boundary extrapolation).
    nuisance_ridge_alpha : float or "gcv", default="gcv"
        Per-feature ridge penalty for continuous nuisance removal. `"gcv"` performs vectorized
        closed-form SVD Generalized Cross-Validation with an automatic null-model guardrail
        shrinking irrelevant nuisance features to zero.
    orthogonalize_nuisance : bool, default=True
        If True (default), projects nuisance features strictly orthogonal to `[1, C_bio]` on
        training data before subtraction so protected biological covariates cannot be attenuated
        when nuisance correlates with biology. If False, subtracts centered nuisance directly
        using the joint Frisch-Waugh-Lovell slope.
    batch_order : {"auto", "given"}, default="auto"
        Execution order for sequential multi-batch `site_col=[...]`. `"auto"` greedily selects the
        remaining batch factor with highest covariate-adjusted residual `eta^2` at each pass;
        `"given"` follows the user-supplied order.
    batch_min_eta2 : float, default=0.005
        Minimum covariate-adjusted residual `eta^2` required to run a sequential multi-batch stage.
    multibatch_strategy : {"auto", "hierarchical", "sequential"}, default="auto"
        Strategy when `site_col` contains multiple batch columns (`P3.2`):
        - `"auto"`: Automatically detects batch topology on training data. Strictly nested
          hierarchies (e.g., `site_id ⊂ vendor`) use a single-pass **Hierarchical `BW-OT`** with
          Empirical-Bayes parent covariance shrinkage and zero-shot parent fallback for unseen sites.
          Crossed factors (e.g., `vendor × coil × hospital`) use **Joint Additive Mean**
          deconfounding followed by **Covariance-Gated `BW-OT`** (unless `batch_order="given"` or
          per-level `reference_site` requires sequential ordering).
        - `"hierarchical"`: Enforce single-pass Hierarchical `BW-OT` (raises `ValueError` if batch
          columns are not strictly nested).
        - `"sequential"`: Run explicit sequential `OPNested`-style `BW-OT` passes.
    batch_min_cov_relevance : float, default=0.15
        Minimum Empirical-Bayes Wishart covariance relevance `gamma in [0, 1]` required to run a
        covariance `BW-OT` pass on a crossed batch factor after joint additive mean removal.
    subject_col : str, optional
        Subject identifier column enabling Longitudinal `BW-OT`. Unseen test subjects strictly
        receive zero random effects (`u = 0`) at `transform()` time.
    random_slope_col : str, optional
        Numeric time/visit column enabling correlated `(1 + col | subject)` random slopes when
        `subject_col` is also set.
    lme_solver : {"ridge_blup", "reml"}, default="ridge_blup"
        Longitudinal mixed-effects solver (`"ridge_blup"` fast 2-pass Empirical-Bayes or
        `"reml"` exact block-diagonal Profile REML).
    quantile_pre : bool or "auto", default="auto"
        Controls Stage 2 marginal quantile pre-alignment. `"auto"` enables `Shrink-Quantile`
        only when `min_site_n >= quantile_auto_min_n` and site skewness exceeds
        `quantile_auto_min_skew`.
    quantile_auto_min_n : int, default=25
        Minimum per-site training sample size required to auto-enable quantile pre-alignment
        and to register quantile knots in `adapt_unseen_site()`.
    quantile_auto_min_skew : float, default=0.35
        Minimum excess per-site residual skewness above the Gaussian sampling floor `sqrt(6/n_s)`
        required for `quantile_pre="auto"` to activate. Set to `0.0` for sample-size gating only.
    n_quantiles : int, default=101
        Number of uniform probability knots in `[0.01, 0.99]` for Stage 2 quantile maps.
    quantile_shrinkage_n0 : float, default=25.0
        Empirical-Bayes prior sample size shrinking site quantile shapes toward the barycenter
        shape by `w_s = n_s / (n_s + n0)` (`0.0` = unshrunk empirical W1 quantiles).
    cov_shrinkage : {"double", "lw", "none"}, default="double"
        Site covariance regularization mode (`"double"` blends per-site and global Ledoit-Wolf).
    reference_site : str or Mapping[str, str], optional
        Optional canonical training site onto which all other sites are mapped (leaving the
        reference site strictly invariant). In multi-batch mode, may be a mapping
        `{batch_col: ref_value}`. When `None`, maps to the Bures-Wasserstein barycenter.
    n_knots : int, default=4
        Number of B-spline knots used for each column in `spline_cols`.
    ridge_alpha : float, default=1e-2
        Ridge regularization strength applied to biological covariate slopes (site intercepts
        remain unpenalized).
    barycenter_iter : int, default=12
        Maximum Alvarez-Esteban fixed-point iterations for the Bures-Wasserstein barycenter.
    heteroscedastic : bool, default=False
        If True, enables `BW-OT-LS` biological log-scale whitening/restoration across covariates.
    scale_ridge_alpha : float, default=1.0
        Ridge regularization strength on biological log-variance slopes when `heteroscedastic=True`.
    scale_log_clip : float, default=2.0
        Symmetric bound on predicted biological log-SD multipliers (`exp(±scale_log_clip)`).
    return_features_only : bool, default=False
        If True, `transform()` and `inverse_transform()` return a 2D `float64` NumPy array of
        harmonized features even when `X` is a DataFrame (useful inside `sklearn.pipeline.Pipeline`).
    on_confounded : {"error", "warn"}, default="error"
        Response when a covariate, or a combination of covariates, varies only between sites. Its
        effect cannot be separated from the site effect, so harmonization would remove it.
        Strong but incomplete confounding always gives a `TohoRegimeWarning`.

    Attributes
    ----------
    feature_cols_ : list[str]
        Resolved ordered feature names fitted by the harmonizer.
    n_features_in_ : int
        Number of harmonized features `P`.
    site_counts_ : dict[str, int]
        Sample count per training (and adapted) site.
    quantile_active_ : bool
        Whether Stage 2 marginal quantile transport is active on this fitted model.
    quantile_skew_excess_ : float
        Measured excess between-site residual skewness used by `quantile_pre="auto"`.
    use_longitudinal_ : bool
        Whether longitudinal random-effects residualization is active.
    heteroscedastic_active_ : bool
        Whether Stage 1b `BW-OT-LS` biological log-scale preservation is active.
    nuisance_active_ : bool
        Whether Stage 1c continuous nuisance removal (`P3.1`) is active.
    nuisance_alphas_ : ndarray or None
        Per-feature GCV-selected (or fixed) ridge penalties for continuous nuisance removal
        (`np.inf` indicates a feature shrunk to zero nuisance effect).
    is_multibatch_ : bool
        Whether sequential multi-batch harmonization (`P3.2`) is active.
    batch_order_ : list[str]
        Executed batch column order in multi-batch mode (or `[site_col]` / `[]` otherwise).
    batch_skipped_ : list[str]
        Multi-batch columns skipped because residual covariate-adjusted `eta^2 < batch_min_eta2`.
    batch_skipped_levels_ : dict[str, list[str]]
        Training levels of each skipped column of a sequential model, used to detect unseen levels.
    batch_variance_history_ : list[dict[str, float]]
        Covariate-adjusted `eta^2` across all batch columns before harmonization and after each
        multi-batch pass.
    fit_warnings_ : list[str]
        Informational guardrail warning messages recorded during `fit()`.
    is_fitted_ : bool
        True once `fit()` has completed.
    """

    feature_cols_: list[str]
    n_features_in_: int
    site_counts_: dict[str, int]
    quantile_active_: bool
    quantile_skew_excess_: float
    use_longitudinal_: bool
    heteroscedastic_active_: bool
    nuisance_active_: bool
    nuisance_alphas_: np.ndarray | None
    has_site_: bool
    is_multibatch_: bool
    multibatch_topology_: str
    parent_cols_: list[str]
    leaf_site_col_: str | None
    parent_cov_weights_: dict[str, float]
    batch_cov_relevances_: dict[str, float]
    joint_batch_mean_model_: ContinuousNuisanceModel | None
    joint_batch_mean_cols_: list[str]
    batch_cols_: list[str]
    batch_order_: list[str]
    batch_skipped_: list[str]
    batch_skipped_levels_: dict[str, list[str]]
    batch_stages_: list[TohoHarmonizer]
    batch_stage_cols_: list[str | None]
    batch_stage_parent_cols_: list[list[str]]
    batch_variance_history_: list[dict[str, float]]
    fit_warnings_: list[str]
    covariate_encoder_: CovariateDesignEncoder
    nuisance_model_: ContinuousNuisanceModel | None
    lme_: LongitudinalLMEEffects | None
    long_mu_: np.ndarray | None
    long_sd_: np.ndarray | None
    beta_: np.ndarray | None
    scale_beta_: np.ndarray | None
    scale_target_intercept_: np.ndarray | None
    scale_site_offsets_: dict[str, np.ndarray]
    quantile_map_: QuantileBarycenterMap | None
    resid_mean_: np.ndarray
    resid_scale_: np.ndarray
    bw_map_: BuresWassersteinMap | None
    robust_active_: bool
    robust_outlier_frac_: float
    robust_max_z_: float
    domain_link_: DomainLinkTransform
    domain_active_: bool
    feature_domains_: list[FeatureDomain]
    is_fitted_: bool

    # True on the internal stages of a multi-batch model. The outer model runs the input checks.
    _is_stage: bool = False

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        site_col: str | Sequence[str] | None = "site_id",
        covar_cols: Sequence[str] | None = None,
        spline_cols: Sequence[str] | None = None,
        nuisance_cols: Sequence[str] | None = None,
        nuisance_spline_cols: Sequence[str] | None = None,
        nuisance_ridge_alpha: NuisanceAlphaMode = "gcv",
        orthogonalize_nuisance: bool = True,
        nuisance_clip_quantiles: tuple[float, float] | None = (0.005, 0.995),
        nuisance_cv_groups: str | None = None,
        batch_order: BatchOrderMode = "auto",
        batch_min_eta2: float = 0.005,
        multibatch_strategy: MultibatchStrategy = "auto",
        batch_min_cov_relevance: float = 0.15,
        subject_col: str | None = None,
        random_slope_col: str | None = None,
        lme_solver: LMESolverMode = "ridge_blup",
        quantile_pre: bool | Literal["auto"] = "auto",
        quantile_auto_min_n: int = 25,
        quantile_auto_min_skew: float = 0.35,
        n_quantiles: int = 101,
        quantile_shrinkage_n0: float = 25.0,
        cov_shrinkage: CovShrinkageMode = "double",
        reference_site: str | Mapping[str, str] | None = None,
        n_knots: int = 4,
        ridge_alpha: float = 1e-2,
        barycenter_iter: int = 12,
        heteroscedastic: bool = False,
        scale_ridge_alpha: float = 1.0,
        scale_log_clip: float = 2.0,
        robust: RobustMode = "auto",
        robust_huber_k: float = 1.5,
        domain_mode: DomainMode = "none",
        return_features_only: bool = False,
        on_confounded: ConfoundedMode = "error",
    ) -> None:
        self.feature_cols = feature_cols
        self.site_col = site_col
        self.covar_cols = covar_cols
        self.spline_cols = spline_cols
        self.nuisance_cols = nuisance_cols
        self.nuisance_spline_cols = nuisance_spline_cols
        self.nuisance_ridge_alpha = nuisance_ridge_alpha
        self.orthogonalize_nuisance = orthogonalize_nuisance
        self.nuisance_clip_quantiles = nuisance_clip_quantiles
        self.nuisance_cv_groups = nuisance_cv_groups
        self.batch_order = batch_order
        self.batch_min_eta2 = batch_min_eta2
        self.multibatch_strategy = multibatch_strategy
        self.batch_min_cov_relevance = batch_min_cov_relevance
        self.subject_col = subject_col
        self.random_slope_col = random_slope_col
        self.lme_solver = lme_solver
        self.quantile_pre = quantile_pre
        self.quantile_auto_min_n = quantile_auto_min_n
        self.quantile_auto_min_skew = quantile_auto_min_skew
        self.n_quantiles = n_quantiles
        self.quantile_shrinkage_n0 = quantile_shrinkage_n0
        self.cov_shrinkage = cov_shrinkage
        self.reference_site = reference_site
        self.n_knots = n_knots
        self.ridge_alpha = ridge_alpha
        self.barycenter_iter = barycenter_iter
        self.heteroscedastic = heteroscedastic
        self.scale_ridge_alpha = scale_ridge_alpha
        self.scale_log_clip = scale_log_clip
        self.robust = robust
        self.robust_huber_k = robust_huber_k
        self.domain_mode = domain_mode
        self.return_features_only = return_features_only
        self.on_confounded = on_confounded

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled harmonizer, and reject one that an earlier version wrote."""
        if "on_confounded" not in state or (
            state.get("is_fitted_", False) and "batch_skipped_levels_" not in state
        ):
            raise ValueError(
                "This pickled or .joblib model was saved by an earlier version of toho and cannot be "
                "used. Refit the model, and save it as .toho to keep it readable by later versions."
            )
        super().__setstate__(state)

    def _check_confounding(
        self,
        cov_input: pd.DataFrame | np.ndarray | None,
        batches: Mapping[str, np.ndarray],
    ) -> None:
        """Raise or warn when a covariate cannot be separated from the batch columns."""
        enc = CovariateDesignEncoder(
            covar_cols=self.covar_cols, spline_cols=self.spline_cols, n_knots=self.n_knots
        )
        c_arr = enc.fit_transform(cov_input)
        if c_arr is None:
            return
        dummies: list[np.ndarray] = []
        site_ss: dict[str, np.ndarray] = {}
        for col, labels in batches.items():
            for level in np.unique(labels).tolist():
                mask = labels == level
                dummies.append(mask.astype(np.float64))
                c_s = c_arr[mask]
                site_ss[f"{col}={level}" if len(batches) > 1 else str(level)] = np.sum(
                    (c_s - np.mean(c_s, axis=0)) ** 2, axis=0
                )
        design = np.column_stack(dummies)
        coef, _, design_rank, _ = np.linalg.lstsq(design, c_arr, rcond=None)
        resid = c_arr - design @ coef
        centered = c_arr - np.mean(c_arr, axis=0)
        for msg in check_site_confounding(
            resid.T @ resid,
            centered.T @ centered,
            enc.output_sources(),
            site_ss,
            within_dof=c_arr.shape[0] - int(design_rank),
            on_confounded=self.on_confounded,
        ):
            self.fit_warnings_.append(msg)
            warnings.warn(msg, TohoRegimeWarning, stacklevel=3)

    def _unseen_batch_levels(
        self,
        sites_arr: np.ndarray | None,
        batch_dict: dict[str, np.ndarray] | None,
    ) -> dict[str, dict[str, int]]:
        """Count rows per batch level that no fitted map covers, as `{column: {level: n_rows}}`."""
        candidates: list[tuple[str, np.ndarray]] = []
        if not self.is_multibatch_:
            if sites_arr is not None and self.bw_map_ is not None:
                known = list(self.bw_map_.site_maps_)
                name = self.leaf_site_col_ or "sites"
                candidates.append((name, sites_arr[~np.isin(sites_arr, known)]))
        elif batch_dict is not None and self.multibatch_topology_ == "nested_hierarchical":
            assert self.leaf_site_col_ is not None and self.bw_map_ is not None
            leaf = batch_dict[self.leaf_site_col_]
            covered = np.isin(leaf, list(self.bw_map_.site_maps_))
            for pcol, pmaps in zip(self.parent_cols_, self.bw_map_.parent_maps_, strict=True):
                covered |= np.isin(batch_dict[pcol], list(pmaps))
            candidates.append((self.leaf_site_col_, leaf[~covered]))
        elif batch_dict is not None:
            # A level is covered by the joint mean model, or by a stage map added in adapt_unseen_site()
            stages = dict(zip(self.batch_stage_cols_, self.batch_stages_, strict=True))
            joint = self.joint_batch_mean_model_
            for col in self.joint_batch_mean_cols_ or [*self.batch_order_, *self.batch_skipped_]:
                if col in self.batch_skipped_ and col not in batch_dict:
                    continue  # transform() does not use a skipped column, so `sites` can omit it
                known_levels: set[str] = set()
                if joint is None and col in self.batch_skipped_:
                    if col not in self.batch_skipped_levels_:
                        continue  # saved before the levels were recorded
                    known_levels |= set(self.batch_skipped_levels_[col])
                if joint is not None and joint.encoder_ is not None:
                    joint_levels = joint.encoder_.known_categories(col)
                    if joint_levels is None:
                        continue
                    known_levels |= joint_levels
                stage = stages.get(col)
                if stage is not None and stage.bw_map_ is not None:
                    known_levels |= set(stage.bw_map_.site_maps_)
                candidates.append((col, batch_dict[col][~np.isin(batch_dict[col], list(known_levels))]))
        out: dict[str, dict[str, int]] = {}
        for col, unseen in candidates:
            if len(unseen):
                levels, counts = np.unique(unseen, return_counts=True)
                out[col] = {str(k): int(n) for k, n in zip(levels, counts, strict=True)}
        return out

    def _warn_unseen_levels(
        self,
        sites_arr: np.ndarray | None,
        batch_dict: dict[str, np.ndarray] | None,
        cov_input: pd.DataFrame | np.ndarray | None,
        nuis_input: pd.DataFrame | np.ndarray | None,
    ) -> None:
        """Emit one warning that lists unseen sites and unseen categories with row counts."""

        def _fmt(found: dict[str, dict[str, int]]) -> str:
            parts: list[str] = []
            for col, counts in found.items():
                shown = ", ".join(f"{k!r}: {n}" for k, n in list(counts.items())[:5])
                if len(counts) > 5:
                    shown += f", and {len(counts) - 5} more"
                parts.append(f"{col} {{{shown}}}")
            return "; ".join(parts)

        parts: list[str] = []
        sites_found = self._unseen_batch_levels(sites_arr, batch_dict)
        if sites_found:
            effect = (
                "They get the mean correction of the reference level, not their own"
                if self.joint_batch_mean_cols_
                else "Their site effect was not removed"
            )
            # A column whose stage was skipped at fit() has no map to extend
            can_adapt = not self.is_multibatch_ or all(c in self.batch_order_ for c in sites_found)
            advice = "Use adapt_unseen_site() to add them" if can_adapt else "Refit to include them"
            parts.append(f"Unseen sites (rows per level): {_fmt(sites_found)}. {effect}. {advice}.")
        cats_found = self.covariate_encoder_.unseen_category_counts(cov_input)
        for model in [self.nuisance_model_, *(st.nuisance_model_ for st in self.batch_stages_)]:
            if model is not None and model.encoder_ is not None:
                cats_found.update(model.encoder_.unseen_category_counts(nuis_input))
        if cats_found:
            parts.append(
                f"Unseen categories (rows per level): {_fmt(cats_found)}. "
                f"They are treated as the reference category."
            )
        if parts:
            # Level 4 is the caller: scikit-learn wraps transform() in one more frame
            warnings.warn(" ".join(parts), TohoRegimeWarning, stacklevel=4)

    def _validate_nuisance_overlap(self) -> None:
        bio_cols = set(self.covar_cols or []) | set(self.spline_cols or [])
        nuis_cols = set(self.nuisance_cols or []) | set(self.nuisance_spline_cols or [])
        overlap = sorted(bio_cols & nuis_cols)
        if overlap:
            raise ValueError(
                f"Columns cannot appear in both protected covariates (covar_cols/spline_cols) "
                f"and nuisance_cols/nuisance_spline_cols: {overlap}."
            )

    def _resolve_inputs(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None,
        covars: pd.DataFrame | np.ndarray | None,
        nuisance: pd.DataFrame | np.ndarray | None,
        subjects: Sequence[Any] | np.ndarray | None,
        random_slopes: Sequence[Any] | np.ndarray | None,
        is_fit: bool,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        dict[str, np.ndarray] | None,
        pd.DataFrame | np.ndarray | None,
        pd.DataFrame | np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        list[str] | None,
    ]:
        self._validate_nuisance_overlap()
        single_site_col, multi_batch_cols = _normalize_site_col(self.site_col)
        has_df_nuis = bool(self.nuisance_cols) or bool(self.nuisance_spline_cols)

        if isinstance(X, pd.DataFrame):
            if is_fit:
                if self.feature_cols is not None:
                    fcols = list(self.feature_cols)
                    missing = [c for c in fcols if c not in X.columns]
                    if missing:
                        raise ValueError(f"Missing feature_cols in DataFrame: {missing}")
                else:
                    raise ValueError(
                        "feature_cols is required when X is a DataFrame. Every listed column is "
                        "changed, so the features are not guessed from the numeric columns."
                    )
            else:
                fcols = list(self.feature_cols_)
                missing = [c for c in fcols if c not in X.columns]
                if missing:
                    raise ValueError(f"Missing feature_cols in DataFrame: {missing}")

            x_arr = X[fcols].to_numpy(dtype=np.float64)
            s_arr: np.ndarray | None = None
            batch_dict: dict[str, np.ndarray] | None = None
            if sites is not None:
                if isinstance(sites, Mapping):
                    batch_dict = {}
                    for bcol, bvals in sites.items():
                        arr = _coerce_id_array(bvals, f"sites[{bcol!r}]")
                        if len(arr) != x_arr.shape[0]:
                            raise ValueError(
                                f"Length of sites[{bcol!r}] ({len(arr)}) does not match X rows ({x_arr.shape[0]})."
                            )
                        batch_dict[str(bcol)] = arr
                else:
                    s_arr = _coerce_id_array(sites, "sites")
                    if len(s_arr) != x_arr.shape[0]:
                        raise ValueError(
                            f"Length of sites ({len(s_arr)}) does not match X rows ({x_arr.shape[0]})."
                        )
            elif multi_batch_cols is not None:
                batch_dict = {}
                for bcol in multi_batch_cols:
                    if bcol not in X.columns:
                        raise ValueError(f"site_col batch column {bcol!r} not found in DataFrame.")
                    batch_dict[bcol] = _coerce_id_array(X[bcol], f"site_col={bcol!r}")
            elif single_site_col is not None:
                if single_site_col not in X.columns:
                    raise ValueError(f"site_col={single_site_col!r} not found in DataFrame.")
                s_arr = _coerce_id_array(X[single_site_col], f"site_col={single_site_col!r}")

            cov_obj: pd.DataFrame | np.ndarray | None = covars if covars is not None else X
            nuis_obj: pd.DataFrame | np.ndarray | None = (
                nuisance if nuisance is not None else (X if has_df_nuis else None)
            )

            subj_arr: np.ndarray | None = None
            if subjects is not None:
                subj_arr = _coerce_id_array(subjects, "subjects")
                if len(subj_arr) != x_arr.shape[0]:
                    raise ValueError(
                        f"Length of subjects ({len(subj_arr)}) does not match X rows ({x_arr.shape[0]})."
                    )
            elif self.subject_col is not None:
                if self.subject_col in X.columns:
                    subj_arr = _coerce_id_array(X[self.subject_col], f"subject_col={self.subject_col!r}")
                elif is_fit:
                    raise ValueError(f"subject_col={self.subject_col!r} not found in DataFrame.")

            slope_arr: np.ndarray | None = None
            if random_slopes is not None:
                slope_arr = np.asarray(random_slopes, dtype=np.float64).ravel()
                if len(slope_arr) != x_arr.shape[0]:
                    raise ValueError(
                        f"Length of random_slopes ({len(slope_arr)}) does not match X rows ({x_arr.shape[0]})."
                    )
            elif self.random_slope_col is not None:
                if self.random_slope_col in X.columns:
                    slope_arr = X[self.random_slope_col].to_numpy(dtype=np.float64).ravel()
                elif is_fit:
                    raise ValueError(
                        f"random_slope_col={self.random_slope_col!r} not found in DataFrame."
                    )
            if slope_arr is not None and not np.all(np.isfinite(slope_arr)):
                raise ValueError("random_slope_col / random_slopes contains NaN or Inf values.")

            return (x_arr, s_arr, batch_dict, cov_obj, nuis_obj, subj_arr, slope_arr, fcols)

        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array; got shape {x_arr.shape}.")

        s_arr = None
        batch_dict = None
        if sites is not None:
            if isinstance(sites, Mapping):
                batch_dict = {}
                for bcol, bvals in sites.items():
                    arr = _coerce_id_array(bvals, f"sites[{bcol!r}]")
                    if len(arr) != x_arr.shape[0]:
                        raise ValueError(
                            f"Length of sites[{bcol!r}] ({len(arr)}) does not match X rows ({x_arr.shape[0]})."
                        )
                    batch_dict[str(bcol)] = arr
            else:
                sites_obj = np.asarray(sites, dtype=object)
                if sites_obj.ndim == 2:
                    if sites_obj.shape[0] != x_arr.shape[0]:
                        raise ValueError(
                            f"Rows of 2D sites ({sites_obj.shape[0]}) do not match X rows ({x_arr.shape[0]})."
                        )
                    if multi_batch_cols is not None and len(multi_batch_cols) == sites_obj.shape[1]:
                        bnames = multi_batch_cols
                    else:
                        bnames = [f"batch_{j}" for j in range(sites_obj.shape[1])]
                    batch_dict = {
                        bnames[j]: _coerce_id_array(sites_obj[:, j], f"sites[:, {j}]")
                        for j in range(sites_obj.shape[1])
                    }
                else:
                    s_arr = _coerce_id_array(sites, "sites")
                    if len(s_arr) != x_arr.shape[0]:
                        raise ValueError(
                            f"Length of sites ({len(s_arr)}) does not match X rows ({x_arr.shape[0]})."
                        )
        elif single_site_col is not None or multi_batch_cols is not None:
            raise ValueError(
                "`sites` must be provided when passing a NumPy array to TohoHarmonizer "
                "(or set site_col=None with nuisance=... for site-ID-free mode)."
            )

        subj_arr = _coerce_id_array(subjects, "subjects") if subjects is not None else None
        if subj_arr is not None and len(subj_arr) != x_arr.shape[0]:
            raise ValueError(
                f"Length of subjects ({len(subj_arr)}) does not match X rows ({x_arr.shape[0]})."
            )
        slope_arr = (
            np.asarray(random_slopes, dtype=np.float64).ravel() if random_slopes is not None else None
        )
        if slope_arr is not None:
            if len(slope_arr) != x_arr.shape[0]:
                raise ValueError(
                    f"Length of random_slopes ({len(slope_arr)}) does not match X rows ({x_arr.shape[0]})."
                )
            if not np.all(np.isfinite(slope_arr)):
                raise ValueError("random_slopes contains NaN or Inf values.")
        return (x_arr, s_arr, batch_dict, covars, nuisance, subj_arr, slope_arr, None)

    def _fit_single_site_core(
        self,
        x_tr: np.ndarray,
        sites_tr: np.ndarray,
        cov_input: pd.DataFrame | np.ndarray | None,
        nuis_input: pd.DataFrame | np.ndarray | None,
        subjs_tr: np.ndarray | None,
        slopes_tr: np.ndarray | None,
        *,
        ref_site_str: str | None,
        parent_levels: Sequence[np.ndarray] | None = None,
        parent_cols: list[str] | None = None,
        leaf_col: str | None = None,
        nuis_groups_tr: np.ndarray | None = None,
    ) -> TohoHarmonizer:
        """Fit the unified single-pass Stage 1–4 pipeline (flat or Hierarchical BW-OT)."""
        self.has_site_ = True
        self.parent_cols_ = list(parent_cols) if parent_cols is not None else []
        self.leaf_site_col_ = leaf_col
        self.joint_batch_mean_model_ = None
        self.joint_batch_mean_cols_ = []
        self.batch_cov_relevances_ = {}
        self.batch_stage_parent_cols_ = []

        uniq_sites, counts_arr = np.unique(sites_tr, return_counts=True)
        self.site_counts_ = {
            str(s): int(c) for s, c in zip(uniq_sites, counts_arr, strict=True)
        }
        min_site_n = int(np.min(counts_arr)) if len(counts_arr) > 0 else 0
        min_q_n = int(self.quantile_auto_min_n)
        eligible_mask = counts_arr >= min_q_n
        n_eligible_sites = int(np.sum(eligible_mask))
        eligible_sample_frac = (
            float(np.sum(counts_arr[eligible_mask])) / float(len(sites_tr))
            if len(sites_tr) > 0
            else 0.0
        )

        # Resolve robust estimation regime (auto-gated on gross training outlier rate/magnitude)
        out_frac, max_rz = compute_robust_outlier_stats(x_tr, sites_tr)
        self.robust_outlier_frac_ = out_frac
        self.robust_max_z_ = max_rz
        if self.robust == "auto":
            use_robust = (out_frac >= 0.002) or (max_rz >= 10.0)
        elif isinstance(self.robust, bool):
            use_robust = self.robust
        else:
            raise ValueError(f"robust must be True, False, or 'auto'; got {self.robust!r}.")
        self.robust_active_ = use_robust

        # Resolve quantile_pre sample-size regime guardrail (skewness check runs after Stage 1/1b/1c)
        check_auto_skew = False
        q_min_site_n = 0
        if self.quantile_pre == "auto":
            if n_eligible_sites >= 2 and eligible_sample_frac >= 0.5:
                use_quantile = True
                check_auto_skew = float(self.quantile_auto_min_skew) > 0.0
                q_min_site_n = min_q_n
            else:
                use_quantile = False
                msg = (
                    f"quantile_pre='auto' disabled marginal quantile pre-alignment because "
                    f"min_site_n={min_site_n} < {min_q_n} (eligible_sites={n_eligible_sites}/"
                    f"{len(uniq_sites)}); using pure double-shrinkage BW-OT for small-N stability."
                )
                self.fit_warnings_.append(msg)
                warnings.warn(msg, TohoRegimeWarning, stacklevel=2)
        elif isinstance(self.quantile_pre, bool):
            use_quantile = self.quantile_pre
            if use_quantile and min_site_n < min_q_n:
                msg = (
                    f"quantile_pre=True requested with min_site_n={min_site_n} < "
                    f"{min_q_n}. Consider quantile_pre='auto' or "
                    f"quantile_shrinkage_n0 >= 25.0 to avoid small-N quantile overfitting."
                )
                self.fit_warnings_.append(msg)
                warnings.warn(msg, TohoRegimeWarning, stacklevel=2)
        else:
            raise ValueError(
                f"quantile_pre must be True, False, or 'auto'; got {self.quantile_pre!r}."
            )
        self.quantile_skew_excess_ = 0.0

        # Stage 1a: Biological covariate encoding (+ optional longitudinal LME random intercepts)
        self.covariate_encoder_ = CovariateDesignEncoder(
            covar_cols=self.covar_cols,
            spline_cols=self.spline_cols,
            n_knots=self.n_knots,
        )
        c_tr = self.covariate_encoder_.fit_transform(cov_input)

        self.use_longitudinal_ = subjs_tr is not None
        self.lme_ = None
        if self.use_longitudinal_:
            assert subjs_tr is not None
            self.long_mu_ = np.mean(x_tr, axis=0)
            sd_g = np.std(x_tr, axis=0)
            self.long_sd_ = np.where(sd_g > _EPS, sd_g, 1.0)
            z0_tr = (x_tr - self.long_mu_) / self.long_sd_

            self.lme_ = LongitudinalLMEEffects(
                n_passes=2,
                ridge_alpha=self.ridge_alpha,
                solver=self.lme_solver,
            ).fit(z0_tr, sites_tr, subjs_tr, c_tr, slope_tr=slopes_tr)
            self.beta_ = (
                self.lme_.beta_
                if (self.lme_.beta_ is not None and self.lme_.beta_.shape[0] > 0)
                else None
            )
            cov_tr_eff = (
                c_tr @ self.beta_
                if (c_tr is not None and self.beta_ is not None)
                else np.zeros_like(z0_tr)
            )
            u_tr_eff = self.lme_.predict_subject_effects(subjs_tr, x_tr.shape[1], slope_vals=slopes_tr)
            resid_tr = z0_tr - cov_tr_eff - u_tr_eff
            site_intercepts = self.lme_.site_effects_
        else:
            self.long_mu_ = None
            self.long_sd_ = None
            resid_tr, self.beta_, site_intercepts = fit_covariate_and_site_effects(
                x_tr,
                sites_tr,
                c_tr,
                ridge_alpha=self.ridge_alpha,
                robust=use_robust,
                huber_k=self.robust_huber_k,
            )

        # Stage 1c (P3.1): Optional continuous nuisance / IQM removal before site-level OT
        self.nuisance_active_ = False
        self.nuisance_model_ = None
        self.nuisance_alphas_ = None
        if nuis_input is not None:
            nuis_mod = ContinuousNuisanceModel(
                nuisance_cols=self.nuisance_cols,
                nuisance_spline_cols=self.nuisance_spline_cols,
                n_knots=self.n_knots,
                ridge_alpha=self.nuisance_ridge_alpha,
                orthogonalize_bio=self.orthogonalize_nuisance,
                clip_quantiles=self.nuisance_clip_quantiles,
            ).fit(
                resid_tr,
                nuis_input,
                c_tr,
                groups=nuis_groups_tr if nuis_groups_tr is not None else sites_tr,
            )
            if nuis_mod.n_nuisance_features_ > 0:
                self.nuisance_model_ = nuis_mod
                self.nuisance_active_ = True
                self.nuisance_alphas_ = nuis_mod.alphas_
                nuis_eff_tr = nuis_mod.predict_effect(nuis_input, c_tr, x_tr.shape[0], x_tr.shape[1])
                resid_tr = resid_tr - nuis_eff_tr
                site_intercepts = {
                    str(s): (
                        _huber_location(resid_tr[sites_tr == s], k=self.robust_huber_k)
                        if use_robust
                        else np.mean(resid_tr[sites_tr == s], axis=0)
                    )
                    for s in uniq_sites
                }

        # Stage 1b: Optional heteroscedastic biological log-scale whitening (BW-OT-LS)
        self.heteroscedastic_active_ = False
        self.scale_beta_ = None
        self.scale_target_intercept_ = None
        self.scale_site_offsets_ = {}
        if self.heteroscedastic and c_tr is not None and c_tr.shape[1] > 0:
            if ref_site_str is not None:
                if ref_site_str not in site_intercepts:
                    raise ValueError(
                        f"reference_site={ref_site_str!r} was not found in training sites "
                        f"{sorted(site_intercepts.keys())}."
                    )
                target_int = site_intercepts[ref_site_str].copy()
            else:
                n_tot_f = float(x_tr.shape[0])
                target_int = np.zeros(x_tr.shape[1], dtype=np.float64)
                for s, g_s in site_intercepts.items():
                    target_int += (float(self.site_counts_[s]) / n_tot_f) * g_s

            site_offsets = {s: g_s - target_int for s, g_s in site_intercepts.items()}
            offset_mat = self._lookup_scale_offsets(sites_tr, site_offsets, x_tr.shape[1])
            e_tr = resid_tr - offset_mat - target_int[None, :]
            scale_beta = fit_log_scale_effects(
                e_tr,
                sites_tr,
                c_tr,
                ridge_alpha=self.scale_ridge_alpha,
                log_clip=self.scale_log_clip,
            )
            if scale_beta is not None:
                self.heteroscedastic_active_ = True
                self.scale_beta_ = scale_beta
                self.scale_target_intercept_ = target_int
                self.scale_site_offsets_ = site_offsets
                sigma_bio_tr = self._predict_bio_scale(c_tr)
                resid_tr = e_tr / sigma_bio_tr

        # Stage 2: Optional 1D Wasserstein / Empirical-Bayes Shrink-Quantile marginal alignment
        if check_auto_skew:
            self.quantile_skew_excess_ = _compute_site_skew_excess(
                resid_tr, sites_tr, min_site_n=q_min_site_n
            )
            use_quantile = self.quantile_skew_excess_ >= float(self.quantile_auto_min_skew)
        self.quantile_active_ = use_quantile

        if self.quantile_active_:
            self.quantile_map_ = QuantileBarycenterMap(
                n_quantiles=self.n_quantiles,
                shrinkage_n0=self.quantile_shrinkage_n0,
                reference_site=ref_site_str,
                min_site_n=q_min_site_n,
            ).fit(resid_tr, sites_tr)
            if self.quantile_map_.skipped_sites_:
                msg_sk = (
                    f"quantile_pre='auto' skipped small sites {self.quantile_map_.skipped_sites_} "
                    f"(n < {q_min_site_n}) in Stage 2; aligned via double-shrinkage BW-OT in Stage 3."
                )
                self.fit_warnings_.append(msg_sk)
            resid_tr = self.quantile_map_.transform(resid_tr, sites_tr)
        else:
            self.quantile_map_ = None

        # Standardize residuals strictly on training set before covariance estimation
        if use_robust:
            self.resid_mean_ = _huber_location(resid_tr, k=self.robust_huber_k)
            r_mad = 1.4826 * np.median(np.abs(resid_tr - self.resid_mean_[None, :]), axis=0)
            r_sd_fb = np.std(resid_tr, axis=0)
            self.resid_scale_ = np.where(r_mad > _EPS, r_mad, np.where(r_sd_fb > _EPS, r_sd_fb, 1.0))
        else:
            self.resid_mean_ = np.mean(resid_tr, axis=0)
            r_sd = np.std(resid_tr, axis=0)
            self.resid_scale_ = np.where(r_sd > _EPS, r_sd, 1.0)
        z_tr = (resid_tr - self.resid_mean_) / self.resid_scale_

        # Stages 3 & 4: Double-shrinkage (or Hierarchical EB) covariances, BW barycenter, Monge-Brenier maps
        self.bw_map_ = BuresWassersteinMap(
            n_iter=self.barycenter_iter,
            cov_shrinkage=self.cov_shrinkage,
            reference_site=ref_site_str,
            robust=use_robust,
        ).fit(z_tr, sites_tr, parent_levels=parent_levels)
        self.parent_cov_weights_ = (
            {
                pcol: float(g)
                for pcol, g in zip(self.parent_cols_, self.bw_map_.parent_gammas_, strict=True)
            }
            if self.parent_cols_
            else {}
        )

        self.is_fitted_ = True
        return self

    def _fit_multibatch(
        self,
        x_tr: np.ndarray,
        batch_dict: dict[str, np.ndarray],
        cov_input: pd.DataFrame | np.ndarray | None,
        nuis_input: pd.DataFrame | np.ndarray | None,
        subjs_tr: np.ndarray | None,
        slopes_tr: np.ndarray | None,
        nuis_groups_tr: np.ndarray | None = None,
    ) -> TohoHarmonizer:
        """Fit topology-aware multi-batch harmonization (`P3.2`: Hierarchical, Crossed Joint-Mean, or Sequential)."""
        if self.batch_order not in ("auto", "given"):
            raise ValueError(f"batch_order must be 'auto' or 'given'; got {self.batch_order!r}.")
        if self.multibatch_strategy not in ("auto", "hierarchical", "sequential"):
            raise ValueError(
                f"multibatch_strategy must be 'auto', 'hierarchical', or 'sequential'; "
                f"got {self.multibatch_strategy!r}."
            )
        if float(self.batch_min_eta2) < 0.0:
            raise ValueError(f"batch_min_eta2 must be >= 0.0; got {self.batch_min_eta2!r}.")
        if not (0.0 <= float(self.batch_min_cov_relevance) <= 1.0):
            raise ValueError(
                f"batch_min_cov_relevance must be in [0.0, 1.0]; got {self.batch_min_cov_relevance!r}."
            )

        batch_cols = list(batch_dict.keys())
        ref_map: dict[str, str | None] = {}
        if self.reference_site is not None:
            if not isinstance(self.reference_site, Mapping):
                raise ValueError(
                    "For multi-batch site_col=[...], reference_site must be None or a mapping "
                    "{batch_col: reference_value}."
                )
            unknown_refs = [k for k in self.reference_site if str(k) not in batch_dict]
            if unknown_refs:
                raise ValueError(
                    f"reference_site keys {unknown_refs} not found in batch columns {batch_cols}."
                )
            ref_map = {str(k): str(v) for k, v in self.reference_site.items()}

        # Encode covariates once for covariate-adjusted eta^2 auditing & joint mean FWL projection
        c_eval_enc = CovariateDesignEncoder(
            covar_cols=self.covar_cols,
            spline_cols=self.spline_cols,
            n_knots=self.n_knots,
        )
        c_eval = c_eval_enc.fit_transform(cov_input)

        def _measure_all_eta2(x_cur: np.ndarray) -> dict[str, float]:
            out: dict[str, float] = {}
            for col in batch_cols:
                b_arr = batch_dict[col]
                if c_eval is not None and c_eval.shape[1] > 0:
                    r_b, _ = fit_covariate_effects(
                        x_cur, b_arr, c_eval, ridge_alpha=self.ridge_alpha
                    )
                    out[col] = _mean_site_eta2(r_b, b_arr)
                else:
                    out[col] = _mean_site_eta2(x_cur, b_arr)
            return out

        is_purely_nested, chains = _analyze_batch_topology(batch_dict)

        if self.multibatch_strategy == "hierarchical" and not is_purely_nested:
            raise ValueError(
                f"multibatch_strategy='hierarchical' requires strictly nested batch columns, "
                f"but detected crossed topology across {batch_cols} (chains={chains}). "
                f"Use multibatch_strategy='auto' or 'sequential' for crossed batches."
            )

        # Resolve effective strategy
        if self.multibatch_strategy == "hierarchical" or (
            self.multibatch_strategy == "auto" and is_purely_nested
        ):
            # --- Case A: Single-pass Hierarchical BW-OT (zero sequential drift + parent covariance ladder) ---
            chain = chains[0]
            leaf_col = chain[-1]
            parent_cols = chain[:-1]
            parent_arrays = [batch_dict[p] for p in parent_cols]
            init_eta2 = _measure_all_eta2(x_tr)

            self.is_multibatch_ = True
            self.multibatch_topology_ = "nested_hierarchical"
            self.batch_cols_ = list(batch_cols)
            self.batch_order_ = [leaf_col]
            self.batch_skipped_ = []
            self.batch_stages_ = []
            self.batch_stage_cols_ = []
            self.batch_variance_history_ = [init_eta2]

            self._fit_single_site_core(
                x_tr,
                batch_dict[leaf_col],
                cov_input,
                nuis_input,
                subjs_tr,
                slopes_tr,
                ref_site_str=ref_map.get(leaf_col),
                parent_levels=parent_arrays if parent_arrays else None,
                parent_cols=parent_cols,
                leaf_col=leaf_col,
                nuis_groups_tr=nuis_groups_tr,
            )
            # Record post-harmonization variance across all hierarchy levels
            x_harm_tr = self._transform_single_site_array(
                x_tr,
                batch_dict[leaf_col],
                cov_input,
                nuis_input,
                subjs_tr,
                slopes_tr,
                parent_levels=parent_arrays if parent_arrays else None,
            )
            self.batch_variance_history_.append(_measure_all_eta2(x_harm_tr))
            return self

        use_crossed_joint = (
            self.multibatch_strategy == "auto"
            and not is_purely_nested
            and self.batch_order == "auto"
            and len(ref_map) == 0
        )

        self.is_multibatch_ = True
        self.has_site_ = True
        self.batch_cols_ = list(batch_cols)
        self.parent_cols_ = []
        self.leaf_site_col_ = None
        self.parent_cov_weights_ = {}
        self.batch_cov_relevances_ = {}
        self.batch_order_ = []
        self.batch_skipped_ = []
        self.batch_stages_ = []
        self.batch_stage_cols_ = []
        self.batch_stage_parent_cols_ = []
        self.joint_batch_mean_model_ = None
        self.joint_batch_mean_cols_ = []
        self.batch_variance_history_ = [_measure_all_eta2(x_tr)]

        x_cur = x_tr.copy()
        nuis_applied = False
        min_eta2 = float(self.batch_min_eta2)

        if use_crossed_joint:
            # --- Case B: Crossed Joint Additive Mean + Covariance-Gated BW-OT ---
            self.multibatch_topology_ = "crossed_joint_mean"
            # Use the finest (leaf) column of every chain in the joint mean solve so design is full-rank
            joint_cols = [ch[-1] for ch in chains]
            batch_df_tr = pd.DataFrame({col: batch_dict[col] for col in joint_cols})
            joint_mean_mod = ContinuousNuisanceModel(
                nuisance_cols=joint_cols,
                ridge_alpha=1e-4,
                orthogonalize_bio=False,
            ).fit(x_cur, batch_df_tr, c_eval)
            mean_eff_tr = joint_mean_mod.predict_effect(
                batch_df_tr, c_eval, x_tr.shape[0], x_tr.shape[1]
            )
            x_cur = x_cur - mean_eff_tr
            self.joint_batch_mean_model_ = joint_mean_mod
            self.joint_batch_mean_cols_ = list(joint_cols)
            self.batch_variance_history_.append(_measure_all_eta2(x_cur))

            # Dynamically evaluate Empirical-Bayes Wishart covariance relevance gamma on current
            # residuals so removing strong crossed covariance factors (e.g., vendor/coil) eliminates
            # mixture kurtosis before gating remaining factors (e.g., mean-only site_id).
            def _standardized_bio_resid(x_mat: np.ndarray) -> np.ndarray:
                if c_eval is not None and c_eval.shape[1] > 0:
                    dummy_s = np.full(x_mat.shape[0], "__g__", dtype=object).astype(str)
                    r_mat, _ = fit_covariate_effects(
                        x_mat, dummy_s, c_eval, ridge_alpha=self.ridge_alpha
                    )
                else:
                    r_mat = x_mat
                r_sd = np.std(r_mat, axis=0)
                r_sd = np.where(r_sd > _EPS, r_sd, 1.0)
                return np.asarray((r_mat - np.mean(r_mat, axis=0, keepdims=True)) / r_sd, dtype=np.float64)

            min_gamma = float(self.batch_min_cov_relevance)
            remaining_chains = list(chains)

            while remaining_chains:
                z_cov_eval = _standardized_bio_resid(x_cur)
                cur_eta2_step = self.batch_variance_history_[-1]
                scored = [
                    (ch, compute_batch_cov_relevance(z_cov_eval, batch_dict[ch[-1]]), cur_eta2_step[ch[-1]])
                    for ch in remaining_chains
                ]
                scored.sort(key=lambda item: (item[1], item[2]), reverse=True)
                ch, gamma_c, rem_eta2 = scored[0]
                remaining_chains.remove(ch)

                leaf = ch[-1]
                p_cols = ch[:-1]
                self.batch_cov_relevances_[leaf] = gamma_c
                if gamma_c < min_gamma and rem_eta2 < min_eta2:
                    self.batch_skipped_.append(leaf)
                    self.fit_warnings_.append(
                        f"Crossed covariance pass for {leaf!r} skipped after joint mean removal "
                        f"(cov_relevance={gamma_c:.4f} < {min_gamma:.4f}, residual eta^2={rem_eta2:.5f})."
                    )
                    continue

                apply_nuis_here = (not nuis_applied) and (nuis_input is not None)
                stage_site_col: str | list[str] = ch if len(ch) > 1 else leaf
                stage = TohoHarmonizer(
                    feature_cols=self.feature_cols_,
                    site_col=stage_site_col,
                    covar_cols=self.covar_cols,
                    spline_cols=self.spline_cols,
                    nuisance_cols=self.nuisance_cols if apply_nuis_here else None,
                    nuisance_spline_cols=self.nuisance_spline_cols if apply_nuis_here else None,
                    nuisance_ridge_alpha=self.nuisance_ridge_alpha,
                    orthogonalize_nuisance=self.orthogonalize_nuisance,
                    nuisance_clip_quantiles=self.nuisance_clip_quantiles,
                    multibatch_strategy="hierarchical" if len(ch) > 1 else "auto",
                    subject_col=self.subject_col,
                    random_slope_col=self.random_slope_col,
                    lme_solver=self.lme_solver,
                    quantile_pre=self.quantile_pre,
                    quantile_auto_min_n=self.quantile_auto_min_n,
                    quantile_auto_min_skew=self.quantile_auto_min_skew,
                    n_quantiles=self.n_quantiles,
                    quantile_shrinkage_n0=self.quantile_shrinkage_n0,
                    cov_shrinkage=self.cov_shrinkage,
                    n_knots=self.n_knots,
                    ridge_alpha=self.ridge_alpha,
                    barycenter_iter=self.barycenter_iter,
                    heteroscedastic=self.heteroscedastic,
                    scale_ridge_alpha=self.scale_ridge_alpha,
                    scale_log_clip=self.scale_log_clip,
                    robust=self.robust,
                    robust_huber_k=self.robust_huber_k,
                    domain_mode="none",
                    return_features_only=True,
                )
                stage_sites_in: np.ndarray | dict[str, np.ndarray] = (
                    {c: batch_dict[c] for c in ch} if len(ch) > 1 else batch_dict[leaf]
                )
                stage._is_stage = True
                stage.fit(
                    x_cur,
                    sites=stage_sites_in,
                    covars=cov_input,
                    nuisance=nuis_input if apply_nuis_here else None,
                    nuisance_cv_groups=nuis_groups_tr if apply_nuis_here else None,
                    subjects=subjs_tr,
                    random_slopes=slopes_tr,
                )
                stage.feature_cols_ = list(self.feature_cols_)
                x_cur_out = stage.transform(
                    x_cur,
                    sites=stage_sites_in,
                    covars=cov_input,
                    nuisance=nuis_input if apply_nuis_here else None,
                    subjects=subjs_tr,
                    random_slopes=slopes_tr,
                )
                assert isinstance(x_cur_out, np.ndarray)
                x_cur = x_cur_out
                if apply_nuis_here:
                    nuis_applied = True

                self.batch_stages_.append(stage)
                self.batch_stage_cols_.append(leaf)
                self.batch_stage_parent_cols_.append(p_cols)
                self.batch_order_.append(leaf)
                self.fit_warnings_.extend([f"[{leaf}] {w}" for w in stage.fit_warnings_])
                self.batch_variance_history_.append(_measure_all_eta2(x_cur))
        else:
            # --- Case C: Explicit Sequential Multi-Batch (OPNested-style) ---
            self.multibatch_topology_ = "sequential"
            remaining = list(batch_cols)
            while remaining:
                cur_eta2 = self.batch_variance_history_[-1]
                chosen = (
                    max(remaining, key=lambda c: cur_eta2[c])
                    if self.batch_order == "auto"
                    else remaining[0]
                )
                remaining.remove(chosen)

                eta2_val = cur_eta2[chosen]
                if eta2_val < min_eta2:
                    self.batch_skipped_.append(chosen)
                    self.batch_skipped_levels_[chosen] = np.unique(batch_dict[chosen]).tolist()
                    self.fit_warnings_.append(
                        f"Multi-batch pass for {chosen!r} skipped because residual covariate-adjusted "
                        f"eta^2={eta2_val:.5f} < batch_min_eta2={min_eta2:.5f}."
                    )
                    continue

                apply_nuis_here = (not nuis_applied) and (nuis_input is not None)
                stage = TohoHarmonizer(
                    feature_cols=self.feature_cols_,
                    site_col=chosen,
                    covar_cols=self.covar_cols,
                    spline_cols=self.spline_cols,
                    nuisance_cols=self.nuisance_cols if apply_nuis_here else None,
                    nuisance_spline_cols=self.nuisance_spline_cols if apply_nuis_here else None,
                    nuisance_ridge_alpha=self.nuisance_ridge_alpha,
                    orthogonalize_nuisance=self.orthogonalize_nuisance,
                    nuisance_clip_quantiles=self.nuisance_clip_quantiles,
                    subject_col=self.subject_col,
                    random_slope_col=self.random_slope_col,
                    lme_solver=self.lme_solver,
                    quantile_pre=self.quantile_pre,
                    quantile_auto_min_n=self.quantile_auto_min_n,
                    quantile_auto_min_skew=self.quantile_auto_min_skew,
                    n_quantiles=self.n_quantiles,
                    quantile_shrinkage_n0=self.quantile_shrinkage_n0,
                    cov_shrinkage=self.cov_shrinkage,
                    reference_site=ref_map.get(chosen),
                    n_knots=self.n_knots,
                    ridge_alpha=self.ridge_alpha,
                    barycenter_iter=self.barycenter_iter,
                    heteroscedastic=self.heteroscedastic,
                    scale_ridge_alpha=self.scale_ridge_alpha,
                    scale_log_clip=self.scale_log_clip,
                    robust=self.robust,
                    robust_huber_k=self.robust_huber_k,
                    domain_mode="none",
                    return_features_only=True,
                )
                stage._is_stage = True
                stage.fit(
                    x_cur,
                    sites=batch_dict[chosen],
                    covars=cov_input,
                    nuisance=nuis_input if apply_nuis_here else None,
                    nuisance_cv_groups=nuis_groups_tr if apply_nuis_here else None,
                    subjects=subjs_tr,
                    random_slopes=slopes_tr,
                )
                stage.feature_cols_ = list(self.feature_cols_)
                x_cur_out = stage.transform(
                    x_cur,
                    sites=batch_dict[chosen],
                    covars=cov_input,
                    nuisance=nuis_input if apply_nuis_here else None,
                    subjects=subjs_tr,
                    random_slopes=slopes_tr,
                )
                assert isinstance(x_cur_out, np.ndarray)
                x_cur = x_cur_out
                if apply_nuis_here:
                    nuis_applied = True

                self.batch_stages_.append(stage)
                self.batch_stage_cols_.append(chosen)
                self.batch_stage_parent_cols_.append([])
                self.batch_order_.append(chosen)
                self.fit_warnings_.extend([f"[{chosen}] {w}" for w in stage.fit_warnings_])
                self.batch_variance_history_.append(_measure_all_eta2(x_cur))

        # If every batch covariance stage was skipped but continuous nuisance was requested, run site-ID-free nuisance
        if (not nuis_applied) and (nuis_input is not None):
            stage = TohoHarmonizer(
                feature_cols=self.feature_cols_,
                site_col=None,
                covar_cols=self.covar_cols,
                spline_cols=self.spline_cols,
                nuisance_cols=self.nuisance_cols,
                nuisance_spline_cols=self.nuisance_spline_cols,
                nuisance_ridge_alpha=self.nuisance_ridge_alpha,
                orthogonalize_nuisance=self.orthogonalize_nuisance,
                nuisance_clip_quantiles=self.nuisance_clip_quantiles,
                subject_col=self.subject_col,
                random_slope_col=self.random_slope_col,
                lme_solver=self.lme_solver,
                n_knots=self.n_knots,
                ridge_alpha=self.ridge_alpha,
                robust=self.robust,
                robust_huber_k=self.robust_huber_k,
                domain_mode="none",
                return_features_only=True,
            )
            stage._is_stage = True
            stage.fit(
                x_cur,
                covars=cov_input,
                nuisance=nuis_input,
                nuisance_cv_groups=nuis_groups_tr,
                subjects=subjs_tr,
                random_slopes=slopes_tr,
            )
            stage.feature_cols_ = list(self.feature_cols_)
            self.batch_stages_.append(stage)
            self.batch_stage_cols_.append(None)
            self.batch_stage_parent_cols_.append([])
            nuis_applied = True

        # Summary fitted attributes for API uniformity
        self.site_counts_ = (
            dict(self.batch_stages_[0].site_counts_) if self.batch_stages_ else {}
        )
        self.quantile_active_ = any(st.quantile_active_ for st in self.batch_stages_)
        self.quantile_skew_excess_ = (
            max(st.quantile_skew_excess_ for st in self.batch_stages_)
            if self.batch_stages_
            else 0.0
        )
        self.use_longitudinal_ = subjs_tr is not None
        self.heteroscedastic_active_ = any(st.heteroscedastic_active_ for st in self.batch_stages_)
        self.nuisance_active_ = any(st.nuisance_active_ for st in self.batch_stages_)
        self.robust_active_ = any(st.robust_active_ for st in self.batch_stages_)
        self.robust_outlier_frac_ = (
            max(st.robust_outlier_frac_ for st in self.batch_stages_)
            if self.batch_stages_
            else 0.0
        )
        self.robust_max_z_ = (
            max(st.robust_max_z_ for st in self.batch_stages_) if self.batch_stages_ else 0.0
        )
        nuis_stages = [st for st in self.batch_stages_ if st.nuisance_active_]
        self.nuisance_alphas_ = nuis_stages[0].nuisance_alphas_ if nuis_stages else None

        # Retain covariate encoder for joint_batch_mean_model_ transform/inverse_transform
        self.covariate_encoder_ = c_eval_enc
        self.nuisance_model_ = None
        self.lme_ = None
        self.long_mu_ = None
        self.long_sd_ = None
        self.beta_ = None
        self.scale_beta_ = None
        self.scale_target_intercept_ = None
        self.scale_site_offsets_ = {}
        self.quantile_map_ = None
        self.resid_mean_ = np.zeros(self.n_features_in_, dtype=np.float64)
        self.resid_scale_ = np.ones(self.n_features_in_, dtype=np.float64)
        self.bw_map_ = None
        self.is_fitted_ = True
        return self

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        *,
        sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        nuisance: pd.DataFrame | np.ndarray | None = None,
        nuisance_cv_groups: Sequence[Any] | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> TohoHarmonizer:
        """Fit biological, nuisance, longitudinal, quantile, and BW-OT parameters strictly on training data.

        Parameters
        ----------
        X : DataFrame or ndarray of shape (n_samples, n_features)
            Training table or 2D feature array. Must contain finite values and at least one row.
        y : Any, optional
            Ignored; accepted for `scikit-learn` pipeline compatibility.
        sites : Sequence, ndarray, or Mapping, optional
            Site labels when passing a NumPy array (or overriding `site_col` on a DataFrame).
            For multi-batch NumPy inputs, may be a mapping `{batch_name: array}` or 2D array.
        covars : DataFrame or ndarray, optional
            Biological covariates when passing a NumPy array (or overriding DataFrame columns).
        nuisance : DataFrame or ndarray, optional
            Continuous/categorical nuisance covariates when passing a NumPy array (or overriding
            `nuisance_cols` / `nuisance_spline_cols` on a DataFrame).
        subjects : Sequence or ndarray, optional
            Subject IDs enabling longitudinal mode on NumPy inputs (or overriding `subject_col`).
        random_slopes : Sequence or ndarray, optional
            Numeric time/visit vector enabling random slopes on NumPy inputs.

        Returns
        -------
        TohoHarmonizer
            Fitted harmonizer (`self`).

        Raises
        ------
        ValueError
            If `X`, covariates, nuisance, `sites`, `subjects`, or `random_slopes` contain
            missing/non-finite values, missing column names, empty rows, or invalid parameter
            combinations.
        """
        del y
        x_tr, sites_tr, batch_dict, cov_input, nuis_input, subjs_tr, slopes_tr, fcols = (
            self._resolve_inputs(
                X,
                sites=sites,
                covars=covars,
                nuisance=nuisance,
                subjects=subjects,
                random_slopes=random_slopes,
                is_fit=True,
            )
        )
        if x_tr.shape[0] == 0:
            raise ValueError("Input feature matrix X must contain at least one sample.")
        if not np.all(np.isfinite(x_tr)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")
        if slopes_tr is not None and subjs_tr is None:
            raise ValueError(
                "random_slope_col / random_slopes requires subject_col (or subjects=...) for longitudinal mode."
            )

        nuis_groups_tr: np.ndarray | None = None
        if nuisance_cv_groups is not None:
            nuis_groups_tr = _coerce_id_array(nuisance_cv_groups, "nuisance_cv_groups")
            if len(nuis_groups_tr) != x_tr.shape[0]:
                raise ValueError(
                    f"Length of nuisance_cv_groups ({len(nuis_groups_tr)}) does not match X rows ({x_tr.shape[0]})."
                )
        elif self.nuisance_cv_groups is not None and isinstance(X, pd.DataFrame):
            if self.nuisance_cv_groups not in X.columns:
                raise ValueError(
                    f"nuisance_cv_groups={self.nuisance_cv_groups!r} not found in DataFrame."
                )
            nuis_groups_tr = _coerce_id_array(
                X[self.nuisance_cv_groups], f"nuisance_cv_groups={self.nuisance_cv_groups!r}"
            )

        if self.on_confounded not in ("error", "warn"):
            raise ValueError(f"on_confounded must be 'error' or 'warn'; got {self.on_confounded!r}.")

        # A refit that fails from here on would leave a mix of old and new fitted state
        self.is_fitted_ = False
        self.feature_cols_: list[str] = (
            fcols if fcols is not None else [f"x{j}" for j in range(x_tr.shape[1])]
        )
        self.n_features_in_: int = int(x_tr.shape[1])
        self.fit_warnings_: list[str] = []

        # Outer domain-preserving link warp (maps constrained domains into unconstrained space once)
        self.domain_link_ = DomainLinkTransform(domain_mode=self.domain_mode).fit(
            x_tr, feature_names=self.feature_cols_
        )
        self.domain_active_ = self.domain_link_.active_
        self.feature_domains_ = list(self.domain_link_.feature_domains_)
        x_work = self.domain_link_.forward(x_tr)
        self.batch_skipped_levels_ = {}

        if not self._is_stage:
            if batch_dict is not None:
                self._check_confounding(cov_input, batch_dict)
            elif sites_tr is not None:
                self._check_confounding(cov_input, {"site": sites_tr})

        # P3.2 Multi-batch mode
        if batch_dict is not None:
            return self._fit_multibatch(
                x_work,
                batch_dict,
                cov_input,
                nuis_input,
                subjs_tr,
                slopes_tr,
                nuis_groups_tr=nuis_groups_tr,
            )

        # Single-site or site-ID-free mode
        single_site_col, _ = _normalize_site_col(self.site_col)
        self.is_multibatch_ = False
        self.batch_cols_ = [single_site_col] if single_site_col is not None else []
        self.batch_stages_ = []
        self.batch_stage_cols_ = []
        self.batch_stage_parent_cols_ = []
        self.batch_skipped_ = []
        self.batch_variance_history_ = []
        self.parent_cols_ = []
        self.leaf_site_col_ = single_site_col
        self.parent_cov_weights_ = {}
        self.batch_cov_relevances_ = {}
        self.joint_batch_mean_model_ = None
        self.joint_batch_mean_cols_ = []

        if sites_tr is None:
            if nuis_input is None:
                raise ValueError(
                    "Site-ID-free mode (site_col=None) requires nuisance_cols, nuisance_spline_cols, "
                    "or explicit nuisance=... array."
                )
            self.multibatch_topology_ = "site_free"
            self.has_site_ = False
            self.batch_order_ = []
            self.site_counts_ = {}
            self.quantile_skew_excess_ = 0.0
            self.quantile_active_ = False
            self.quantile_map_ = None
            self.heteroscedastic_active_ = False
            self.scale_beta_ = None
            self.scale_target_intercept_ = None
            self.scale_site_offsets_ = {}
            self.bw_map_ = None
            self.resid_mean_ = np.zeros(self.n_features_in_, dtype=np.float64)
            self.resid_scale_ = np.ones(self.n_features_in_, dtype=np.float64)

            self.covariate_encoder_ = CovariateDesignEncoder(
                covar_cols=self.covar_cols,
                spline_cols=self.spline_cols,
                n_knots=self.n_knots,
            )
            c_tr = self.covariate_encoder_.fit_transform(cov_input)

            dummy_sites = np.full(x_work.shape[0], "__global__", dtype=object).astype(str)
            out_frac_sf, max_rz_sf = compute_robust_outlier_stats(x_work, None)
            self.robust_outlier_frac_ = out_frac_sf
            self.robust_max_z_ = max_rz_sf
            if self.robust == "auto":
                use_robust_sf = (out_frac_sf >= 0.002) or (max_rz_sf >= 10.0)
            elif isinstance(self.robust, bool):
                use_robust_sf = self.robust
            else:
                raise ValueError(f"robust must be True, False, or 'auto'; got {self.robust!r}.")
            self.robust_active_ = use_robust_sf

            self.use_longitudinal_ = subjs_tr is not None
            self.lme_ = None
            if self.use_longitudinal_:
                assert subjs_tr is not None
                self.long_mu_ = np.mean(x_work, axis=0)
                sd_g = np.std(x_work, axis=0)
                self.long_sd_ = np.where(sd_g > _EPS, sd_g, 1.0)
                z0_tr = (x_work - self.long_mu_) / self.long_sd_
                self.lme_ = LongitudinalLMEEffects(
                    n_passes=2,
                    ridge_alpha=self.ridge_alpha,
                    solver=self.lme_solver,
                ).fit(z0_tr, dummy_sites, subjs_tr, c_tr, slope_tr=slopes_tr)
                self.beta_ = (
                    self.lme_.beta_
                    if (self.lme_.beta_ is not None and self.lme_.beta_.shape[0] > 0)
                    else None
                )
                cov_tr_eff = (
                    c_tr @ self.beta_
                    if (c_tr is not None and self.beta_ is not None)
                    else np.zeros_like(z0_tr)
                )
                u_tr_eff = self.lme_.predict_subject_effects(
                    subjs_tr, x_work.shape[1], slope_vals=slopes_tr
                )
                resid_tr = z0_tr - cov_tr_eff - u_tr_eff
            else:
                self.long_mu_ = None
                self.long_sd_ = None
                resid_tr, self.beta_, _ = fit_covariate_and_site_effects(
                    x_work,
                    dummy_sites,
                    c_tr,
                    ridge_alpha=self.ridge_alpha,
                    robust=use_robust_sf,
                    huber_k=self.robust_huber_k,
                )

            nuis_only = ContinuousNuisanceModel(
                nuisance_cols=self.nuisance_cols,
                nuisance_spline_cols=self.nuisance_spline_cols,
                n_knots=self.n_knots,
                ridge_alpha=self.nuisance_ridge_alpha,
                orthogonalize_bio=self.orthogonalize_nuisance,
                clip_quantiles=self.nuisance_clip_quantiles,
            ).fit(resid_tr, nuis_input, c_tr, groups=nuis_groups_tr)
            if nuis_only.n_nuisance_features_ == 0:
                raise ValueError(
                    "Site-ID-free mode (site_col=None) encoded 0 nuisance features; check nuisance_cols / nuisance."
                )
            self.nuisance_model_ = nuis_only
            self.nuisance_active_ = True
            self.nuisance_alphas_ = nuis_only.alphas_
            self.is_fitted_ = True
            return self

        if self.reference_site is not None and not isinstance(self.reference_site, str):
            raise ValueError(
                f"For single-site harmonization, reference_site must be a str or None; got {type(self.reference_site)!r}."
            )
        self.multibatch_topology_ = "single"
        self.batch_order_ = [single_site_col if single_site_col is not None else "site_id"]
        return self._fit_single_site_core(
            x_work,
            sites_tr,
            cov_input,
            nuis_input,
            subjs_tr,
            slopes_tr,
            ref_site_str=self.reference_site,
            parent_levels=None,
            parent_cols=None,
            leaf_col=single_site_col,
            nuis_groups_tr=nuis_groups_tr,
        )

    def __sklearn_is_fitted__(self) -> bool:
        return bool(getattr(self, "is_fitted_", False))

    def _check_is_fitted(self) -> None:
        check_is_fitted(self)

    @staticmethod
    def _lookup_scale_offsets(
        sites: np.ndarray,
        site_offsets: dict[str, np.ndarray],
        n_features: int,
    ) -> np.ndarray:
        out = np.zeros((len(sites), n_features), dtype=np.float64)
        for s, off in site_offsets.items():
            mask = sites == s
            if np.any(mask):
                out[mask] = off
        return out

    def _predict_bio_scale(self, c_arr: np.ndarray | None) -> np.ndarray:
        assert self.scale_beta_ is not None and c_arr is not None
        log_var = np.clip(c_arr @ self.scale_beta_, -2.0 * self.scale_log_clip, 2.0 * self.scale_log_clip)
        return np.asarray(np.exp(0.5 * log_var), dtype=np.float64)

    def _format_output(
        self,
        X: pd.DataFrame | np.ndarray,
        arr: np.ndarray,
    ) -> pd.DataFrame | np.ndarray:
        if isinstance(X, pd.DataFrame) and not self.return_features_only:
            out_df: pd.DataFrame = X.copy()
            out_df[self.feature_cols_] = arr
            return out_df
        return np.asarray(arr, dtype=np.float64)

    def _transform_single_site_array(
        self,
        x_arr: np.ndarray,
        sites_arr: np.ndarray | None,
        cov_input: pd.DataFrame | np.ndarray | None,
        nuis_input: pd.DataFrame | np.ndarray | None,
        subjs_arr: np.ndarray | None,
        slopes_arr: np.ndarray | None,
        *,
        parent_levels: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Apply single-pass Stage 1–4 transform (flat, site-free, or Hierarchical BW-OT) returning ndarray."""
        c_arr = self.covariate_encoder_.transform(cov_input)
        cov_eff = (
            c_arr @ self.beta_
            if (c_arr is not None and self.beta_ is not None)
            else np.zeros_like(x_arr)
        )

        if self.use_longitudinal_:
            assert self.long_mu_ is not None and self.long_sd_ is not None and self.lme_ is not None
            z0 = (x_arr - self.long_mu_) / self.long_sd_
            u_eff = (
                self.lme_.predict_subject_effects(subjs_arr, x_arr.shape[1], slope_vals=slopes_arr)
                if subjs_arr is not None
                else np.zeros_like(z0)
            )
            resid = z0 - cov_eff - u_eff
        else:
            u_eff = None
            resid = x_arr - cov_eff

        if self.nuisance_active_ and self.nuisance_model_ is not None:
            nuis_eff = self.nuisance_model_.predict_effect(
                nuis_input, c_arr, x_arr.shape[0], x_arr.shape[1]
            )
            resid = resid - nuis_eff

        if not self.has_site_ or self.bw_map_ is None:
            resid_harm = resid
        else:
            if sites_arr is None:
                raise ValueError("`sites` must be provided for site-conditioned TohoHarmonizer.")
            sigma_bio: np.ndarray | None = None
            if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
                sigma_bio = self._predict_bio_scale(c_arr)
                offset_mat = self._lookup_scale_offsets(
                    sites_arr, self.scale_site_offsets_, x_arr.shape[1]
                )
                resid = (resid - offset_mat - self.scale_target_intercept_[None, :]) / sigma_bio

            if self.quantile_active_ and self.quantile_map_ is not None:
                resid = self.quantile_map_.transform(resid, sites_arr)

            z = (resid - self.resid_mean_) / self.resid_scale_
            z_harm = self.bw_map_.transform(z, sites_arr, parent_levels=parent_levels)
            resid_harm = z_harm * self.resid_scale_ + self.resid_mean_

            if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
                assert sigma_bio is not None
                resid_harm = resid_harm * sigma_bio + self.scale_target_intercept_[None, :]

        if self.use_longitudinal_:
            assert self.long_mu_ is not None and self.long_sd_ is not None and u_eff is not None
            return np.asarray((resid_harm + cov_eff + u_eff) * self.long_sd_ + self.long_mu_, dtype=np.float64)
        return np.asarray(resid_harm + cov_eff, dtype=np.float64)

    def _inverse_transform_single_site_array(
        self,
        x_harm: np.ndarray,
        sites_arr: np.ndarray | None,
        cov_input: pd.DataFrame | np.ndarray | None,
        nuis_input: pd.DataFrame | np.ndarray | None,
        subjs_arr: np.ndarray | None,
        slopes_arr: np.ndarray | None,
        *,
        parent_levels: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Exact analytical inverse of `_transform_single_site_array`."""
        c_arr = self.covariate_encoder_.transform(cov_input)
        cov_eff = (
            c_arr @ self.beta_
            if (c_arr is not None and self.beta_ is not None)
            else np.zeros_like(x_harm)
        )

        if self.use_longitudinal_:
            assert self.long_mu_ is not None and self.long_sd_ is not None and self.lme_ is not None
            z0_harm = (x_harm - self.long_mu_) / self.long_sd_
            u_eff = (
                self.lme_.predict_subject_effects(subjs_arr, x_harm.shape[1], slope_vals=slopes_arr)
                if subjs_arr is not None
                else np.zeros_like(z0_harm)
            )
            resid_harm = z0_harm - cov_eff - u_eff
        else:
            u_eff = None
            resid_harm = x_harm - cov_eff

        if not self.has_site_ or self.bw_map_ is None:
            resid_rec = resid_harm
        else:
            if sites_arr is None:
                raise ValueError("`sites` must be provided for site-conditioned TohoHarmonizer.")
            sigma_bio: np.ndarray | None = None
            if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
                sigma_bio = self._predict_bio_scale(c_arr)
                resid_harm = (resid_harm - self.scale_target_intercept_[None, :]) / sigma_bio

            z_harm = (resid_harm - self.resid_mean_) / self.resid_scale_
            z_rec = self.bw_map_.inverse_transform(z_harm, sites_arr, parent_levels=parent_levels)
            resid_rec = z_rec * self.resid_scale_ + self.resid_mean_

            if self.quantile_active_ and self.quantile_map_ is not None:
                resid_rec = self.quantile_map_.inverse_transform(resid_rec, sites_arr)

            if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
                assert sigma_bio is not None
                offset_mat = self._lookup_scale_offsets(
                    sites_arr, self.scale_site_offsets_, x_harm.shape[1]
                )
                resid_rec = resid_rec * sigma_bio + offset_mat + self.scale_target_intercept_[None, :]

        if self.nuisance_active_ and self.nuisance_model_ is not None:
            nuis_eff = self.nuisance_model_.predict_effect(
                nuis_input, c_arr, x_harm.shape[0], x_harm.shape[1]
            )
            resid_rec = resid_rec + nuis_eff

        if self.use_longitudinal_:
            assert self.long_mu_ is not None and self.long_sd_ is not None and u_eff is not None
            return np.asarray((resid_rec + cov_eff + u_eff) * self.long_sd_ + self.long_mu_, dtype=np.float64)
        return np.asarray(resid_rec + cov_eff, dtype=np.float64)

    def transform(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        nuisance: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Apply frozen training harmonization maps to `X` with zero test leakage.

        Unseen sites pass through flat categorical BW-OT unchanged (until registered via
        `adapt_unseen_site()`) and raise a `TohoRegimeWarning`, receive automatic zero-shot parent-level transport in Hierarchical
        `BW-OT` when their parent (e.g., vendor) is known, and still receive zero-shot physics
        alignment when continuous `nuisance_cols` are active. In longitudinal mode, unseen test
        subjects receive strict zero random effects (`u = 0`).
        """
        self._check_is_fitted()
        x_arr, sites_arr, batch_dict, cov_input, nuis_input, subjs_arr, slopes_arr, _ = (
            self._resolve_inputs(
                X,
                sites=sites,
                covars=covars,
                nuisance=nuisance,
                subjects=subjects,
                random_slopes=random_slopes,
                is_fit=False,
            )
        )
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {x_arr.shape[1]}."
            )
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")
        if x_arr.shape[0] == 0:
            return self._format_output(X, np.empty((0, self.n_features_in_), dtype=np.float64))

        x_work = self.domain_link_.forward(x_arr)
        if not self._is_stage:
            self._warn_unseen_levels(sites_arr, batch_dict, cov_input, nuis_input)

        if self.is_multibatch_:
            if batch_dict is None:
                raise ValueError(
                    f"Multi-batch model requires batch columns {self.batch_cols_} at transform()."
                )
            if self.multibatch_topology_ == "nested_hierarchical":
                assert self.leaf_site_col_ is not None
                parent_arrays = [batch_dict[p] for p in self.parent_cols_]
                out_work = self._transform_single_site_array(
                    x_work,
                    batch_dict[self.leaf_site_col_],
                    cov_input,
                    nuis_input,
                    subjs_arr,
                    slopes_arr,
                    parent_levels=parent_arrays if parent_arrays else None,
                )
                return self._format_output(X, self.domain_link_.inverse(out_work))

            x_cur = x_work.copy()
            if self.joint_batch_mean_model_ is not None and self.joint_batch_mean_cols_:
                c_eval = self.covariate_encoder_.transform(cov_input)
                batch_df = pd.DataFrame({col: batch_dict[col] for col in self.joint_batch_mean_cols_})
                mean_eff = self.joint_batch_mean_model_.predict_effect(
                    batch_df, c_eval, x_cur.shape[0], x_cur.shape[1]
                )
                x_cur = x_cur - mean_eff

            for stage, col, p_cols in zip(
                self.batch_stages_, self.batch_stage_cols_, self.batch_stage_parent_cols_, strict=True
            ):
                if col is None:
                    stage_sites: np.ndarray | dict[str, np.ndarray] | None = None
                elif p_cols:
                    stage_sites = {c: batch_dict[c] for c in [*p_cols, col]}
                else:
                    stage_sites = batch_dict[col]
                stage_out = stage.transform(
                    x_cur,
                    sites=stage_sites,
                    covars=cov_input,
                    nuisance=nuis_input if stage.nuisance_active_ else None,
                    subjects=subjs_arr,
                    random_slopes=slopes_arr,
                )
                assert isinstance(stage_out, np.ndarray)
                x_cur = stage_out
            return self._format_output(X, self.domain_link_.inverse(x_cur))

        out_work = self._transform_single_site_array(
            x_work,
            sites_arr,
            cov_input,
            nuis_input,
            subjs_arr,
            slopes_arr,
            parent_levels=None,
        )
        return self._format_output(X, self.domain_link_.inverse(out_work))

    def fit_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        *,
        sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        nuisance: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Fit on `X` and return the harmonized representation."""
        return self.fit(
            X,
            y=y,
            sites=sites,
            covars=covars,
            nuisance=nuisance,
            subjects=subjects,
            random_slopes=random_slopes,
        ).transform(
            X,
            sites=sites,
            covars=covars,
            nuisance=nuisance,
            subjects=subjects,
            random_slopes=random_slopes,
        )

    def inverse_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        nuisance: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Exact analytical inverse of `transform()` for all registered sites, parent-fallback rows, and multi-batch stages."""
        self._check_is_fitted()
        x_harm, sites_arr, batch_dict, cov_input, nuis_input, subjs_arr, slopes_arr, _ = (
            self._resolve_inputs(
                X,
                sites=sites,
                covars=covars,
                nuisance=nuisance,
                subjects=subjects,
                random_slopes=random_slopes,
                is_fit=False,
            )
        )
        if x_harm.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {x_harm.shape[1]}."
            )
        if not np.all(np.isfinite(x_harm)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")
        if x_harm.shape[0] == 0:
            return self._format_output(X, np.empty((0, self.n_features_in_), dtype=np.float64))

        y_harm = self.domain_link_.forward(x_harm)

        if self.is_multibatch_:
            if batch_dict is None:
                raise ValueError(
                    f"Multi-batch model requires batch columns {self.batch_cols_} at inverse_transform()."
                )
            if self.multibatch_topology_ == "nested_hierarchical":
                assert self.leaf_site_col_ is not None
                parent_arrays = [batch_dict[p] for p in self.parent_cols_]
                out_work = self._inverse_transform_single_site_array(
                    y_harm,
                    batch_dict[self.leaf_site_col_],
                    cov_input,
                    nuis_input,
                    subjs_arr,
                    slopes_arr,
                    parent_levels=parent_arrays if parent_arrays else None,
                )
                return self._format_output(X, self.domain_link_.inverse(out_work))

            x_cur = y_harm.copy()
            for stage, col, p_cols in reversed(
                list(
                    zip(
                        self.batch_stages_,
                        self.batch_stage_cols_,
                        self.batch_stage_parent_cols_,
                        strict=True,
                    )
                )
            ):
                if col is None:
                    stage_sites: np.ndarray | dict[str, np.ndarray] | None = None
                elif p_cols:
                    stage_sites = {c: batch_dict[c] for c in [*p_cols, col]}
                else:
                    stage_sites = batch_dict[col]
                stage_out = stage.inverse_transform(
                    x_cur,
                    sites=stage_sites,
                    covars=cov_input,
                    nuisance=nuis_input if stage.nuisance_active_ else None,
                    subjects=subjs_arr,
                    random_slopes=slopes_arr,
                )
                assert isinstance(stage_out, np.ndarray)
                x_cur = stage_out

            if self.joint_batch_mean_model_ is not None and self.joint_batch_mean_cols_:
                c_eval = self.covariate_encoder_.transform(cov_input)
                batch_df = pd.DataFrame({col: batch_dict[col] for col in self.joint_batch_mean_cols_})
                mean_eff = self.joint_batch_mean_model_.predict_effect(
                    batch_df, c_eval, x_cur.shape[0], x_cur.shape[1]
                )
                x_cur = x_cur + mean_eff
            return self._format_output(X, self.domain_link_.inverse(x_cur))

        out_work = self._inverse_transform_single_site_array(
            y_harm,
            sites_arr,
            cov_input,
            nuis_input,
            subjs_arr,
            slopes_arr,
            parent_levels=None,
        )
        return self._format_output(X, self.domain_link_.inverse(out_work))

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return output feature names following the scikit-learn convention."""
        del input_features
        self._check_is_fitted()
        return np.asarray(self.feature_cols_, dtype=object)

    def adapt_unseen_site(
        self,
        X_cal: pd.DataFrame | np.ndarray,
        *,
        site_name: str | None = None,
        batch_col: str | None = None,
        sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        nuisance: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
        allow_quantile: bool = True,
        overwrite: bool = False,
        inplace: bool = False,
    ) -> TohoHarmonizer:
        """Calibrate one or more unseen sites onto the frozen barycenter/reference using a small calibration batch.

        In Hierarchical `BW-OT` (`nested_hierarchical`), automatically blends each unseen site's
        calibration covariance toward its known parent (e.g., vendor) covariance prior rather than
        the flat global pooled covariance.
        """
        self._check_is_fitted()
        target = self if inplace else copy.deepcopy(self)

        if target.is_multibatch_ and target.multibatch_topology_ != "nested_hierarchical":
            if batch_col is None or batch_col not in target.batch_order_:
                raise ValueError(
                    f"For multi-batch models, batch_col must be one of the executed stages "
                    f"{target.batch_order_}; got {batch_col!r}."
                )
            x_cal, _, batch_dict, cov_input, nuis_input, subjs_cal, slopes_cal, _ = (
                target._resolve_inputs(
                    X_cal,
                    sites=sites,
                    covars=covars,
                    nuisance=nuisance,
                    subjects=subjects,
                    random_slopes=random_slopes,
                    is_fit=False,
                )
            )
            if batch_dict is None:
                raise ValueError(
                    f"Multi-batch adapt_unseen_site requires batch columns {target.batch_cols_}."
                )
            x_cur = target.domain_link_.forward(x_cal)
            if target.joint_batch_mean_model_ is not None and target.joint_batch_mean_cols_:
                c_eval = target.covariate_encoder_.transform(cov_input)
                batch_df = pd.DataFrame({col: batch_dict[col] for col in target.joint_batch_mean_cols_})
                x_cur = x_cur - target.joint_batch_mean_model_.predict_effect(
                    batch_df, c_eval, x_cur.shape[0], x_cur.shape[1]
                )
            for stage, col, p_cols in zip(
                target.batch_stages_, target.batch_stage_cols_, target.batch_stage_parent_cols_, strict=True
            ):
                if col == batch_col:
                    st_sites: np.ndarray | dict[str, np.ndarray] | None
                    if p_cols:
                        st_sites = {c: batch_dict[c] for c in [*p_cols, col]}
                    else:
                        st_sites = batch_dict[col] if site_name is None else None
                    stage.adapt_unseen_site(
                        x_cur,
                        site_name=site_name,
                        sites=st_sites,
                        covars=cov_input,
                        nuisance=nuis_input if stage.nuisance_active_ else None,
                        subjects=subjs_cal,
                        random_slopes=slopes_cal,
                        allow_quantile=allow_quantile,
                        overwrite=overwrite,
                        inplace=True,
                    )
                    break
                if col is None:
                    stage_sites: np.ndarray | dict[str, np.ndarray] | None = None
                elif p_cols:
                    stage_sites = {c: batch_dict[c] for c in [*p_cols, col]}
                else:
                    stage_sites = batch_dict[col]
                out_step = stage.transform(
                    x_cur,
                    sites=stage_sites,
                    covars=cov_input,
                    nuisance=nuis_input if stage.nuisance_active_ else None,
                    subjects=subjs_cal,
                    random_slopes=slopes_cal,
                )
                assert isinstance(out_step, np.ndarray)
                x_cur = out_step
            return target

        if not target.has_site_ or target.bw_map_ is None:
            raise ValueError(
                "adapt_unseen_site() is not applicable to site-ID-free models (site_col=None); "
                "continuous nuisance models already generalize zero-shot."
            )

        eff_sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None = sites
        if site_name is not None and not target.is_multibatch_:
            n_rows = len(X_cal)
            eff_sites = np.full(n_rows, str(site_name), dtype=object)

        x_cal, sites_cal, batch_dict_cal, cov_input, nuis_input, subjs_cal, slopes_cal, _ = (
            target._resolve_inputs(
                X_cal,
                sites=eff_sites,
                covars=covars,
                nuisance=nuisance,
                subjects=subjects,
                random_slopes=random_slopes,
                is_fit=False,
            )
        )
        parent_arrays_cal: list[np.ndarray] | None = None
        if target.multibatch_topology_ == "nested_hierarchical":
            if batch_dict_cal is None or target.leaf_site_col_ is None:
                raise ValueError(
                    f"Hierarchical adapt_unseen_site requires batch columns {target.batch_cols_}."
                )
            sites_cal = (
                np.full(len(x_cal), str(site_name), dtype=str)
                if site_name is not None
                else batch_dict_cal[target.leaf_site_col_]
            )
            parent_arrays_cal = [batch_dict_cal[p] for p in target.parent_cols_]

        if sites_cal is None:
            raise ValueError("`sites` or `site_name` must be provided for adapt_unseen_site().")
        if x_cal.shape[0] == 0:
            raise ValueError("Calibration batch X_cal must contain at least one sample.")
        if x_cal.shape[1] != target.n_features_in_:
            raise ValueError(
                f"Expected {target.n_features_in_} features, got {x_cal.shape[1]}."
            )
        if not np.all(np.isfinite(x_cal)):
            raise ValueError("Calibration feature matrix contains NaN or Inf values.")

        x_cal = target.domain_link_.forward(x_cal)
        c_cal = target.covariate_encoder_.transform(cov_input)
        cov_eff = (
            c_cal @ target.beta_
            if (c_cal is not None and target.beta_ is not None)
            else np.zeros_like(x_cal)
        )

        if target.use_longitudinal_:
            assert target.long_mu_ is not None and target.long_sd_ is not None and target.lme_ is not None
            z0 = (x_cal - target.long_mu_) / target.long_sd_
            u_eff = (
                target.lme_.predict_subject_effects(subjs_cal, x_cal.shape[1], slope_vals=slopes_cal)
                if subjs_cal is not None
                else np.zeros_like(z0)
            )
            resid_all = z0 - cov_eff - u_eff
        else:
            resid_all = x_cal - cov_eff

        if target.nuisance_active_ and target.nuisance_model_ is not None:
            nuis_eff = target.nuisance_model_.predict_effect(
                nuis_input, c_cal, x_cal.shape[0], x_cal.shape[1]
            )
            resid_all = resid_all - nuis_eff

        sigma_bio_all: np.ndarray | None = (
            target._predict_bio_scale(c_cal)
            if (target.heteroscedastic_active_ and target.scale_target_intercept_ is not None)
            else None
        )

        uniq_cal_sites = sorted(np.unique(sites_cal).tolist())
        for s in uniq_cal_sites:
            if s in target.bw_map_.site_maps_ and not overwrite:
                raise ValueError(
                    f"Site {s!r} is already registered in TohoHarmonizer; pass overwrite=True to replace."
                )

        for s in uniq_cal_sites:
            mask = sites_cal == s
            resid_s = resid_all[mask]
            n_s = int(resid_s.shape[0])

            if target.heteroscedastic_active_ and target.scale_target_intercept_ is not None:
                assert sigma_bio_all is not None
                offset_s = np.mean(resid_s, axis=0) - target.scale_target_intercept_
                target.scale_site_offsets_[s] = offset_s
                resid_s = (
                    resid_s - offset_s[None, :] - target.scale_target_intercept_[None, :]
                ) / sigma_bio_all[mask]

            if allow_quantile and target.quantile_active_ and target.quantile_map_ is not None:
                registered = target.quantile_map_.adapt_site(
                    resid_s,
                    s,
                    min_n=target.quantile_auto_min_n,
                    overwrite=overwrite,
                )
                if registered:
                    resid_s = target.quantile_map_.transform(resid_s, np.full(n_s, s))

            z_s = (resid_s - target.resid_mean_) / target.resid_scale_
            p_keys: list[str | None] | None = None
            if parent_arrays_cal is not None:
                p_keys = [str(p_arr[mask][0]) for p_arr in parent_arrays_cal]
            target.bw_map_.adapt_site(z_s, s, parent_keys=p_keys, overwrite=overwrite)
            target.site_counts_[s] = n_s

        return target

    def _to_state(self, prefix: str = "") -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize a fitted `TohoHarmonizer` (single-stage or multi-batch) into metadata + arrays."""
        site_col_ser: str | list[str] | None
        if self.site_col is None or isinstance(self.site_col, str):
            site_col_ser = self.site_col
        else:
            site_col_ser = [str(c) for c in self.site_col]

        ref_site_ser: str | dict[str, str] | None
        if self.reference_site is None or isinstance(self.reference_site, str):
            ref_site_ser = self.reference_site
        else:
            ref_site_ser = {str(k): str(v) for k, v in self.reference_site.items()}

        params_meta: dict[str, Any] = {
            "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
            "site_col": site_col_ser,
            "covar_cols": list(self.covar_cols) if self.covar_cols is not None else None,
            "spline_cols": list(self.spline_cols) if self.spline_cols is not None else None,
            "nuisance_cols": list(self.nuisance_cols) if self.nuisance_cols is not None else None,
            "nuisance_spline_cols": (
                list(self.nuisance_spline_cols) if self.nuisance_spline_cols is not None else None
            ),
            "nuisance_ridge_alpha": self.nuisance_ridge_alpha,
            "orthogonalize_nuisance": self.orthogonalize_nuisance,
            "nuisance_clip_quantiles": (
                list(self.nuisance_clip_quantiles)
                if self.nuisance_clip_quantiles is not None
                else None
            ),
            "nuisance_cv_groups": self.nuisance_cv_groups,
            "batch_order": self.batch_order,
            "batch_min_eta2": self.batch_min_eta2,
            "multibatch_strategy": self.multibatch_strategy,
            "batch_min_cov_relevance": self.batch_min_cov_relevance,
            "subject_col": self.subject_col,
            "random_slope_col": self.random_slope_col,
            "lme_solver": self.lme_solver,
            "quantile_pre": self.quantile_pre,
            "quantile_auto_min_n": self.quantile_auto_min_n,
            "quantile_auto_min_skew": self.quantile_auto_min_skew,
            "n_quantiles": self.n_quantiles,
            "quantile_shrinkage_n0": self.quantile_shrinkage_n0,
            "cov_shrinkage": self.cov_shrinkage,
            "reference_site": ref_site_ser,
            "n_knots": self.n_knots,
            "ridge_alpha": self.ridge_alpha,
            "barycenter_iter": self.barycenter_iter,
            "heteroscedastic": self.heteroscedastic,
            "scale_ridge_alpha": self.scale_ridge_alpha,
            "scale_log_clip": self.scale_log_clip,
            "robust": self.robust,
            "robust_huber_k": self.robust_huber_k,
            "domain_mode": (
                {str(k): str(v) for k, v in self.domain_mode.items()}
                if isinstance(self.domain_mode, Mapping)
                else self.domain_mode
            ),
            "return_features_only": self.return_features_only,
            "on_confounded": self.on_confounded,
        }
        fitted_meta: dict[str, Any] = {
            "feature_cols_": self.feature_cols_,
            "n_features_in_": self.n_features_in_,
            "site_counts_": self.site_counts_,
            "quantile_active_": self.quantile_active_,
            "quantile_skew_excess_": self.quantile_skew_excess_,
            "use_longitudinal_": self.use_longitudinal_,
            "heteroscedastic_active_": self.heteroscedastic_active_,
            "nuisance_active_": self.nuisance_active_,
            "robust_active_": self.robust_active_,
            "robust_outlier_frac_": self.robust_outlier_frac_,
            "robust_max_z_": self.robust_max_z_,
            "domain_active_": self.domain_active_,
            "feature_domains_": list(self.feature_domains_),
            "has_site_": self.has_site_,
            "is_multibatch_": self.is_multibatch_,
            "multibatch_topology_": self.multibatch_topology_,
            "parent_cols_": self.parent_cols_,
            "leaf_site_col_": self.leaf_site_col_,
            "parent_cov_weights_": self.parent_cov_weights_,
            "batch_cov_relevances_": self.batch_cov_relevances_,
            "joint_batch_mean_cols_": self.joint_batch_mean_cols_,
            "batch_cols_": self.batch_cols_,
            "batch_order_": self.batch_order_,
            "batch_skipped_": self.batch_skipped_,
            "batch_skipped_levels_": self.batch_skipped_levels_,
            "batch_stage_cols_": self.batch_stage_cols_,
            "batch_stage_parent_cols_": self.batch_stage_parent_cols_,
            "batch_variance_history_": self.batch_variance_history_,
            "fit_warnings_": self.fit_warnings_,
            "has_beta": self.beta_ is not None,
        }

        dom_meta, dom_arrays = self.domain_link_.to_state()
        arrays: dict[str, np.ndarray] = {f"{prefix}{k}": v for k, v in dom_arrays.items()}
        if self.is_multibatch_ and self.multibatch_topology_ != "nested_hierarchical":
            stage_metas: list[dict[str, Any]] = []
            for idx, st in enumerate(self.batch_stages_):
                st_prefix = f"{prefix}stage_{idx}__"
                st_meta, st_arrays = st._to_state(prefix=st_prefix)
                stage_metas.append(st_meta)
                arrays.update(st_arrays)

            cov_meta_mb, cov_arrays_mb = self.covariate_encoder_.to_state()
            arrays.update({f"{prefix}mb_cov__{k}": v for k, v in cov_arrays_mb.items()})

            jbm_meta: dict[str, Any] | None = None
            if self.joint_batch_mean_model_ is not None:
                jbm_meta, jbm_arrays = self.joint_batch_mean_model_.to_state(
                    prefix=f"{prefix}jbm__"
                )
                arrays.update(jbm_arrays)

            meta: dict[str, Any] = {
                "schema_version": _SCHEMA_VERSION,
                "params": params_meta,
                "fitted": fitted_meta,
                "domain_link": dom_meta,
                "batch_stages": stage_metas,
                "mb_covariate_encoder": cov_meta_mb,
                "joint_batch_mean_model": jbm_meta,
            }
            return (meta, arrays)

        cov_meta, cov_arrays = self.covariate_encoder_.to_state()
        bw_meta: dict[str, Any] | None = None
        bw_arrays: dict[str, np.ndarray] = {}
        if self.bw_map_ is not None:
            bw_meta, bw_arrays = self.bw_map_.to_state()

        raw_arrays: dict[str, np.ndarray] = {
            "resid_mean": self.resid_mean_,
            "resid_scale": self.resid_scale_,
        }
        raw_arrays.update(cov_arrays)
        raw_arrays.update(bw_arrays)

        if self.beta_ is not None:
            raw_arrays["beta"] = self.beta_

        nuis_meta: dict[str, Any] | None = None
        if self.nuisance_active_ and self.nuisance_model_ is not None:
            nuis_meta, nuis_arrays = self.nuisance_model_.to_state(prefix="nuis_")
            raw_arrays.update(nuis_arrays)

        q_meta: dict[str, Any] | None = None
        if self.quantile_active_ and self.quantile_map_ is not None:
            q_meta, q_arrays = self.quantile_map_.to_state()
            raw_arrays.update(q_arrays)

        lme_meta: dict[str, Any] | None = None
        if self.use_longitudinal_ and self.lme_ is not None:
            assert self.long_mu_ is not None and self.long_sd_ is not None
            lme_meta, lme_arrays = self.lme_.to_state()
            raw_arrays.update(lme_arrays)
            raw_arrays["long_mu"] = self.long_mu_
            raw_arrays["long_sd"] = self.long_sd_

        scale_meta: dict[str, Any] | None = None
        if (
            self.heteroscedastic_active_
            and self.scale_beta_ is not None
            and self.scale_target_intercept_ is not None
        ):
            scale_sites = sorted(self.scale_site_offsets_.keys())
            scale_meta = {"site_names": scale_sites}
            raw_arrays["scale_beta"] = self.scale_beta_
            raw_arrays["scale_target_intercept"] = self.scale_target_intercept_
            raw_arrays["scale_site_offsets"] = np.stack(
                [self.scale_site_offsets_[s] for s in scale_sites], axis=0
            )

        arrays.update({f"{prefix}{k}": v for k, v in raw_arrays.items()})
        meta = {
            "schema_version": _SCHEMA_VERSION,
            "params": params_meta,
            "fitted": fitted_meta,
            "domain_link": dom_meta,
            "covariate_encoder": cov_meta,
            "nuisance_model": nuis_meta,
            "bw_map": bw_meta,
            "quantile_map": q_meta,
            "lme": lme_meta,
            "scale_model": scale_meta,
        }
        return (meta, arrays)

    @classmethod
    def _from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
        prefix: str = "",
    ) -> TohoHarmonizer:
        """Reconstruct a fitted `TohoHarmonizer` from deserialized metadata + arrays."""
        params = meta["params"]
        raw_nuis_alpha = params.get("nuisance_ridge_alpha", "gcv")
        nuis_alpha: NuisanceAlphaMode = "gcv" if raw_nuis_alpha == "gcv" else float(raw_nuis_alpha)
        raw_clip_q = params.get("nuisance_clip_quantiles")
        nuis_clip_q = (
            (float(raw_clip_q[0]), float(raw_clip_q[1])) if raw_clip_q is not None else None
        )
        obj = cls(
            feature_cols=params["feature_cols"],
            site_col=params["site_col"],
            covar_cols=params["covar_cols"],
            spline_cols=params["spline_cols"],
            nuisance_cols=params.get("nuisance_cols"),
            nuisance_spline_cols=params.get("nuisance_spline_cols"),
            nuisance_ridge_alpha=nuis_alpha,
            orthogonalize_nuisance=bool(params.get("orthogonalize_nuisance", True)),
            nuisance_clip_quantiles=nuis_clip_q,
            nuisance_cv_groups=params.get("nuisance_cv_groups"),
            batch_order=params.get("batch_order", "auto"),
            batch_min_eta2=float(params.get("batch_min_eta2", 0.005)),
            multibatch_strategy=params.get("multibatch_strategy", "auto"),
            batch_min_cov_relevance=float(params.get("batch_min_cov_relevance", 0.15)),
            subject_col=params["subject_col"],
            random_slope_col=params.get("random_slope_col"),
            lme_solver=params.get("lme_solver", "ridge_blup"),
            quantile_pre=params["quantile_pre"],
            quantile_auto_min_n=int(params["quantile_auto_min_n"]),
            quantile_auto_min_skew=float(params.get("quantile_auto_min_skew", 0.0)),
            n_quantiles=int(params["n_quantiles"]),
            quantile_shrinkage_n0=float(params["quantile_shrinkage_n0"]),
            cov_shrinkage=params["cov_shrinkage"],
            reference_site=params["reference_site"],
            n_knots=int(params["n_knots"]),
            ridge_alpha=float(params["ridge_alpha"]),
            barycenter_iter=int(params["barycenter_iter"]),
            heteroscedastic=bool(params.get("heteroscedastic", False)),
            scale_ridge_alpha=float(params.get("scale_ridge_alpha", 1.0)),
            scale_log_clip=float(params.get("scale_log_clip", 2.0)),
            robust=params.get("robust", False),
            robust_huber_k=float(params.get("robust_huber_k", 1.5)),
            domain_mode=params.get("domain_mode", "none"),
            return_features_only=bool(params["return_features_only"]),
            on_confounded=params.get("on_confounded", "error"),
        )
        fitted = meta["fitted"]
        obj.feature_cols_ = list(fitted["feature_cols_"])
        obj.n_features_in_ = int(fitted["n_features_in_"])
        obj.site_counts_ = {str(k): int(v) for k, v in fitted["site_counts_"].items()}
        obj.quantile_active_ = bool(fitted["quantile_active_"])
        obj.quantile_skew_excess_ = float(fitted.get("quantile_skew_excess_", 0.0))
        obj.use_longitudinal_ = bool(fitted["use_longitudinal_"])
        obj.heteroscedastic_active_ = bool(fitted.get("heteroscedastic_active_", False))
        obj.nuisance_active_ = bool(fitted.get("nuisance_active_", False))
        obj.robust_active_ = bool(fitted.get("robust_active_", False))
        obj.robust_outlier_frac_ = float(fitted.get("robust_outlier_frac_", 0.0))
        obj.robust_max_z_ = float(fitted.get("robust_max_z_", 0.0))
        dom_meta_in = meta.get("domain_link")
        local_arrays_all = (
            {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}
            if prefix
            else arrays
        )
        if dom_meta_in is not None:
            obj.domain_link_ = DomainLinkTransform.from_state(dom_meta_in, local_arrays_all)
        else:
            obj.domain_link_ = DomainLinkTransform(domain_mode="none").fit(
                np.zeros((1, obj.n_features_in_), dtype=np.float64),
                feature_names=obj.feature_cols_,
            )
        obj.domain_active_ = obj.domain_link_.active_
        obj.feature_domains_ = list(obj.domain_link_.feature_domains_)
        obj.has_site_ = bool(fitted.get("has_site_", True))
        obj.is_multibatch_ = bool(fitted.get("is_multibatch_", False))
        obj.multibatch_topology_ = str(
            fitted.get(
                "multibatch_topology_",
                "sequential" if obj.is_multibatch_ else ("single" if obj.has_site_ else "site_free"),
            )
        )
        obj.parent_cols_ = list(fitted.get("parent_cols_", []))
        obj.leaf_site_col_ = fitted.get("leaf_site_col_")
        obj.parent_cov_weights_ = {
            str(k): float(v) for k, v in fitted.get("parent_cov_weights_", {}).items()
        }
        obj.batch_cov_relevances_ = {
            str(k): float(v) for k, v in fitted.get("batch_cov_relevances_", {}).items()
        }
        obj.joint_batch_mean_cols_ = list(fitted.get("joint_batch_mean_cols_", []))
        obj.batch_cols_ = list(fitted.get("batch_cols_", []))
        obj.batch_order_ = list(fitted.get("batch_order_", []))
        obj.batch_skipped_ = list(fitted.get("batch_skipped_", []))
        obj.batch_skipped_levels_ = {
            str(k): list(v) for k, v in fitted.get("batch_skipped_levels_", {}).items()
        }
        obj.batch_stage_cols_ = list(fitted.get("batch_stage_cols_", []))
        raw_pcols = fitted.get("batch_stage_parent_cols_")
        obj.batch_stage_parent_cols_ = (
            [list(pc) for pc in raw_pcols]
            if raw_pcols is not None
            else [[] for _ in obj.batch_stage_cols_]
        )
        obj.batch_variance_history_ = [
            {str(k): float(v) for k, v in rec.items()}
            for rec in fitted.get("batch_variance_history_", [])
        ]
        obj.fit_warnings_ = list(fitted["fit_warnings_"])

        if obj.is_multibatch_ and obj.multibatch_topology_ != "nested_hierarchical":
            stage_metas = meta.get("batch_stages", [])
            obj.batch_stages_ = [
                cls._from_state(st_meta, arrays, prefix=f"{prefix}stage_{idx}__")
                for idx, st_meta in enumerate(stage_metas)
            ]
            for st in obj.batch_stages_:
                st._is_stage = True
            nuis_stages = [st for st in obj.batch_stages_ if st.nuisance_active_]
            obj.nuisance_alphas_ = nuis_stages[0].nuisance_alphas_ if nuis_stages else None
            mb_cov_meta = meta.get("mb_covariate_encoder")
            if mb_cov_meta is not None:
                cov_prefix = f"{prefix}mb_cov__"
                cov_arrs = {
                    k[len(cov_prefix) :]: v for k, v in arrays.items() if k.startswith(cov_prefix)
                }
                obj.covariate_encoder_ = CovariateDesignEncoder.from_state(mb_cov_meta, cov_arrs)
            else:
                obj.covariate_encoder_ = CovariateDesignEncoder(
                    covar_cols=obj.covar_cols,
                    spline_cols=obj.spline_cols,
                    n_knots=obj.n_knots,
                ).fit(None)
            jbm_meta = meta.get("joint_batch_mean_model")
            obj.joint_batch_mean_model_ = (
                ContinuousNuisanceModel.from_state(jbm_meta, arrays)
                if jbm_meta is not None
                else None
            )
            obj.nuisance_model_ = None
            obj.lme_ = None
            obj.long_mu_ = None
            obj.long_sd_ = None
            obj.beta_ = None
            obj.scale_beta_ = None
            obj.scale_target_intercept_ = None
            obj.scale_site_offsets_ = {}
            obj.quantile_map_ = None
            obj.resid_mean_ = np.zeros(obj.n_features_in_, dtype=np.float64)
            obj.resid_scale_ = np.ones(obj.n_features_in_, dtype=np.float64)
            obj.bw_map_ = None
            obj.is_fitted_ = True
            return obj

        obj.joint_batch_mean_model_ = None

        local_arrays = (
            {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}
            if prefix
            else arrays
        )
        obj.batch_stages_ = []
        obj.resid_mean_ = np.asarray(local_arrays["resid_mean"], dtype=np.float64)
        obj.resid_scale_ = np.asarray(local_arrays["resid_scale"], dtype=np.float64)
        obj.beta_ = (
            np.asarray(local_arrays["beta"], dtype=np.float64) if fitted["has_beta"] else None
        )

        obj.covariate_encoder_ = CovariateDesignEncoder.from_state(
            meta["covariate_encoder"], local_arrays
        )
        nuis_meta = meta.get("nuisance_model")
        if nuis_meta is not None:
            obj.nuisance_model_ = ContinuousNuisanceModel.from_state(nuis_meta, local_arrays)
            obj.nuisance_alphas_ = obj.nuisance_model_.alphas_
        else:
            obj.nuisance_model_ = None
            obj.nuisance_alphas_ = None

        if meta.get("bw_map") is not None:
            obj.bw_map_ = BuresWassersteinMap.from_state(meta["bw_map"], local_arrays)
        else:
            obj.bw_map_ = None

        if meta.get("quantile_map") is not None:
            obj.quantile_map_ = QuantileBarycenterMap.from_state(meta["quantile_map"], local_arrays)
        else:
            obj.quantile_map_ = None

        if meta.get("lme") is not None:
            obj.lme_ = LongitudinalLMEEffects.from_state(meta["lme"], local_arrays)
            obj.long_mu_ = np.asarray(local_arrays["long_mu"], dtype=np.float64)
            obj.long_sd_ = np.asarray(local_arrays["long_sd"], dtype=np.float64)
        else:
            obj.lme_ = None
            obj.long_mu_ = None
            obj.long_sd_ = None

        scale_meta = meta.get("scale_model")
        if scale_meta is not None:
            scale_sites = list(scale_meta["site_names"])
            offs = np.asarray(local_arrays["scale_site_offsets"], dtype=np.float64)
            obj.scale_beta_ = np.asarray(local_arrays["scale_beta"], dtype=np.float64)
            obj.scale_target_intercept_ = np.asarray(
                local_arrays["scale_target_intercept"], dtype=np.float64
            )
            obj.scale_site_offsets_ = {s: offs[i] for i, s in enumerate(scale_sites)}
        else:
            obj.scale_beta_ = None
            obj.scale_target_intercept_ = None
            obj.scale_site_offsets_ = {}

        obj.is_fitted_ = True
        return obj

    def save(self, path: str | Path) -> Path:
        """Serialize a fitted `TohoHarmonizer` to disk.

        By default writes a pickle-free compressed `.toho` / `.npz` archive containing UTF-8 JSON
        metadata (`schema_version` + hyperparameters + fitted flags) and `float64` NumPy arrays.
        If `path` ends with `.joblib`, delegates to `joblib.dump`.

        Parameters
        ----------
        path : str or Path
            Destination file path (parent directories are created automatically).

        Returns
        -------
        Path
            Resolved path to the written model archive.
        """
        self._check_is_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.suffix.lower() == ".joblib":
            import joblib

            joblib.dump(self, out_path)
            return out_path

        meta, arrays = self._to_state(prefix="")
        meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        arrays["__toho_meta_json__"] = meta_bytes

        # Write via binary handle so numpy does not auto-append `.npz` to `.toho` filenames
        with out_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)  # type: ignore[arg-type]
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TohoHarmonizer:
        """Load a serialized `TohoHarmonizer` from `.toho` / `.npz` (pickle-free) or `.joblib`.

        Validates archive integrity and `schema_version` compatibility (`0.1.x`–`0.3.x`).

        Parameters
        ----------
        path : str or Path
            Path to a previously saved model file.

        Returns
        -------
        TohoHarmonizer
            Reconstructed fitted harmonizer reproducing bit-identical transforms.

        Raises
        ------
        ValueError
            If the archive is missing metadata or has an unsupported `schema_version`, or if a
            `.joblib` model was saved by an earlier version of `toho`.
        """
        in_path = Path(path)
        if in_path.suffix.lower() == ".joblib":
            import joblib

            loaded = joblib.load(in_path)
            if not isinstance(loaded, cls):
                raise TypeError(f"Loaded object is {type(loaded)!r}, expected {cls.__name__}.")
            return loaded

        with np.load(in_path, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k]) for k in data.files}

        if "__toho_meta_json__" not in arrays:
            raise ValueError(f"Invalid or corrupted toho model archive {in_path}: missing metadata.")
        meta = json.loads(bytes(arrays["__toho_meta_json__"].tolist()).decode("utf-8"))
        _validate_schema_version(meta.get("schema_version"))
        return cls._from_state(meta, arrays, prefix="")

    @classmethod
    def fit_federated(
        cls,
        site_tables: Mapping[str, pd.DataFrame | tuple[np.ndarray, np.ndarray | None]],
        *,
        feature_cols: Sequence[str] | None = None,
        site_col: str = "site_id",
        covar_cols: Sequence[str] | None = None,
        spline_cols: Sequence[str] | None = None,
        quantile_pre: bool | Literal["auto"] = False,
        quantile_auto_min_n: int = 25,
        quantile_auto_min_skew: float = 0.35,
        n_quantiles: int = 101,
        quantile_shrinkage_n0: float = 25.0,
        cov_shrinkage: CovShrinkageMode = "double",
        reference_site: str | None = None,
        n_knots: int = 4,
        ridge_alpha: float = 1e-2,
        barycenter_iter: int = 12,
        min_site_n: int = 5,
        return_features_only: bool = False,
        on_confounded: ConfoundedMode = "error",
    ) -> tuple[TohoHarmonizer, FederatedFitReport]:
        """Fit a `TohoHarmonizer` across decentralized site tables with zero subject rows shared.

        Convenience classmethod delegating to `toho.federated.fit_federated()`.

        Parameters
        ----------
        site_tables : Mapping[str, DataFrame or tuple[ndarray, ndarray | None]]
            Mapping from site ID to each hospital's local dataset.
        min_site_n : int, default=5
            Minimum sample count per site enforced as a privacy disclosure guardrail.
        **kwargs
            Standard `TohoHarmonizer` hyperparameters.

        Returns
        -------
        tuple[TohoHarmonizer, FederatedFitReport]
            Fitted harmonizer numerically equivalent to pooled `.fit()` plus payload/privacy report.
        """
        from toho.federated import fit_federated as _fit_federated

        return _fit_federated(
            site_tables,
            feature_cols=feature_cols,
            site_col=site_col,
            covar_cols=covar_cols,
            spline_cols=spline_cols,
            quantile_pre=quantile_pre,
            quantile_auto_min_n=quantile_auto_min_n,
            quantile_auto_min_skew=quantile_auto_min_skew,
            n_quantiles=n_quantiles,
            quantile_shrinkage_n0=quantile_shrinkage_n0,
            cov_shrinkage=cov_shrinkage,
            reference_site=reference_site,
            n_knots=n_knots,
            ridge_alpha=ridge_alpha,
            barycenter_iter=barycenter_iter,
            min_site_n=min_site_n,
            return_features_only=return_features_only,
            on_confounded=on_confounded,
        )


# Descriptive alias for callers expecting the method name
BWOTHarmonizer = TohoHarmonizer


@overload
def harmonize_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    site_col: str | Sequence[str] | None = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    *,
    nuisance_cols: Sequence[str] | None = None,
    nuisance_spline_cols: Sequence[str] | None = None,
    nuisance_ridge_alpha: NuisanceAlphaMode = "gcv",
    orthogonalize_nuisance: bool = True,
    nuisance_cv_groups: str | None = None,
    batch_order: BatchOrderMode = "auto",
    batch_min_eta2: float = 0.005,
    multibatch_strategy: MultibatchStrategy = "auto",
    batch_min_cov_relevance: float = 0.15,
    subject_col: str | None = None,
    random_slope_col: str | None = None,
    lme_solver: LMESolverMode = "ridge_blup",
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | Mapping[str, str] | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    robust: RobustMode = "auto",
    domain_mode: DomainMode = "none",
    on_confounded: ConfoundedMode = "error",
    return_diagnostics: Literal[False] = False,
    run_audit_classifiers: bool = True,
) -> pd.DataFrame: ...


@overload
def harmonize_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    site_col: str | Sequence[str] | None = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    *,
    nuisance_cols: Sequence[str] | None = None,
    nuisance_spline_cols: Sequence[str] | None = None,
    nuisance_ridge_alpha: NuisanceAlphaMode = "gcv",
    orthogonalize_nuisance: bool = True,
    nuisance_cv_groups: str | None = None,
    batch_order: BatchOrderMode = "auto",
    batch_min_eta2: float = 0.005,
    multibatch_strategy: MultibatchStrategy = "auto",
    batch_min_cov_relevance: float = 0.15,
    subject_col: str | None = None,
    random_slope_col: str | None = None,
    lme_solver: LMESolverMode = "ridge_blup",
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | Mapping[str, str] | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    robust: RobustMode = "auto",
    domain_mode: DomainMode = "none",
    on_confounded: ConfoundedMode = "error",
    return_diagnostics: Literal[True],
    run_audit_classifiers: bool = True,
) -> tuple[pd.DataFrame, HarmonizationAudit]: ...


def harmonize_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    site_col: str | Sequence[str] | None = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    *,
    nuisance_cols: Sequence[str] | None = None,
    nuisance_spline_cols: Sequence[str] | None = None,
    nuisance_ridge_alpha: NuisanceAlphaMode = "gcv",
    orthogonalize_nuisance: bool = True,
    nuisance_cv_groups: str | None = None,
    batch_order: BatchOrderMode = "auto",
    batch_min_eta2: float = 0.005,
    multibatch_strategy: MultibatchStrategy = "auto",
    batch_min_cov_relevance: float = 0.15,
    subject_col: str | None = None,
    random_slope_col: str | None = None,
    lme_solver: LMESolverMode = "ridge_blup",
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | Mapping[str, str] | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    robust: RobustMode = "auto",
    domain_mode: DomainMode = "none",
    on_confounded: ConfoundedMode = "error",
    return_diagnostics: bool = False,
    run_audit_classifiers: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, HarmonizationAudit]:
    """One-line pooled table harmonization with optional diagnostic audit report.

    Fits a `TohoHarmonizer` on `df` and returns the harmonized `DataFrame` (or a
    `(harmonized_df, HarmonizationAudit)` tuple when `return_diagnostics=True`).
    Supports single-site (`str`), site-ID-free continuous nuisance (`site_col=None`),
    hybrid (`site_col` + `nuisance_cols`), and sequential multi-batch (`site_col=[...]`).
    """
    harm = TohoHarmonizer(
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        nuisance_cols=nuisance_cols,
        nuisance_spline_cols=nuisance_spline_cols,
        nuisance_ridge_alpha=nuisance_ridge_alpha,
        orthogonalize_nuisance=orthogonalize_nuisance,
        nuisance_cv_groups=nuisance_cv_groups,
        batch_order=batch_order,
        batch_min_eta2=batch_min_eta2,
        multibatch_strategy=multibatch_strategy,
        batch_min_cov_relevance=batch_min_cov_relevance,
        subject_col=subject_col,
        random_slope_col=random_slope_col,
        lme_solver=lme_solver,
        quantile_pre=quantile_pre,
        quantile_shrinkage_n0=quantile_shrinkage_n0,
        cov_shrinkage=cov_shrinkage,
        reference_site=reference_site,
        heteroscedastic=heteroscedastic,
        scale_ridge_alpha=scale_ridge_alpha,
        robust=robust,
        domain_mode=domain_mode,
        on_confounded=on_confounded,
    )
    harm_out = harm.fit_transform(df)
    assert isinstance(harm_out, pd.DataFrame)
    if not return_diagnostics:
        return harm_out

    audit = audit_harmonization(
        df,
        harm_out,
        feature_cols=harm.feature_cols_,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        nuisance_cols=list(dict.fromkeys(list(nuisance_cols or []) + list(nuisance_spline_cols or [])))
        or None,
        run_classifiers=run_audit_classifiers,
        extra_warnings=harm.fit_warnings_,
    )
    return (harm_out, audit)
