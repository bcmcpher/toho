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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import pandas as pd
from scipy import sparse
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
from toho.longitudinal import LMESolverMode, LongitudinalLMEEffects, RowJacobian, SubjectRows
from toho.nuisance import ContinuousNuisanceModel, NuisanceAlphaMode
from toho.quantile import (
    QuantileBarycenterMap,
    max_skew_excess,
    mean_abs_skewness,
    resolve_quantile_rule,
    skipped_sites_message,
)
from toho.transport import (
    MEAN_SHRINKAGE_OFF_MESSAGE,
    BuresWassersteinMap,
    CovShrinkageMode,
    MeanShrinkageMode,
    compute_batch_cov_relevance,
    small_site_message,
)

if TYPE_CHECKING:
    from toho.federated import FederatedFitReport

_EPS = 1e-8
_SCHEMA_VERSION = "0.5.0"
_SUPPORTED_SCHEMA_MAJOR = 0
_MAX_SUPPORTED_SCHEMA_MINOR = 5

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


def _names(value: Sequence[str] | None) -> list[str] | None:
    return None if value is None else list(value)


def _write_site_col(value: str | Sequence[str] | None) -> str | list[str] | None:
    return value if value is None or isinstance(value, str) else [str(c) for c in value]


def _write_str_or_mapping(value: Any) -> Any:
    return {str(k): str(v) for k, v in value.items()} if isinstance(value, Mapping) else value


def _read_ridge_alpha(value: Any) -> NuisanceAlphaMode:
    return "gcv" if value == "gcv" else float(value)


def _read_quantile_pair(value: Any) -> tuple[float, float] | None:
    return None if value is None else (float(value[0]), float(value[1]))


def _same(value: Any) -> Any:
    return value


_REQUIRED: Any = object()


@dataclass(frozen=True)
class _ParamSpec:
    """How a `.toho` file stores one constructor parameter."""

    write: Callable[[Any], Any] = _same
    read: Callable[[Any], Any] = _same
    # The value for a file that an earlier version wrote without this parameter. It reproduces the
    # behavior of that version, so it can differ from the constructor default.
    if_missing: Any = _REQUIRED


# One entry per constructor parameter, in file order. Add a new parameter here with `if_missing` set.
_PARAM_SPECS: dict[str, _ParamSpec] = {
    "feature_cols": _ParamSpec(write=_names),
    "site_col": _ParamSpec(write=_write_site_col),
    "covar_cols": _ParamSpec(write=_names),
    "spline_cols": _ParamSpec(write=_names),
    "nuisance_cols": _ParamSpec(write=_names, if_missing=None),
    "nuisance_spline_cols": _ParamSpec(write=_names, if_missing=None),
    "nuisance_ridge_alpha": _ParamSpec(read=_read_ridge_alpha, if_missing="gcv"),
    "orthogonalize_nuisance": _ParamSpec(read=bool, if_missing=True),
    "nuisance_clip_quantiles": _ParamSpec(write=_names, read=_read_quantile_pair, if_missing=None),
    "nuisance_cv_groups": _ParamSpec(if_missing=None),
    "batch_order": _ParamSpec(if_missing="auto"),
    "batch_min_eta2": _ParamSpec(read=float, if_missing=0.005),
    "multibatch_strategy": _ParamSpec(if_missing="auto"),
    "batch_min_cov_relevance": _ParamSpec(read=float, if_missing=0.15),
    "subject_col": _ParamSpec(),
    "random_slope_col": _ParamSpec(if_missing=None),
    "lme_solver": _ParamSpec(if_missing="ridge_blup"),
    "quantile_pre": _ParamSpec(),
    "quantile_auto_min_n": _ParamSpec(read=int),
    "quantile_auto_min_skew": _ParamSpec(read=float, if_missing=0.0),
    "n_quantiles": _ParamSpec(read=int),
    "quantile_shrinkage_n0": _ParamSpec(read=float),
    "cov_shrinkage": _ParamSpec(),
    "mean_shrinkage": _ParamSpec(if_missing="none"),
    "reference_site": _ParamSpec(write=_write_str_or_mapping),
    "n_knots": _ParamSpec(read=int),
    "ridge_alpha": _ParamSpec(read=float),
    "barycenter_iter": _ParamSpec(read=int),
    "heteroscedastic": _ParamSpec(read=bool, if_missing=False),
    "scale_ridge_alpha": _ParamSpec(read=float, if_missing=1.0),
    "scale_log_clip": _ParamSpec(read=float, if_missing=2.0),
    "robust": _ParamSpec(if_missing=False),
    "robust_huber_k": _ParamSpec(read=float, if_missing=1.5),
    "domain_mode": _ParamSpec(write=_write_str_or_mapping, if_missing="none"),
    "return_features_only": _ParamSpec(read=bool),
    "on_confounded": _ParamSpec(if_missing="error"),
    "fit_only_covar_cols": _ParamSpec(write=_names, if_missing=None),
}


def _read_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return constructor arguments from the `params` metadata of a `.toho` file."""
    return {
        name: spec.read(params[name] if spec.if_missing is _REQUIRED else params.get(name, spec.if_missing))
        for name, spec in _PARAM_SPECS.items()
    }


def _hstack(*blocks: np.ndarray | None) -> np.ndarray | None:
    """Join design blocks that share rows. A single block is returned as it is."""
    present = [b for b in blocks if b is not None]
    return (np.hstack(present) if len(present) > 1 else present[0]) if present else None


def _same_information(target: np.ndarray, column: np.ndarray) -> bool:
    """Return True if `target` equals `column`, apart from a relabeling or a linear rescaling."""
    known = ~(pd.isna(target) | pd.isna(column))
    a, b = target[known], column[known]
    codes_a, levels_a = pd.factorize(a)
    codes_b, _ = pd.factorize(b)
    if len(a) < 3 or len(levels_a) < 2:
        return False
    # Codes follow the order of appearance, so they are equal exactly if the values map one to one.
    # That is always so when no value repeats, and then it says nothing.
    if len(levels_a) <= len(a) / 2 and np.array_equal(codes_a, codes_b):
        return True
    try:
        a_num, b_num = a.astype(np.float64), b.astype(np.float64)
    except (TypeError, ValueError):
        return False
    if np.ptp(b_num) == 0.0 or not (np.all(np.isfinite(a_num)) and np.all(np.isfinite(b_num))):
        return False
    return bool(abs(np.corrcoef(a_num, b_num)[0, 1]) > 1.0 - 1e-10)


@dataclass(frozen=True)
class _RowEffects:
    """Covariate and subject effects of each row, in the units of the residuals."""

    design: np.ndarray | None
    covariate: np.ndarray
    subject: np.ndarray | None  # None when the model is not longitudinal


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
        Subject identifier column enabling Longitudinal `BW-OT`. `transform()` predicts the effect
        of a subject that was not in training from the rows of that subject in the call. Pass all
        visits of such a subject together.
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
    mean_shrinkage : {"eb", "none"}, default="eb"
        `"eb"` shrinks each site mean toward the pooled mean (or the mean of its parent batch) by
        `tau2 / (tau2 + sigma2 / n_s)`, so a small site keeps the part of its offset that its rows
        cannot support. It has no effect with fewer than 3 sites, and it is not applied when an
        earlier stage removes the site means (active quantile stage, `heteroscedastic=True`, or a
        crossed multi-batch model). `"none"` uses the sample mean.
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
    fit_only_covar_cols : Sequence[str], optional
        Covariates that adjust the estimated site effects and the other slopes, but are not used in
        `transform()`. List a prediction target here and not in `covar_cols`. With `covar_cols`,
        `transform()` restores the effect from the row's own value, which leaks the target into the
        features. Numeric columns enter linearly. The site map also rescales the effect of these
        covariates, because it cannot tell it apart from other variation in a new row. Needs a
        DataFrame for `X` or `covars`.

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

    # Fitted effect of `fit_only_covar_cols`. Only adapt_unseen_site() uses it after fit().
    fit_only_encoder_: CovariateDesignEncoder | None = None
    fit_only_beta_: np.ndarray | None = None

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
        mean_shrinkage: MeanShrinkageMode = "eb",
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
        fit_only_covar_cols: Sequence[str] | None = None,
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
        self.mean_shrinkage = mean_shrinkage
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
        self.fit_only_covar_cols = fit_only_covar_cols

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled harmonizer, and reject one that an earlier version wrote."""
        if "on_confounded" not in state or (
            state.get("is_fitted_", False) and "batch_skipped_levels_" not in state
        ):
            raise ValueError(
                "This pickled or .joblib model was saved by an earlier version of toho and cannot be "
                "used. Refit the model, and save it as .toho to keep it readable by later versions."
            )
        for name, spec in _PARAM_SPECS.items():
            if name not in state:  # a parameter that is newer than the pickle
                state[name] = spec.if_missing
        super().__setstate__(state)

    def _encode_covariates(
        self, cov_input: pd.DataFrame | np.ndarray | None
    ) -> tuple[CovariateDesignEncoder, np.ndarray | None, CovariateDesignEncoder | None, np.ndarray | None]:
        """Fit the encoders. Return encoder and design of the protected, then the fit-only covariates."""
        enc = CovariateDesignEncoder(
            covar_cols=self.covar_cols, spline_cols=self.spline_cols, n_knots=self.n_knots
        )
        c_arr = enc.fit_transform(cov_input)
        if not self.fit_only_covar_cols:
            return (enc, c_arr, None, None)
        if not isinstance(cov_input, pd.DataFrame):
            raise ValueError(
                "fit_only_covar_cols names columns, so covariates must be a DataFrame. Pass a DataFrame "
                "as X or as covars."
            )
        fit_only_enc = CovariateDesignEncoder(covar_cols=self.fit_only_covar_cols)
        return (enc, c_arr, fit_only_enc, fit_only_enc.fit_transform(cov_input))

    def _check_target(self, y: Any, cov_input: pd.DataFrame | np.ndarray | None, n_rows: int) -> None:
        """Raise if the prediction target `y` is also a protected covariate."""
        targets: Any = y if sparse.issparse(y) else np.asarray(y)
        if targets.ndim == 0 or targets.shape[0] != n_rows:
            raise ValueError(f"y must have one value per row of X ({n_rows}); got shape {targets.shape}.")
        columns: dict[str, np.ndarray] = {}
        if isinstance(cov_input, pd.DataFrame):
            names = dict.fromkeys([*(self.covar_cols or []), *(self.spline_cols or [])])
            columns = {c: np.asarray(cov_input[c]) for c in names if c in cov_input.columns}
        elif cov_input is not None:
            arr = np.asarray(cov_input).reshape(n_rows, -1)
            columns = {f"covars[:, {j}]": arr[:, j] for j in range(arr.shape[1])}
        if sparse.issparse(targets):
            matrix: Any = targets
            by_column = matrix.reshape((n_rows, -1)).tocsc()  # one dense column at a time
            per_target = (by_column[:, [j]].toarray().ravel() for j in range(by_column.shape[1]))
        else:
            per_target = iter(targets.reshape(n_rows, -1).T)
        matches = {name for t in per_target for name, col in columns.items() if _same_information(t, col)}
        found = [name for name in columns if name in matches]
        if found:
            raise ValueError(
                f"The prediction target y is also a protected covariate: {found}. transform() restores "
                f"covariate effects from the covariate values of each row, so every harmonized row would "
                f"contain a function of its own label. Move these columns to fit_only_covar_cols."
            )

    def _check_confounding(
        self,
        cov_input: pd.DataFrame | np.ndarray | None,
        batches: Mapping[str, np.ndarray],
    ) -> None:
        """Raise or warn when a covariate cannot be separated from the batch columns."""
        enc, protected, fit_only_enc, fit_only = self._encode_covariates(cov_input)
        c_arr = _hstack(protected, fit_only)
        if c_arr is None:
            return
        sources = enc.output_sources() + (fit_only_enc.output_sources() if fit_only_enc is not None else [])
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
            sources,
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
        overlap = sorted((bio_cols | nuis_cols) & set(self.fit_only_covar_cols or []))
        if overlap:
            raise ValueError(
                f"Columns in fit_only_covar_cols cannot also be in covar_cols, spline_cols, nuisance_cols "
                f"or nuisance_spline_cols: {overlap}."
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

    def _fit_effects(
        self,
        x_tr: np.ndarray,
        sites_tr: np.ndarray,
        cov_input: pd.DataFrame | np.ndarray | None,
        subjs_tr: np.ndarray | None,
        slopes_tr: np.ndarray | None,
        *,
        robust: bool,
        nuisance: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
        """Fit Stage 1a: covariate, fit-only covariate and subject effects.

        Returns the residuals, the design of the protected covariates, the design of the fit-only
        covariates, and the site intercepts. The residuals exclude the fit-only effects, so that these
        do not bias the site statistics. `transform()` leaves those effects in the data.
        `nuisance` is a known nuisance effect in the units of the residuals, removed before the fit.
        """
        self.covariate_encoder_, c_tr, self.fit_only_encoder_, d_tr = self._encode_covariates(cov_input)
        design = _hstack(c_tr, d_tr)
        n_c = c_tr.shape[1] if c_tr is not None else 0

        self.use_longitudinal_ = subjs_tr is not None
        self.lme_ = None
        self.long_mu_ = None
        self.long_sd_ = None
        if subjs_tr is None:
            resid_tr, beta, site_intercepts = fit_covariate_and_site_effects(
                x_tr if nuisance is None else x_tr - nuisance,
                sites_tr,
                design,
                ridge_alpha=self.ridge_alpha,
                robust=robust,
                huber_k=self.robust_huber_k,
            )
        else:
            self.long_mu_ = np.mean(x_tr, axis=0)
            sd_g = np.std(x_tr, axis=0)
            self.long_sd_ = np.where(sd_g > _EPS, sd_g, 1.0)
            z0_tr = (x_tr - self.long_mu_) / self.long_sd_
            self.lme_ = LongitudinalLMEEffects(
                n_passes=2,
                ridge_alpha=self.ridge_alpha,
                solver=self.lme_solver,
            ).fit(
                z0_tr if nuisance is None else z0_tr - nuisance,
                sites_tr,
                subjs_tr,
                design,
                slope_tr=slopes_tr,
                n_fit_only=d_tr.shape[1] if d_tr is not None else 0,
            )
            self.lme_.nuisance_removed_ = nuisance is not None
            beta = self.lme_.beta_
            effects = _RowEffects(
                design=design,
                covariate=(
                    design @ beta if (design is not None and beta is not None) else np.zeros_like(z0_tr)
                ),
                subject=self.lme_.predict_subject_effects(subjs_tr, x_tr.shape[1], slope_vals=slopes_tr),
            )
            resid_tr = self._remove_effects(x_tr, effects, nuisance)
            site_intercepts = self.lme_.site_effects_
            # The site statistics need the subject effects adjusted for the fit-only covariates.
            # transform() must not, or a training row would contain its subject's own label.
            self.lme_.release_fit_only_effects()

        self.beta_ = beta[:n_c] if (beta is not None and n_c > 0) else None
        self.fit_only_beta_ = None
        if self.fit_only_encoder_ is not None:
            self.fit_only_beta_ = (
                beta[n_c:] if (beta is not None and d_tr is not None) else np.zeros((0, x_tr.shape[1]))
            )
        return (resid_tr, c_tr, d_tr, site_intercepts)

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
        small_msg = small_site_message(self.site_counts_)
        if small_msg is not None:
            self.fit_warnings_.append(small_msg)
            warnings.warn(small_msg, TohoRegimeWarning, stacklevel=2)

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
        q_rule = resolve_quantile_rule(
            self.quantile_pre,
            counts_arr.tolist(),
            min_n=int(self.quantile_auto_min_n),
            min_skew=float(self.quantile_auto_min_skew),
        )
        if q_rule.message is not None:
            self.fit_warnings_.append(q_rule.message)
            warnings.warn(q_rule.message, TohoRegimeWarning, stacklevel=2)
        use_quantile = q_rule.active
        self.quantile_skew_excess_ = 0.0

        # Stage 1a: Biological covariate encoding (+ optional longitudinal LME random intercepts)
        resid_tr, c_tr, d_tr, site_intercepts = self._fit_effects(
            x_tr, sites_tr, cov_input, subjs_tr, slopes_tr, robust=use_robust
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
                fit_only=d_tr,
                groups=nuis_groups_tr if nuis_groups_tr is not None else sites_tr,
            )
            self._warn_collinear_nuisance(nuis_mod)
            if nuis_mod.n_nuisance_features_ > 0:
                self.nuisance_model_ = nuis_mod
                self.nuisance_active_ = True
                self.nuisance_alphas_ = nuis_mod.alphas_
                nuis_eff_tr = nuis_mod.predict_effect(nuis_input, c_tr, x_tr.shape[0], x_tr.shape[1])
                if d_tr is None:
                    resid_tr = resid_tr - nuis_eff_tr
                else:
                    # The first fit did not contain the nuisance columns, so the fit-only effect took
                    # up any nuisance effect that correlates with it. Fit it again without that part.
                    resid_tr, *_ = self._fit_effects(
                        x_tr, sites_tr, cov_input, subjs_tr, slopes_tr, robust=use_robust, nuisance=nuis_eff_tr
                    )
                site_intercepts = {
                    str(s): (
                        _huber_location(resid_tr[sites_tr == s], k=self.robust_huber_k)
                        if use_robust
                        else np.mean(resid_tr[sites_tr == s], axis=0)
                    )
                    for s in uniq_sites
                }

        if self.lme_ is not None and parent_levels:
            self.lme_.set_parent_effects(sites_tr, parent_levels)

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
                _hstack(c_tr, d_tr),
                ridge_alpha=self.scale_ridge_alpha,
                log_clip=self.scale_log_clip,
            )
            if scale_beta is not None:
                self.heteroscedastic_active_ = True
                self.scale_beta_ = scale_beta[: c_tr.shape[1]]
                self.scale_target_intercept_ = target_int
                self.scale_site_offsets_ = site_offsets
                sigma_bio_tr = self._predict_bio_scale(c_tr)
                resid_tr = e_tr / sigma_bio_tr

        # Stage 2: Optional 1D Wasserstein / Empirical-Bayes Shrink-Quantile marginal alignment
        if q_rule.check_skew:
            by_site = [resid_tr[sites_tr == s] for s in uniq_sites]
            self.quantile_skew_excess_ = max_skew_excess(
                [(len(rows), mean_abs_skewness(rows)) for rows in by_site], min_site_n=q_rule.min_site_n
            )
            use_quantile = self.quantile_skew_excess_ >= float(self.quantile_auto_min_skew)
        self.quantile_active_ = use_quantile

        if self.quantile_active_:
            self.quantile_map_ = QuantileBarycenterMap(
                n_quantiles=self.n_quantiles,
                shrinkage_n0=self.quantile_shrinkage_n0,
                reference_site=ref_site_str,
                min_site_n=q_rule.min_site_n,
            ).fit(resid_tr, sites_tr)
            if self.quantile_map_.skipped_sites_:
                self.fit_warnings_.append(
                    skipped_sites_message(self.quantile_map_.skipped_sites_, q_rule.min_site_n)
                )
            resid_tr = self.quantile_map_.transform(resid_tr, sites_tr)
        else:
            self.quantile_map_ = None

        # Both stages remove the sample offset of each site, so the variance between the remaining site
        # means is not that of the true offsets
        mean_shrinkage = self.mean_shrinkage
        if mean_shrinkage == "eb" and (self.heteroscedastic_active_ or self.quantile_active_):
            mean_shrinkage = "none"
            if small_msg is not None:
                self.fit_warnings_.append(MEAN_SHRINKAGE_OFF_MESSAGE)
                warnings.warn(MEAN_SHRINKAGE_OFF_MESSAGE, TohoRegimeWarning, stacklevel=2)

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
            mean_shrinkage=mean_shrinkage,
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

    def _new_stage(self, site_col: str | list[str] | None, *, nuisance: bool, **overrides: Any) -> TohoHarmonizer:
        """Build an unfitted internal stage that has the parameters of this model, except as listed.

        A new constructor parameter reaches every stage without a change here.
        """
        params = self.get_params(deep=False)
        params.update(
            feature_cols=self.feature_cols_,
            site_col=site_col,
            reference_site=None,  # the outer value is a mapping; the caller passes the stage's own site
            nuisance_cv_groups=None,  # the caller passes the group labels to fit()
            domain_mode="none",  # the outer model has already applied the domain link
            return_features_only=True,
        )
        if not nuisance:
            params.update(nuisance_cols=None, nuisance_spline_cols=None)
        params.update(overrides)
        stage = TohoHarmonizer(**params)
        stage._is_stage = True
        return stage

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
        c_eval_enc, c_protected, _, c_fit_only = self._encode_covariates(cov_input)
        c_eval = _hstack(c_protected, c_fit_only)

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
            ).fit(x_cur, batch_df_tr, c_protected, fit_only=c_fit_only)
            mean_eff_tr = joint_mean_mod.predict_effect(
                batch_df_tr, c_protected, x_tr.shape[0], x_tr.shape[1]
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
                stage = self._new_stage(
                    stage_site_col,
                    nuisance=apply_nuis_here,
                    multibatch_strategy="hierarchical" if len(ch) > 1 else "auto",
                    mean_shrinkage="none",  # the joint mean model has removed the site means
                )
                stage_sites_in: np.ndarray | dict[str, np.ndarray] = (
                    {c: batch_dict[c] for c in ch} if len(ch) > 1 else batch_dict[leaf]
                )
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
                stage = self._new_stage(
                    chosen, nuisance=apply_nuis_here, reference_site=ref_map.get(chosen)
                )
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
            stage = self._new_stage(None, nuisance=True)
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
            Prediction target, as passed by a `scikit-learn` `Pipeline`. It is not used in the fit.
            It is compared with `covar_cols` and `spline_cols`, because a target that is also a
            protected covariate leaks into the harmonized features.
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
            combinations. If `y` holds the same information as a protected covariate.
        """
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
        if y is not None:
            self._check_target(y, cov_input, x_tr.shape[0])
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
        self.fit_only_encoder_ = None
        self.fit_only_beta_ = None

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

            resid_tr, c_tr, d_tr, _ = self._fit_effects(
                x_work, dummy_sites, cov_input, subjs_tr, slopes_tr, robust=use_robust_sf
            )

            nuis_only = ContinuousNuisanceModel(
                nuisance_cols=self.nuisance_cols,
                nuisance_spline_cols=self.nuisance_spline_cols,
                n_knots=self.n_knots,
                ridge_alpha=self.nuisance_ridge_alpha,
                orthogonalize_bio=self.orthogonalize_nuisance,
                clip_quantiles=self.nuisance_clip_quantiles,
            ).fit(resid_tr, nuis_input, c_tr, fit_only=d_tr, groups=nuis_groups_tr)
            self._warn_collinear_nuisance(nuis_only)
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

    def _row_effects(
        self,
        n_rows: int,
        cov_input: pd.DataFrame | np.ndarray | None,
        subjs_arr: np.ndarray | None,
        slopes_arr: np.ndarray | None,
    ) -> _RowEffects:
        """Predict the covariate effect of each row, and look up the stored subject effect.

        The rows of a subject that was not in training get a subject effect of zero here.
        """
        shape = (n_rows, self.n_features_in_)
        design = self.covariate_encoder_.transform(cov_input)
        covariate = (
            design @ self.beta_ if (design is not None and self.beta_ is not None) else np.zeros(shape)
        )
        subject: np.ndarray | None = None
        if self.use_longitudinal_:
            assert self.lme_ is not None
            subject = (
                self.lme_.predict_subject_effects(subjs_arr, self.n_features_in_, slope_vals=slopes_arr)
                if subjs_arr is not None
                else np.zeros(shape)
            )
        return _RowEffects(design=design, covariate=covariate, subject=subject)

    def _new_subject_rows(
        self,
        n_rows: int,
        sites_arr: np.ndarray | None,
        subjs_arr: np.ndarray | None,
        slopes_arr: np.ndarray | None,
        parent_levels: Sequence[np.ndarray] | None,
        usable: np.ndarray | None = None,
    ) -> tuple[SubjectRows, np.ndarray] | None:
        """Group the rows of subjects that were not in training, and return their site effects.

        Returns None if there are no such rows, or if an earlier version of `toho` fitted the model.
        """
        if self.lme_ is None:
            return None
        if not self.lme_.predicts_new_subjects:
            stored = self.lme_.subject_to_idx_
            if subjs_arr is None or any(str(u) not in stored for u in subjs_arr):
                warnings.warn(
                    "An earlier version of toho fitted this model, so it cannot predict the effects of "
                    "subjects that were not in training. Their effects are zero, which distorts their "
                    "harmonized values. Refit the model.",
                    TohoRegimeWarning,
                    stacklevel=4,
                )
            return None
        # A row at an unknown site passes through unchanged. Its unknown site effect must not change
        # the other rows of the subject.
        site_effect, known = self.lme_.lookup_site_effects(
            sites_arr if self.has_site_ else None, n_rows, parent_levels
        )
        group = self.lme_.new_subject_rows(subjs_arr, n_rows, slopes_arr, known, usable)
        return (group, site_effect[group.rows]) if len(group.rows) > 0 else None

    def _add_new_subject_effects(
        self,
        x_arr: np.ndarray,
        effects: _RowEffects,
        nuisance: np.ndarray | None,
        new_rows: tuple[SubjectRows, np.ndarray] | None,
    ) -> _RowEffects:
        """Predict the effects of the subjects in `new_rows` from their own rows of `x_arr`."""
        if new_rows is None:
            return effects
        assert self.lme_ is not None and effects.subject is not None
        group, site_effect = new_rows
        fixed = self._remove_effects(x_arr, effects, nuisance if self.lme_.nuisance_removed_ else None)
        subject = effects.subject.copy()
        subject[group.rows] = self.lme_.predict_new_subject_effects(fixed[group.rows] - site_effect, group)
        return replace(effects, subject=subject)

    def _recover_new_subject_effects(
        self,
        x_harm: np.ndarray,
        effects: _RowEffects,
        nuisance: np.ndarray | None,
        new_rows: tuple[SubjectRows, np.ndarray] | None,
        sites_arr: np.ndarray | None,
        parent_levels: Sequence[np.ndarray] | None,
    ) -> _RowEffects:
        """Find the effects that `_add_new_subject_effects()` gave, from the harmonized rows."""
        if new_rows is None:
            return effects
        assert self.lme_ is not None and effects.subject is not None
        group, site_effect = new_rows
        rows = group.rows
        offset = -site_effect
        if nuisance is not None and not self.lme_.nuisance_removed_:
            offset = offset + nuisance[rows]
        sites = sites_arr[rows] if sites_arr is not None else None
        design = effects.design[rows] if effects.design is not None else None
        parents = [p_arr[rows] for p_arr in parent_levels] if parent_levels else None
        subject = effects.subject.copy()
        subject[rows] = self.lme_.recover_new_subject_effects(
            self._remove_effects(x_harm, effects)[rows],
            offset,
            group,
            unmap=lambda r: self._unmap_residuals(r, sites, design, parents),
            jacobian=lambda r: self._unmap_jacobian(r, sites, design, parents),
        )
        return replace(effects, subject=subject)

    def _warn_collinear_nuisance(self, model: ContinuousNuisanceModel) -> None:
        """Warn that a nuisance effect was left in the data, because covariates explain its column."""
        if model.collinear_cols_:
            msg = (
                f"Nuisance columns {model.collinear_cols_} are collinear with the covariates, including "
                f"fit_only_covar_cols {list(self.fit_only_covar_cols or [])}. Their separate effect cannot "
                f"be estimated, so it is not removed."
            )
            self.fit_warnings_.append(msg)
            warnings.warn(msg, TohoRegimeWarning, stacklevel=4)

    def _fit_only_effect(
        self, cov_input: pd.DataFrame | np.ndarray | None, n_rows: int
    ) -> np.ndarray | None:
        """Predict the fit-only effect of calibration rows, or return None if it is not available.

        Rows without a known value get zero, which is the training average, and raise a warning.
        """
        if not self.fit_only_covar_cols:
            return None
        columns = list(self.fit_only_covar_cols)
        problem = ""
        effect: np.ndarray | None = None
        enc = self.fit_only_encoder_
        if enc is None or self.fit_only_beta_ is None:
            problem = f"This model does not contain the effect of fit_only_covar_cols {columns}."
        elif not isinstance(cov_input, pd.DataFrame) or any(c not in cov_input.columns for c in columns):
            problem = f"The calibration data do not have all fit_only_covar_cols {columns}."
        else:
            table = cov_input[columns]
            known = table.notna().all(axis=1).to_numpy()
            n_missing = int(np.sum(~known))
            unseen = enc.unseen_category_counts(table[known])
            for col in unseen:
                known = known & table[col].astype(str).isin(enc.known_categories(col) or set()).to_numpy()
            effect = np.zeros((n_rows, self.n_features_in_), dtype=np.float64)
            design = enc.transform(table[known]) if np.any(known) else None
            if design is not None:
                effect[known] = design @ self.fit_only_beta_
            if n_missing:
                problem += f"{n_missing} calibration rows have missing values in {columns}. "
            if unseen:
                problem += f"Categories not seen in fit() (rows per category): {unseen}. "
            if problem:
                problem += "The training average is used for these rows."
        if problem:
            # Level 3 is the caller of adapt_unseen_site()
            warnings.warn(
                f"{problem} If the mix of these covariates differs from the training data, their effect "
                f"becomes part of the site effect.",
                TohoRegimeWarning,
                stacklevel=3,
            )
        return effect

    def _nuisance_effect(
        self,
        n_rows: int,
        nuis_input: pd.DataFrame | np.ndarray | None,
        effects: _RowEffects,
    ) -> np.ndarray | None:
        """Predict the nuisance effect of each row, or return None if the model has none."""
        if not self.nuisance_active_ or self.nuisance_model_ is None:
            return None
        return self.nuisance_model_.predict_effect(
            nuis_input, effects.design, n_rows, self.n_features_in_
        )

    def _remove_effects(
        self, x_arr: np.ndarray, effects: _RowEffects, nuisance: np.ndarray | None = None
    ) -> np.ndarray:
        """Return residuals: `x_arr` without the covariate, subject and (if given) nuisance effects."""
        if effects.subject is not None:
            assert self.long_mu_ is not None and self.long_sd_ is not None
            resid = (x_arr - self.long_mu_) / self.long_sd_ - effects.covariate - effects.subject
        else:
            resid = x_arr - effects.covariate
        if nuisance is not None:
            resid = resid - nuisance
        return np.asarray(resid, dtype=np.float64)

    def _restore_effects(
        self, resid: np.ndarray, effects: _RowEffects, nuisance: np.ndarray | None = None
    ) -> np.ndarray:
        """Exact inverse of `_remove_effects()` for the same arguments."""
        if nuisance is not None:
            resid = resid + nuisance
        out = resid + effects.covariate
        if effects.subject is not None:
            assert self.long_mu_ is not None and self.long_sd_ is not None
            out = (out + effects.subject) * self.long_sd_ + self.long_mu_
        return np.asarray(out, dtype=np.float64)

    def _map_residuals(
        self,
        resid: np.ndarray,
        sites_arr: np.ndarray | None,
        design: np.ndarray | None,
        parent_levels: Sequence[np.ndarray] | None,
    ) -> np.ndarray:
        """Apply Stages 1b to 4 to the residuals of each row."""
        if not self.has_site_ or self.bw_map_ is None:
            return resid
        if sites_arr is None:
            raise ValueError("`sites` must be provided for site-conditioned TohoHarmonizer.")
        sigma_bio: np.ndarray | None = None
        if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
            sigma_bio = self._predict_bio_scale(design)
            offset_mat = self._lookup_scale_offsets(sites_arr, self.scale_site_offsets_, resid.shape[1])
            resid = (resid - offset_mat - self.scale_target_intercept_[None, :]) / sigma_bio

        if self.quantile_active_ and self.quantile_map_ is not None:
            resid = self.quantile_map_.transform(resid, sites_arr)

        z = (resid - self.resid_mean_) / self.resid_scale_
        z_harm = self.bw_map_.transform(z, sites_arr, parent_levels=parent_levels)
        resid_harm = z_harm * self.resid_scale_ + self.resid_mean_

        if sigma_bio is not None:
            assert self.scale_target_intercept_ is not None
            resid_harm = resid_harm * sigma_bio + self.scale_target_intercept_[None, :]
        return np.asarray(resid_harm, dtype=np.float64)

    def _unmap_residuals(
        self,
        resid_harm: np.ndarray,
        sites_arr: np.ndarray | None,
        design: np.ndarray | None,
        parent_levels: Sequence[np.ndarray] | None,
    ) -> np.ndarray:
        """Exact inverse of `_map_residuals()`."""
        if not self.has_site_ or self.bw_map_ is None:
            return resid_harm
        if sites_arr is None:
            raise ValueError("`sites` must be provided for site-conditioned TohoHarmonizer.")
        sigma_bio: np.ndarray | None = None
        if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
            sigma_bio = self._predict_bio_scale(design)
            resid_harm = (resid_harm - self.scale_target_intercept_[None, :]) / sigma_bio

        z_harm = (resid_harm - self.resid_mean_) / self.resid_scale_
        z_rec = self.bw_map_.inverse_transform(z_harm, sites_arr, parent_levels=parent_levels)
        resid_rec = z_rec * self.resid_scale_ + self.resid_mean_

        if self.quantile_active_ and self.quantile_map_ is not None:
            resid_rec = self.quantile_map_.inverse_transform(resid_rec, sites_arr)

        if sigma_bio is not None:
            assert self.scale_target_intercept_ is not None
            offset_mat = self._lookup_scale_offsets(
                sites_arr, self.scale_site_offsets_, resid_harm.shape[1]
            )
            resid_rec = resid_rec * sigma_bio + offset_mat + self.scale_target_intercept_[None, :]
        return np.asarray(resid_rec, dtype=np.float64)

    def _unmap_jacobian(
        self,
        resid_harm: np.ndarray,
        sites_arr: np.ndarray | None,
        design: np.ndarray | None,
        parent_levels: Sequence[np.ndarray] | None,
    ) -> RowJacobian:
        """Return the derivative of `_unmap_residuals()` at `resid_harm`."""
        n_rows, n_p = resid_harm.shape
        if not self.has_site_ or self.bw_map_ is None:
            ones = np.ones((n_rows, n_p), dtype=np.float64)
            return RowJacobian(ones, [np.eye(n_p)], np.zeros(n_rows, dtype=np.intp), ones)
        assert sites_arr is not None
        keys = np.column_stack([sites_arr.astype(str), *[p.astype(str) for p in parent_levels or ()]])
        combos, index = np.unique(keys, axis=0, return_inverse=True)
        probe = np.vstack([np.eye(n_p), np.zeros((1, n_p))])
        matrices = []
        for combo in combos:
            labels = [np.full(n_p + 1, name) for name in combo]
            out = self.bw_map_.inverse_transform(probe, labels[0], parent_levels=labels[1:] or None)
            matrices.append((out[:-1] - out[-1]).T)

        scale = np.ones((n_rows, n_p), dtype=np.float64)
        if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
            scale = self._predict_bio_scale(design)
            resid_harm = (resid_harm - self.scale_target_intercept_[None, :]) / scale
        left = scale * self.resid_scale_
        if self.quantile_active_ and self.quantile_map_ is not None:
            z_harm = (resid_harm - self.resid_mean_) / self.resid_scale_
            z_rec = self.bw_map_.inverse_transform(z_harm, sites_arr, parent_levels=parent_levels)
            left = left * self.quantile_map_.inverse_slope(
                z_rec * self.resid_scale_ + self.resid_mean_, sites_arr
            )
        return RowJacobian(left, matrices, index.reshape(-1), 1.0 / (scale * self.resid_scale_))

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
        usable: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply single-pass Stage 1–4 transform (flat, site-free, or Hierarchical BW-OT) returning ndarray."""
        n_rows = x_arr.shape[0]
        effects = self._row_effects(n_rows, cov_input, subjs_arr, slopes_arr)
        nuisance = self._nuisance_effect(n_rows, nuis_input, effects)
        new_rows = self._new_subject_rows(
            n_rows, sites_arr, subjs_arr, slopes_arr, parent_levels, usable
        )
        effects = self._add_new_subject_effects(x_arr, effects, nuisance, new_rows)
        resid = self._remove_effects(x_arr, effects, nuisance)
        return self._restore_effects(
            self._map_residuals(resid, sites_arr, effects.design, parent_levels), effects
        )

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
        usable: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact inverse of `_transform_single_site_array`."""
        n_rows = x_harm.shape[0]
        effects = self._row_effects(n_rows, cov_input, subjs_arr, slopes_arr)
        nuisance = self._nuisance_effect(n_rows, nuis_input, effects)
        new_rows = self._new_subject_rows(
            n_rows, sites_arr, subjs_arr, slopes_arr, parent_levels, usable
        )
        effects = self._recover_new_subject_effects(
            x_harm, effects, nuisance, new_rows, sites_arr, parent_levels
        )
        resid_harm = self._remove_effects(x_harm, effects)
        return self._restore_effects(
            self._unmap_residuals(resid_harm, sites_arr, effects.design, parent_levels), effects, nuisance
        )

    def _rows_with_known_levels(self, batch_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Return False for each row with a batch level whose effect the model cannot remove."""
        usable = np.ones(len(next(iter(batch_dict.values()))), dtype=bool)
        for col, levels in self._unseen_batch_levels(None, batch_dict).items():
            usable &= ~np.isin(batch_dict[col], list(levels))
        return usable

    def _apply_stage(
        self,
        x_arr: np.ndarray,
        sites: np.ndarray | dict[str, np.ndarray] | None,
        covars: pd.DataFrame | np.ndarray | None,
        nuisance: pd.DataFrame | np.ndarray | None,
        subjects: np.ndarray | None,
        slopes: np.ndarray | None,
        usable: np.ndarray,
        *,
        inverse: bool = False,
    ) -> np.ndarray:
        """Run `transform()` or its inverse for this internal stage of a multi-batch model.

        The outer model has checked the input and applied the domain link. `usable` marks the rows that
        keep no unknown batch effect of another stage.
        """
        _, sites_arr, batch_dict, cov_input, nuis_input, subjs_arr, slopes_arr, _ = self._resolve_inputs(
            x_arr,
            sites=sites,
            covars=covars,
            nuisance=nuisance if self.nuisance_active_ else None,
            subjects=subjects,
            random_slopes=slopes,
            is_fit=False,
        )
        parent_levels: list[np.ndarray] | None = None
        if self.is_multibatch_:
            assert batch_dict is not None and self.leaf_site_col_ is not None
            sites_arr = batch_dict[self.leaf_site_col_]
            parent_levels = [batch_dict[p] for p in self.parent_cols_] or None
        run = self._inverse_transform_single_site_array if inverse else self._transform_single_site_array
        return run(
            x_arr,
            sites_arr,
            cov_input,
            nuis_input,
            subjs_arr,
            slopes_arr,
            parent_levels=parent_levels,
            usable=usable,
        )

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
        """Apply frozen training harmonization maps to `X`. No fitted parameter depends on `X`.

        The output of a row depends on its own `covar_cols` and `spline_cols` values. Never list a
        prediction target there; use `fit_only_covar_cols`, which this method ignores.

        Unseen sites pass through flat categorical BW-OT unchanged (until registered via
        `adapt_unseen_site()`) and raise a `TohoRegimeWarning`, receive automatic zero-shot parent-level transport in Hierarchical
        `BW-OT` when their parent (e.g., vendor) is known, and still receive zero-shot physics
        alignment when continuous `nuisance_cols` are active.

        In longitudinal mode, a training subject keeps its stored effect. The effect of another
        subject is predicted from its rows in `X`, with the frozen variance components, slopes and
        site effects. Its output thus depends on which of its visits are in `X`, but not on other
        subjects. Pass all visits of such a subject in one call. Without subject IDs, each row is a
        subject with one visit.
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

            usable = self._rows_with_known_levels(batch_dict)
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
                x_cur = stage._apply_stage(
                    x_cur, stage_sites, cov_input, nuis_input, subjs_arr, slopes_arr, usable
                )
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
        """Exact inverse of `transform()` for all registered sites, parent-fallback rows, and multi-batch stages.

        For a subject that was not in training, pass the same visits as in the `transform()` call. The
        effect of such a subject depends on all of these rows, and the inverse is wrong without them.
        """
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

            usable = self._rows_with_known_levels(batch_dict)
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
                x_cur = stage._apply_stage(
                    x_cur, stage_sites, cov_input, nuis_input, subjs_arr, slopes_arr, usable, inverse=True
                )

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

        The rows of `X_cal` are training data. Include the `fit_only_covar_cols` columns, so that a
        different mix of these covariates is not taken for a site effect. The training average is used
        for a row with a missing or unseen value, or for all rows if a column is absent, and a
        `TohoRegimeWarning` is raised.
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
            usable = target._rows_with_known_levels(batch_dict)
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
                x_cur = stage._apply_stage(
                    x_cur, stage_sites, cov_input, nuis_input, subjs_cal, slopes_cal, usable
                )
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
        n_cal = x_cal.shape[0]
        effects = target._row_effects(n_cal, cov_input, subjs_cal, slopes_cal)
        nuisance_cal = target._nuisance_effect(n_cal, nuis_input, effects)
        fit_only_effect = target._fit_only_effect(cov_input, n_cal)

        sigma_bio_all: np.ndarray | None = (
            target._predict_bio_scale(effects.design)
            if (target.heteroscedastic_active_ and target.scale_target_intercept_ is not None)
            else None
        )

        uniq_cal_sites = sorted(np.unique(sites_cal).tolist())
        for s in uniq_cal_sites:
            if s in target.bw_map_.site_maps_ and not overwrite:
                raise ValueError(
                    f"Site {s!r} is already registered in TohoHarmonizer; pass overwrite=True to replace."
                )

        new_subjects: SubjectRows | None = None
        if target.lme_ is not None and target.lme_.predicts_new_subjects:
            effects, new_subjects = target._calibrate_longitudinal_effects(
                x_cal, sites_cal, subjs_cal, slopes_cal, effects, nuisance_cal, fit_only_effect
            )
        resid_all = target._remove_effects(x_cal, effects, nuisance_cal)
        if fit_only_effect is not None:
            resid_all = resid_all - fit_only_effect
        if new_subjects is not None and target.lme_ is not None:
            factor = np.ones_like(resid_all)
            factor[new_subjects.rows] = target.lme_.calibration_scale(new_subjects)
            for s in uniq_cal_sites:
                mask = sites_cal == s
                center = np.mean(resid_all[mask], axis=0)
                deviation = (resid_all[mask] - center) * factor[mask]
                resid_all[mask] = center + deviation - np.mean(deviation, axis=0)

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

        small_msg = small_site_message({s: target.site_counts_[s] for s in uniq_cal_sites})
        if small_msg is not None:
            warnings.warn(small_msg, TohoRegimeWarning, stacklevel=2)
        return target

    def _calibrate_longitudinal_effects(
        self,
        x_cal: np.ndarray,
        sites_cal: np.ndarray,
        subjs_cal: np.ndarray | None,
        slopes_cal: np.ndarray | None,
        effects: _RowEffects,
        nuisance: np.ndarray | None,
        fit_only_effect: np.ndarray | None,
    ) -> tuple[_RowEffects, SubjectRows | None]:
        """Store the site effects of new sites, then predict the effects of the new subjects there.

        The map of a new site then describes residuals without subject effects, as in training.
        """
        lme = self.lme_
        assert lme is not None and lme.intercept_ is not None
        fixed = self._remove_effects(x_cal, effects, nuisance if lme.nuisance_removed_ else None)
        if fit_only_effect is not None:
            fixed = fixed - fit_only_effect
        for s in np.unique(sites_cal).tolist():
            at_site = np.flatnonzero(sites_cal == s)
            group = lme.new_subject_rows(
                subjs_cal[at_site] if subjs_cal is not None else None,
                len(at_site),
                slopes_cal[at_site] if slopes_cal is not None else None,
                np.ones(len(at_site), dtype=bool),
            )
            lme.site_effects_[str(s)] = lme.estimate_site_effect(fixed[at_site], group) - lme.intercept_
            if subjs_cal is not None:
                lme.add_subject_site(np.unique(subjs_cal[at_site]).tolist(), str(s))
        new_rows = self._new_subject_rows(len(x_cal), sites_cal, subjs_cal, slopes_cal, None)
        if new_rows is None:
            return (effects, None)
        group, site_effect = new_rows
        assert effects.subject is not None
        subject = effects.subject.copy()
        subject[group.rows] = lme.predict_new_subject_effects(fixed[group.rows] - site_effect, group)
        return (replace(effects, subject=subject), group)

    def _to_state(self, prefix: str = "") -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize a fitted `TohoHarmonizer` (single-stage or multi-batch) into metadata + arrays."""
        params_meta: dict[str, Any] = {
            name: spec.write(getattr(self, name)) for name, spec in _PARAM_SPECS.items()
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

        fit_only_meta: dict[str, Any] | None = None
        if self.fit_only_encoder_ is not None and self.fit_only_beta_ is not None:
            fit_only_meta, fit_only_arrays = self.fit_only_encoder_.to_state()
            raw_arrays.update({f"fit_only__{k}": v for k, v in fit_only_arrays.items()})
            raw_arrays["fit_only__beta"] = self.fit_only_beta_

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
            "fit_only_encoder": fit_only_meta,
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
        obj = cls(**_read_params(meta["params"]))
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
        fit_only_meta = meta.get("fit_only_encoder")
        if fit_only_meta is not None:
            fo_prefix = "fit_only__"
            fo_arrays = {k[len(fo_prefix) :]: v for k, v in local_arrays.items() if k.startswith(fo_prefix)}
            obj.fit_only_encoder_ = CovariateDesignEncoder.from_state(fit_only_meta, fo_arrays)
            obj.fit_only_beta_ = np.asarray(fo_arrays["beta"], dtype=np.float64)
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

    def _longitudinal_models(self) -> list[LongitudinalLMEEffects]:
        """Return the longitudinal model of this harmonizer and of each internal stage."""
        own = [self.lme_] if self.lme_ is not None else []
        return own + [lme for stage in self.batch_stages_ for lme in stage._longitudinal_models()]

    def _without_subjects(self) -> TohoHarmonizer:
        """Return a copy without subject IDs and subject effects, or `self` if there are none."""
        if not self._longitudinal_models():
            return self
        out = copy.copy(self)
        if self.lme_ is not None:
            out.lme_ = self.lme_.without_subjects()
        out.batch_stages_ = [stage._without_subjects() for stage in self.batch_stages_]
        return out

    def save(self, path: str | Path, *, include_subjects: bool = False) -> Path:
        """Serialize a fitted `TohoHarmonizer` to disk.

        By default writes a pickle-free compressed `.toho` / `.npz` archive containing UTF-8 JSON
        metadata (`schema_version` + hyperparameters + fitted flags) and `float64` NumPy arrays.
        If `path` ends with `.joblib`, delegates to `joblib.dump`.

        Parameters
        ----------
        path : str or Path
            Destination file path (parent directories are created automatically).
        include_subjects : bool, default=False
            Write the IDs and the stored effects of the training subjects of a longitudinal model.
            Without them, the loaded model predicts the effect of a training subject from the rows in
            the call, as for a new subject. The output is the same if the call has all training rows of
            the subject. `load()` gives a warning for such a file. Set this to `True` to use
            `inverse_transform()` on output that this model gave for only some visits of a subject, or to
            save a site export with subjects who were also at another site.

        Returns
        -------
        Path
            Resolved path to the written model archive.
        """
        self._check_is_fitted()
        model = self if include_subjects else self._without_subjects()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.suffix.lower() == ".joblib":
            import joblib

            joblib.dump(model, out_path)
            return out_path

        meta, arrays = model._to_state(prefix="")
        meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        arrays["__toho_meta_json__"] = meta_bytes

        # Write via binary handle so numpy does not auto-append `.npz` to `.toho` filenames
        with out_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)  # type: ignore[arg-type]
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TohoHarmonizer:
        """Load a serialized `TohoHarmonizer` from `.toho` / `.npz` (pickle-free) or `.joblib`.

        Validates archive integrity and `schema_version` compatibility (`0.1.x`–`0.5.x`).

        Parameters
        ----------
        path : str or Path
            Path to a previously saved model file.

        Returns
        -------
        TohoHarmonizer
            Reconstructed fitted harmonizer reproducing bit-identical transforms. If the file has no
            subject effects, a `TohoRegimeWarning` reports it, and training subjects are treated as new.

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
            loaded._warn_subjects_removed()
            return loaded

        with np.load(in_path, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k]) for k in data.files}

        if "__toho_meta_json__" not in arrays:
            raise ValueError(f"Invalid or corrupted toho model archive {in_path}: missing metadata.")
        meta = json.loads(bytes(arrays["__toho_meta_json__"].tolist()).decode("utf-8"))
        _validate_schema_version(meta.get("schema_version"))
        model = cls._from_state(meta, arrays, prefix="")
        model._warn_subjects_removed()
        return model

    def _warn_subjects_removed(self) -> None:
        """Report that the loaded file holds no subject effects."""
        if any(lme.subjects_removed_ for lme in self._longitudinal_models()):
            # Level 3 is the caller of load()
            warnings.warn(
                "This model was saved without subject IDs and effects. The effect of each subject, also of "
                "a training subject, is predicted from its rows in the call. Pass all visits of a subject "
                "in one call. inverse_transform() does not restore the original values of output that the "
                "unsaved model gave for only some visits of a subject. Save with include_subjects=True to "
                "keep the training effects.",
                TohoRegimeWarning,
                stacklevel=3,
            )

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
        mean_shrinkage: MeanShrinkageMode = "eb",
        reference_site: str | None = None,
        n_knots: int = 4,
        ridge_alpha: float = 1e-2,
        barycenter_iter: int = 12,
        min_site_n: int = 5,
        min_cell_n: int = 5,
        spline_bounds: Mapping[str, tuple[float, float]] | None = None,
        return_features_only: bool = False,
        on_confounded: ConfoundedMode = "error",
    ) -> tuple[TohoHarmonizer, FederatedFitReport]:
        """Fit a `TohoHarmonizer` from the summary statistics of each site. Experimental.

        Convenience classmethod delegating to `toho.federated.fit_federated()`. The docstring of
        `toho.federated` lists what a site sends and the remaining privacy risks. It does not support
        `fit_only_covar_cols`: do not list a prediction target in `covar_cols` or `spline_cols`.

        Parameters
        ----------
        site_tables : Mapping[str, DataFrame or tuple[ndarray, ndarray | None]]
            Mapping from site ID to each hospital's local dataset.
        min_site_n : int, default=5
            Smallest number of rows of a site that sends anything.
        min_cell_n : int, default=5
            Smallest number of rows that a covariate column may single out, and that may lie between two
            quantiles.
        spline_bounds : mapping of str to (float, float), optional
            Bounds of the spline covariates. Without them, each site sends rounded bounds.
        **kwargs
            Standard `TohoHarmonizer` hyperparameters.

        Returns
        -------
        tuple[TohoHarmonizer, FederatedFitReport]
            Fitted harmonizer and a report. See `toho.federated` for the relation to a pooled fit.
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
            mean_shrinkage=mean_shrinkage,
            reference_site=reference_site,
            n_knots=n_knots,
            ridge_alpha=ridge_alpha,
            barycenter_iter=barycenter_iter,
            min_site_n=min_site_n,
            min_cell_n=min_cell_n,
            spline_bounds=spline_bounds,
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
    mean_shrinkage: MeanShrinkageMode = "eb",
    reference_site: str | Mapping[str, str] | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    robust: RobustMode = "auto",
    domain_mode: DomainMode = "none",
    on_confounded: ConfoundedMode = "error",
    fit_only_covar_cols: Sequence[str] | None = None,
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
    mean_shrinkage: MeanShrinkageMode = "eb",
    reference_site: str | Mapping[str, str] | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    robust: RobustMode = "auto",
    domain_mode: DomainMode = "none",
    on_confounded: ConfoundedMode = "error",
    fit_only_covar_cols: Sequence[str] | None = None,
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
    mean_shrinkage: MeanShrinkageMode = "eb",
    reference_site: str | Mapping[str, str] | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    robust: RobustMode = "auto",
    domain_mode: DomainMode = "none",
    on_confounded: ConfoundedMode = "error",
    fit_only_covar_cols: Sequence[str] | None = None,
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
        mean_shrinkage=mean_shrinkage,
        reference_site=reference_site,
        heteroscedastic=heteroscedastic,
        scale_ridge_alpha=scale_ridge_alpha,
        robust=robust,
        domain_mode=domain_mode,
        on_confounded=on_confounded,
        fit_only_covar_cols=fit_only_covar_cols,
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
        covar_cols=[*(covar_cols or []), *(fit_only_covar_cols or [])] or None,
        spline_cols=spline_cols,
        nuisance_cols=list(dict.fromkeys(list(nuisance_cols or []) + list(nuisance_spline_cols or [])))
        or None,
        run_classifiers=run_audit_classifiers,
        extra_warnings=harm.fit_warnings_,
        subject_col=subject_col,
        fit_scope="same_rows",
    )
    return (harm_out, audit)
