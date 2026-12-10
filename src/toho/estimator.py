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
    CovariateDesignEncoder,
    fit_covariate_and_site_effects,
    fit_log_scale_effects,
)
from toho.diagnostics import HarmonizationAudit, audit_harmonization
from toho.longitudinal import LMESolverMode, LongitudinalLMEEffects
from toho.quantile import QuantileBarycenterMap
from toho.transport import BuresWassersteinMap, CovShrinkageMode

if TYPE_CHECKING:
    from toho.federated import FederatedFitReport

_EPS = 1e-8
_SCHEMA_VERSION = "0.2.1"
_SUPPORTED_SCHEMA_MAJOR = 0
_MAX_SUPPORTED_SCHEMA_MINOR = 2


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


def _compute_site_skew_excess(resid: np.ndarray, sites: np.ndarray) -> float:
    """Return max across sites of mean_feature(|skewness|) above Gaussian sampling floor sqrt(6/n_s)."""
    uniq_sites = np.unique(sites)
    if len(uniq_sites) == 0 or resid.shape[1] == 0:
        return 0.0
    best = 0.0
    for s in uniq_sites:
        xs = resid[sites == s]
        n_s = int(xs.shape[0])
        if n_s < 4:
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
        Feature columns to harmonize when `X` is a `DataFrame`. When `None`, auto-detects all
        numeric columns excluding `site_col`, `covar_cols`, `spline_cols`, `subject_col`, and
        `random_slope_col`.
    site_col : str, default="site_id"
        Column identifying site / batch membership in DataFrame inputs.
    covar_cols : Sequence[str], optional
        Biological covariates whose effects should be preserved during harmonization. Numeric
        and categorical/boolean columns are detected automatically.
    spline_cols : Sequence[str], optional
        Numeric covariates modeled with cubic B-splines (linear boundary extrapolation) rather
        than linear slopes.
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
    reference_site : str, optional
        Optional canonical training site onto which all other sites are mapped (leaving the
        reference site strictly invariant). When `None`, maps to the Bures-Wasserstein barycenter.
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
    fit_warnings_ : list[str]
        Informational guardrail warning messages recorded during `fit()`.
    is_fitted_ : bool
        True once `fit()` has completed.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        site_col: str = "site_id",
        covar_cols: Sequence[str] | None = None,
        spline_cols: Sequence[str] | None = None,
        subject_col: str | None = None,
        random_slope_col: str | None = None,
        lme_solver: LMESolverMode = "ridge_blup",
        quantile_pre: bool | Literal["auto"] = "auto",
        quantile_auto_min_n: int = 25,
        quantile_auto_min_skew: float = 0.35,
        n_quantiles: int = 101,
        quantile_shrinkage_n0: float = 25.0,
        cov_shrinkage: CovShrinkageMode = "double",
        reference_site: str | None = None,
        n_knots: int = 4,
        ridge_alpha: float = 1e-2,
        barycenter_iter: int = 12,
        heteroscedastic: bool = False,
        scale_ridge_alpha: float = 1.0,
        scale_log_clip: float = 2.0,
        return_features_only: bool = False,
    ) -> None:
        self.feature_cols = feature_cols
        self.site_col = site_col
        self.covar_cols = covar_cols
        self.spline_cols = spline_cols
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
        self.return_features_only = return_features_only

    def _resolve_inputs(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | None,
        covars: pd.DataFrame | np.ndarray | None,
        subjects: Sequence[Any] | np.ndarray | None,
        random_slopes: Sequence[Any] | np.ndarray | None,
        is_fit: bool,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        pd.DataFrame | np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        list[str] | None,
    ]:
        if isinstance(X, pd.DataFrame):
            if is_fit:
                if self.feature_cols is not None:
                    fcols = list(self.feature_cols)
                    missing = [c for c in fcols if c not in X.columns]
                    if missing:
                        raise ValueError(f"Missing feature_cols in DataFrame: {missing}")
                else:
                    excluded = {self.site_col}
                    if self.covar_cols is not None:
                        excluded.update(self.covar_cols)
                    if self.spline_cols is not None:
                        excluded.update(self.spline_cols)
                    if self.subject_col is not None:
                        excluded.add(self.subject_col)
                    if self.random_slope_col is not None:
                        excluded.add(self.random_slope_col)
                    fcols = [
                        str(c)
                        for c in X.columns
                        if str(c) not in excluded and pd.api.types.is_numeric_dtype(X[c].dtype)
                    ]
                    if not fcols:
                        raise ValueError("Could not auto-detect any numeric feature columns in DataFrame.")
            else:
                fcols = list(self.feature_cols_)
                missing = [c for c in fcols if c not in X.columns]
                if missing:
                    raise ValueError(f"Missing feature_cols in DataFrame: {missing}")

            x_arr = X[fcols].to_numpy(dtype=np.float64)
            if sites is not None:
                s_arr = _coerce_id_array(sites, "sites")
                if len(s_arr) != x_arr.shape[0]:
                    raise ValueError(
                        f"Length of sites ({len(s_arr)}) does not match X rows ({x_arr.shape[0]})."
                    )
            else:
                if self.site_col not in X.columns:
                    raise ValueError(f"site_col={self.site_col!r} not found in DataFrame.")
                s_arr = _coerce_id_array(X[self.site_col], f"site_col={self.site_col!r}")

            cov_obj: pd.DataFrame | np.ndarray | None = covars if covars is not None else X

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

            return (x_arr, s_arr, cov_obj, subj_arr, slope_arr, fcols)

        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array; got shape {x_arr.shape}.")
        if sites is None:
            raise ValueError("`sites` must be provided when passing a NumPy array to TohoHarmonizer.")
        s_arr = _coerce_id_array(sites, "sites")
        if len(s_arr) != x_arr.shape[0]:
            raise ValueError(f"Length of sites ({len(s_arr)}) does not match X rows ({x_arr.shape[0]}).")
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
        return (x_arr, s_arr, covars, subj_arr, slope_arr, None)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        *,
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> TohoHarmonizer:
        """Fit biological, longitudinal, quantile, and BW-OT parameters strictly on training data.

        Parameters
        ----------
        X : DataFrame or ndarray of shape (n_samples, n_features)
            Training table or 2D feature array. Must contain finite values and at least one row.
        y : Any, optional
            Ignored; accepted for `scikit-learn` pipeline compatibility.
        sites : Sequence or ndarray, optional
            Site labels when passing a NumPy array (or overriding `site_col` on a DataFrame).
        covars : DataFrame or ndarray, optional
            Biological covariates when passing a NumPy array (or overriding DataFrame columns).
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
            If `X`, covariates, `sites`, `subjects`, or `random_slopes` contain missing/non-finite
            values, missing column names, empty rows, or invalid parameter combinations.
        """
        del y
        x_tr, sites_tr, cov_input, subjs_tr, slopes_tr, fcols = self._resolve_inputs(
            X,
            sites=sites,
            covars=covars,
            subjects=subjects,
            random_slopes=random_slopes,
            is_fit=True,
        )
        if x_tr.shape[0] == 0:
            raise ValueError("Input feature matrix X must contain at least one sample.")
        if not np.all(np.isfinite(x_tr)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")
        if slopes_tr is not None and subjs_tr is None:
            raise ValueError(
                "random_slope_col / random_slopes requires subject_col (or subjects=...) for longitudinal mode."
            )

        self.feature_cols_: list[str] = (
            fcols if fcols is not None else [f"x{j}" for j in range(x_tr.shape[1])]
        )
        self.n_features_in_: int = int(x_tr.shape[1])
        self.fit_warnings_: list[str] = []

        uniq_sites, counts_arr = np.unique(sites_tr, return_counts=True)
        self.site_counts_: dict[str, int] = {
            str(s): int(c) for s, c in zip(uniq_sites, counts_arr, strict=True)
        }
        min_site_n = int(np.min(counts_arr)) if len(counts_arr) > 0 else 0

        # Resolve quantile_pre sample-size regime guardrail (skewness check runs after Stage 1/1b)
        check_auto_skew = False
        if self.quantile_pre == "auto":
            if min_site_n >= int(self.quantile_auto_min_n):
                use_quantile = True
                check_auto_skew = float(self.quantile_auto_min_skew) > 0.0
            else:
                use_quantile = False
                msg = (
                    f"quantile_pre='auto' disabled marginal quantile pre-alignment because "
                    f"min_site_n={min_site_n} < {int(self.quantile_auto_min_n)}; using pure "
                    f"double-shrinkage BW-OT for small-N stability."
                )
                self.fit_warnings_.append(msg)
                warnings.warn(msg, TohoRegimeWarning, stacklevel=2)
        elif isinstance(self.quantile_pre, bool):
            use_quantile = self.quantile_pre
            if use_quantile and min_site_n < int(self.quantile_auto_min_n):
                msg = (
                    f"quantile_pre=True requested with min_site_n={min_site_n} < "
                    f"{int(self.quantile_auto_min_n)}. Consider quantile_pre='auto' or "
                    f"quantile_shrinkage_n0 >= 25.0 to avoid small-N quantile overfitting."
                )
                self.fit_warnings_.append(msg)
                warnings.warn(msg, TohoRegimeWarning, stacklevel=2)
        else:
            raise ValueError(
                f"quantile_pre must be True, False, or 'auto'; got {self.quantile_pre!r}."
            )
        self.quantile_skew_excess_: float = 0.0

        # Stage 1: Biological covariate encoding (+ optional longitudinal LME random intercepts)
        self.covariate_encoder_ = CovariateDesignEncoder(
            covar_cols=self.covar_cols,
            spline_cols=self.spline_cols,
            n_knots=self.n_knots,
        )
        c_tr = self.covariate_encoder_.fit_transform(cov_input)

        self.use_longitudinal_: bool = subjs_tr is not None
        self.lme_: LongitudinalLMEEffects | None = None
        if self.use_longitudinal_:
            assert subjs_tr is not None
            self.long_mu_: np.ndarray | None = np.mean(x_tr, axis=0)
            sd_g = np.std(x_tr, axis=0)
            self.long_sd_: np.ndarray | None = np.where(sd_g > _EPS, sd_g, 1.0)
            z0_tr = (x_tr - self.long_mu_) / self.long_sd_

            self.lme_ = LongitudinalLMEEffects(
                n_passes=2,
                ridge_alpha=self.ridge_alpha,
                solver=self.lme_solver,
            ).fit(z0_tr, sites_tr, subjs_tr, c_tr, slope_tr=slopes_tr)
            self.beta_: np.ndarray | None = (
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
                x_tr, sites_tr, c_tr, ridge_alpha=self.ridge_alpha
            )

        # Stage 1b: Optional heteroscedastic biological log-scale whitening (BW-OT-LS)
        self.heteroscedastic_active_: bool = False
        self.scale_beta_: np.ndarray | None = None
        self.scale_target_intercept_: np.ndarray | None = None
        self.scale_site_offsets_: dict[str, np.ndarray] = {}
        if self.heteroscedastic and c_tr is not None and c_tr.shape[1] > 0:
            if self.reference_site is not None:
                if self.reference_site not in site_intercepts:
                    raise ValueError(
                        f"reference_site={self.reference_site!r} was not found in training sites "
                        f"{sorted(site_intercepts.keys())}."
                    )
                target_int = site_intercepts[self.reference_site].copy()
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
            self.quantile_skew_excess_ = _compute_site_skew_excess(resid_tr, sites_tr)
            use_quantile = self.quantile_skew_excess_ >= float(self.quantile_auto_min_skew)
        self.quantile_active_: bool = use_quantile

        if self.quantile_active_:
            self.quantile_map_: QuantileBarycenterMap | None = QuantileBarycenterMap(
                n_quantiles=self.n_quantiles,
                shrinkage_n0=self.quantile_shrinkage_n0,
                reference_site=self.reference_site,
            ).fit(resid_tr, sites_tr)
            resid_tr = self.quantile_map_.transform(resid_tr, sites_tr)
        else:
            self.quantile_map_ = None

        # Standardize residuals strictly on training set before covariance estimation
        self.resid_mean_: np.ndarray = np.mean(resid_tr, axis=0)
        r_sd = np.std(resid_tr, axis=0)
        self.resid_scale_: np.ndarray = np.where(r_sd > _EPS, r_sd, 1.0)
        z_tr = (resid_tr - self.resid_mean_) / self.resid_scale_

        # Stages 3 & 4: Double-shrinkage covariances, BW barycenter (or reference_site), Monge-Brenier maps
        self.bw_map_: BuresWassersteinMap = BuresWassersteinMap(
            n_iter=self.barycenter_iter,
            cov_shrinkage=self.cov_shrinkage,
            reference_site=self.reference_site,
        ).fit(z_tr, sites_tr)

        self.is_fitted_: bool = True
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return bool(getattr(self, "is_fitted_", False))

    def _check_is_fitted(self) -> None:
        check_is_fitted(self, "is_fitted_")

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

    def transform(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Apply frozen training harmonization maps to `X` with zero test leakage.

        Unseen sites pass through unchanged (until registered via `adapt_unseen_site()`).
        In longitudinal mode, unseen test subjects receive strict zero random effects (`u = 0`).

        Parameters
        ----------
        X : DataFrame or ndarray of shape (n_samples, n_features)
            Table or 2D feature array to harmonize.
        sites, covars, subjects, random_slopes : optional
            Explicit metadata arrays for NumPy inputs (or overrides for DataFrame inputs).

        Returns
        -------
        DataFrame or ndarray
            Harmonized DataFrame (with non-feature columns preserved) unless `X` is a NumPy array
            or `return_features_only=True`, in which case a 2D `float64` NumPy array is returned.
        """
        self._check_is_fitted()
        x_arr, sites_arr, cov_input, subjs_arr, slopes_arr, _ = self._resolve_inputs(
            X,
            sites=sites,
            covars=covars,
            subjects=subjects,
            random_slopes=random_slopes,
            is_fit=False,
        )
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {x_arr.shape[1]}."
            )
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")

        c_arr = self.covariate_encoder_.transform(cov_input)
        if x_arr.shape[0] == 0:
            return self._format_output(X, np.empty((0, self.n_features_in_), dtype=np.float64))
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
        z_harm = self.bw_map_.transform(z, sites_arr)
        resid_harm = z_harm * self.resid_scale_ + self.resid_mean_

        if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
            assert sigma_bio is not None
            resid_harm = resid_harm * sigma_bio + self.scale_target_intercept_[None, :]

        if self.use_longitudinal_:
            assert self.long_mu_ is not None and self.long_sd_ is not None and u_eff is not None
            out_arr = (resid_harm + cov_eff + u_eff) * self.long_sd_ + self.long_mu_
        else:
            out_arr = resid_harm + cov_eff

        return self._format_output(X, out_arr)

    def fit_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        *,
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Fit on `X` and return the harmonized representation."""
        return self.fit(
            X,
            y=y,
            sites=sites,
            covars=covars,
            subjects=subjects,
            random_slopes=random_slopes,
        ).transform(
            X,
            sites=sites,
            covars=covars,
            subjects=subjects,
            random_slopes=random_slopes,
        )

    def inverse_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Exact analytical inverse of `transform()` for all registered sites.

        Inverts biological restoration, optional `BW-OT-LS` log-scale multipliers, Monge-Brenier
        affine pushforwards `A_s^{-1}`, and optional monotone piecewise-linear quantile maps.

        Parameters
        ----------
        X : DataFrame or ndarray of shape (n_samples, n_features)
            Harmonized table or 2D feature array.
        sites, covars, subjects, random_slopes : optional
            Matching metadata arrays for NumPy inputs (or overrides for DataFrame inputs).

        Returns
        -------
        DataFrame or ndarray
            Reconstructed data in the original site-specific measurement space.
        """
        self._check_is_fitted()
        x_harm, sites_arr, cov_input, subjs_arr, slopes_arr, _ = self._resolve_inputs(
            X,
            sites=sites,
            covars=covars,
            subjects=subjects,
            random_slopes=random_slopes,
            is_fit=False,
        )
        if x_harm.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {x_harm.shape[1]}."
            )
        if not np.all(np.isfinite(x_harm)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")
        c_arr = self.covariate_encoder_.transform(cov_input)
        if x_harm.shape[0] == 0:
            return self._format_output(X, np.empty((0, self.n_features_in_), dtype=np.float64))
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

        sigma_bio: np.ndarray | None = None
        if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
            sigma_bio = self._predict_bio_scale(c_arr)
            resid_harm = (resid_harm - self.scale_target_intercept_[None, :]) / sigma_bio

        z_harm = (resid_harm - self.resid_mean_) / self.resid_scale_
        z_rec = self.bw_map_.inverse_transform(z_harm, sites_arr)
        resid_rec = z_rec * self.resid_scale_ + self.resid_mean_

        if self.quantile_active_ and self.quantile_map_ is not None:
            resid_rec = self.quantile_map_.inverse_transform(resid_rec, sites_arr)

        if self.heteroscedastic_active_ and self.scale_target_intercept_ is not None:
            assert sigma_bio is not None
            offset_mat = self._lookup_scale_offsets(
                sites_arr, self.scale_site_offsets_, x_harm.shape[1]
            )
            resid_rec = resid_rec * sigma_bio + offset_mat + self.scale_target_intercept_[None, :]

        if self.use_longitudinal_:
            assert self.long_mu_ is not None and self.long_sd_ is not None and u_eff is not None
            out_arr = (resid_rec + cov_eff + u_eff) * self.long_sd_ + self.long_mu_
        else:
            out_arr = resid_rec + cov_eff

        return self._format_output(X, out_arr)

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
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
        random_slopes: Sequence[Any] | np.ndarray | None = None,
        allow_quantile: bool = True,
        overwrite: bool = False,
        inplace: bool = False,
    ) -> TohoHarmonizer:
        """Calibrate one or more unseen sites onto the frozen barycenter/reference using a small calibration batch.

        Uses frozen biological mean/scale parameters, global Ledoit-Wolf covariance, and target
        barycenter without requiring access to original training sites. Leaves all previously
        fitted sites and the target distribution completely unchanged.

        Parameters
        ----------
        X_cal : DataFrame or ndarray
            Calibration observations from one or more unseen sites.
        site_name : str, optional
            If provided, treats all rows in `X_cal` as belonging to this single site identifier
            (overrides `site_col` / `sites`).
        allow_quantile : bool, default=True
            If True and this harmonizer has an active quantile map, registers shrunk quantile
            knots for any adapted site with `n_cal >= quantile_auto_min_n`.
        overwrite : bool, default=False
            If False, raises `ValueError` if an adapted site is already registered.
        inplace : bool, default=False
            If False (default), returns an adapted deep copy without mutating `self`.
        """
        self._check_is_fitted()
        target = self if inplace else copy.deepcopy(self)

        eff_sites: Sequence[Any] | np.ndarray | None = sites
        if site_name is not None:
            n_rows = len(X_cal)
            eff_sites = np.full(n_rows, str(site_name), dtype=object)

        x_cal, sites_cal, cov_input, subjs_cal, slopes_cal, _ = target._resolve_inputs(
            X_cal,
            sites=eff_sites,
            covars=covars,
            subjects=subjects,
            random_slopes=random_slopes,
            is_fit=False,
        )
        if x_cal.shape[0] == 0:
            raise ValueError("Calibration batch X_cal must contain at least one sample.")
        if x_cal.shape[1] != target.n_features_in_:
            raise ValueError(
                f"Expected {target.n_features_in_} features, got {x_cal.shape[1]}."
            )
        if not np.all(np.isfinite(x_cal)):
            raise ValueError("Calibration feature matrix contains NaN or Inf values.")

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
            target.bw_map_.adapt_site(z_s, s, overwrite=overwrite)
            target.site_counts_[s] = n_s

        return target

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

        cov_meta, cov_arrays = self.covariate_encoder_.to_state()
        bw_meta, bw_arrays = self.bw_map_.to_state()

        arrays: dict[str, np.ndarray] = {
            "resid_mean": self.resid_mean_,
            "resid_scale": self.resid_scale_,
        }
        arrays.update(cov_arrays)
        arrays.update(bw_arrays)

        if self.beta_ is not None:
            arrays["beta"] = self.beta_

        q_meta: dict[str, Any] | None = None
        if self.quantile_active_ and self.quantile_map_ is not None:
            q_meta, q_arrays = self.quantile_map_.to_state()
            arrays.update(q_arrays)

        lme_meta: dict[str, Any] | None = None
        if self.use_longitudinal_ and self.lme_ is not None:
            assert self.long_mu_ is not None and self.long_sd_ is not None
            lme_meta, lme_arrays = self.lme_.to_state()
            arrays.update(lme_arrays)
            arrays["long_mu"] = self.long_mu_
            arrays["long_sd"] = self.long_sd_

        scale_meta: dict[str, Any] | None = None
        if (
            self.heteroscedastic_active_
            and self.scale_beta_ is not None
            and self.scale_target_intercept_ is not None
        ):
            scale_sites = sorted(self.scale_site_offsets_.keys())
            scale_meta = {"site_names": scale_sites}
            arrays["scale_beta"] = self.scale_beta_
            arrays["scale_target_intercept"] = self.scale_target_intercept_
            arrays["scale_site_offsets"] = np.stack(
                [self.scale_site_offsets_[s] for s in scale_sites], axis=0
            )

        meta: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "params": {
                "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
                "site_col": self.site_col,
                "covar_cols": list(self.covar_cols) if self.covar_cols is not None else None,
                "spline_cols": list(self.spline_cols) if self.spline_cols is not None else None,
                "subject_col": self.subject_col,
                "random_slope_col": self.random_slope_col,
                "lme_solver": self.lme_solver,
                "quantile_pre": self.quantile_pre,
                "quantile_auto_min_n": self.quantile_auto_min_n,
                "quantile_auto_min_skew": self.quantile_auto_min_skew,
                "n_quantiles": self.n_quantiles,
                "quantile_shrinkage_n0": self.quantile_shrinkage_n0,
                "cov_shrinkage": self.cov_shrinkage,
                "reference_site": self.reference_site,
                "n_knots": self.n_knots,
                "ridge_alpha": self.ridge_alpha,
                "barycenter_iter": self.barycenter_iter,
                "heteroscedastic": self.heteroscedastic,
                "scale_ridge_alpha": self.scale_ridge_alpha,
                "scale_log_clip": self.scale_log_clip,
                "return_features_only": self.return_features_only,
            },
            "fitted": {
                "feature_cols_": self.feature_cols_,
                "n_features_in_": self.n_features_in_,
                "site_counts_": self.site_counts_,
                "quantile_active_": self.quantile_active_,
                "quantile_skew_excess_": self.quantile_skew_excess_,
                "use_longitudinal_": self.use_longitudinal_,
                "heteroscedastic_active_": self.heteroscedastic_active_,
                "fit_warnings_": self.fit_warnings_,
                "has_beta": self.beta_ is not None,
            },
            "covariate_encoder": cov_meta,
            "bw_map": bw_meta,
            "quantile_map": q_meta,
            "lme": lme_meta,
            "scale_model": scale_meta,
        }
        meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        arrays["__toho_meta_json__"] = meta_bytes

        # Write via binary handle so numpy does not auto-append `.npz` to `.toho` filenames
        with out_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)  # type: ignore[arg-type]
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TohoHarmonizer:
        """Load a serialized `TohoHarmonizer` from `.toho` / `.npz` (pickle-free) or `.joblib`.

        Validates archive integrity and `schema_version` compatibility (`0.1.x`–`0.2.x`).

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
            If the archive is missing metadata or has an unsupported `schema_version`.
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
        params = meta["params"]
        obj = cls(
            feature_cols=params["feature_cols"],
            site_col=params["site_col"],
            covar_cols=params["covar_cols"],
            spline_cols=params["spline_cols"],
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
            return_features_only=bool(params["return_features_only"]),
        )
        fitted = meta["fitted"]
        obj.feature_cols_ = list(fitted["feature_cols_"])
        obj.n_features_in_ = int(fitted["n_features_in_"])
        obj.site_counts_ = {str(k): int(v) for k, v in fitted["site_counts_"].items()}
        obj.quantile_active_ = bool(fitted["quantile_active_"])
        obj.quantile_skew_excess_ = float(fitted.get("quantile_skew_excess_", 0.0))
        obj.use_longitudinal_ = bool(fitted["use_longitudinal_"])
        obj.heteroscedastic_active_ = bool(fitted.get("heteroscedastic_active_", False))
        obj.fit_warnings_ = list(fitted["fit_warnings_"])

        obj.resid_mean_ = np.asarray(arrays["resid_mean"], dtype=np.float64)
        obj.resid_scale_ = np.asarray(arrays["resid_scale"], dtype=np.float64)
        obj.beta_ = np.asarray(arrays["beta"], dtype=np.float64) if fitted["has_beta"] else None

        obj.covariate_encoder_ = CovariateDesignEncoder.from_state(meta["covariate_encoder"], arrays)
        obj.bw_map_ = BuresWassersteinMap.from_state(meta["bw_map"], arrays)

        if meta["quantile_map"] is not None:
            obj.quantile_map_ = QuantileBarycenterMap.from_state(meta["quantile_map"], arrays)
        else:
            obj.quantile_map_ = None

        if meta["lme"] is not None:
            obj.lme_ = LongitudinalLMEEffects.from_state(meta["lme"], arrays)
            obj.long_mu_ = np.asarray(arrays["long_mu"], dtype=np.float64)
            obj.long_sd_ = np.asarray(arrays["long_sd"], dtype=np.float64)
        else:
            obj.lme_ = None
            obj.long_mu_ = None
            obj.long_sd_ = None

        scale_meta = meta.get("scale_model")
        if scale_meta is not None:
            scale_sites = list(scale_meta["site_names"])
            offs = np.asarray(arrays["scale_site_offsets"], dtype=np.float64)
            obj.scale_beta_ = np.asarray(arrays["scale_beta"], dtype=np.float64)
            obj.scale_target_intercept_ = np.asarray(
                arrays["scale_target_intercept"], dtype=np.float64
            )
            obj.scale_site_offsets_ = {s: offs[i] for i, s in enumerate(scale_sites)}
        else:
            obj.scale_beta_ = None
            obj.scale_target_intercept_ = None
            obj.scale_site_offsets_ = {}

        obj.is_fitted_ = True
        return obj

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
        )


# Descriptive alias for callers expecting the method name
BWOTHarmonizer = TohoHarmonizer


@overload
def harmonize_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    *,
    subject_col: str | None = None,
    random_slope_col: str | None = None,
    lme_solver: LMESolverMode = "ridge_blup",
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    return_diagnostics: Literal[False] = False,
    run_audit_classifiers: bool = True,
) -> pd.DataFrame: ...


@overload
def harmonize_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    *,
    subject_col: str | None = None,
    random_slope_col: str | None = None,
    lme_solver: LMESolverMode = "ridge_blup",
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    return_diagnostics: Literal[True],
    run_audit_classifiers: bool = True,
) -> tuple[pd.DataFrame, HarmonizationAudit]: ...


def harmonize_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    *,
    subject_col: str | None = None,
    random_slope_col: str | None = None,
    lme_solver: LMESolverMode = "ridge_blup",
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
    heteroscedastic: bool = False,
    scale_ridge_alpha: float = 1.0,
    return_diagnostics: bool = False,
    run_audit_classifiers: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, HarmonizationAudit]:
    """One-line pooled table harmonization with optional diagnostic audit report.

    Fits a `TohoHarmonizer` on `df` and returns the harmonized `DataFrame` (or a
    `(harmonized_df, HarmonizationAudit)` tuple when `return_diagnostics=True`).

    Parameters
    ----------
    df : DataFrame
        Input tabular dataset containing features, site labels, and optional covariates.
    feature_cols : Sequence[str], optional
        Feature columns to harmonize (`None` auto-detects numeric non-metadata columns).
    site_col : str, default="site_id"
        Column identifying site / batch membership.
    covar_cols, spline_cols : Sequence[str], optional
        Protected biological covariates (linear/categorical and cubic B-spline columns).
    subject_col, random_slope_col : str, optional
        Optional subject ID and time/visit columns enabling Longitudinal `BW-OT`.
    lme_solver : {"ridge_blup", "reml"}, default="ridge_blup"
        Longitudinal mixed-effects solver when `subject_col` is provided.
    quantile_pre : bool or "auto", default="auto"
        Marginal quantile pre-alignment mode.
    quantile_shrinkage_n0 : float, default=25.0
        Empirical-Bayes quantile shrinkage prior sample size.
    cov_shrinkage : {"double", "lw", "none"}, default="double"
        Site covariance regularization mode.
    reference_site : str, optional
        Optional canonical reference site (`None` aligns to Bures-Wasserstein barycenter).
    heteroscedastic : bool, default=False
        Enable `BW-OT-LS` biological log-scale preservation across covariates.
    scale_ridge_alpha : float, default=1.0
        Ridge penalty on biological log-variance slopes when `heteroscedastic=True`.
    return_diagnostics : bool, default=False
        If True, also runs `audit_harmonization()` and returns `(harm_df, audit)`.
    run_audit_classifiers : bool, default=True
        Whether to run OOS LR/RF site classifiers inside `audit_harmonization()`.

    Returns
    -------
    DataFrame or tuple[DataFrame, HarmonizationAudit]
        Harmonized table, or `(harmonized_df, audit)` when `return_diagnostics=True`.
    """
    harm = TohoHarmonizer(
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        subject_col=subject_col,
        random_slope_col=random_slope_col,
        lme_solver=lme_solver,
        quantile_pre=quantile_pre,
        quantile_shrinkage_n0=quantile_shrinkage_n0,
        cov_shrinkage=cov_shrinkage,
        reference_site=reference_site,
        heteroscedastic=heteroscedastic,
        scale_ridge_alpha=scale_ridge_alpha,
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
        run_classifiers=run_audit_classifiers,
        extra_warnings=harm.fit_warnings_,
    )
    return (harm_out, audit)
