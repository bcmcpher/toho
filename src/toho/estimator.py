"""Scikit-learn compatible Transport-Optimal Harmonization Operator (`TohoHarmonizer`) and functional API."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from toho.covariates import CovariateDesignEncoder, fit_covariate_effects
from toho.diagnostics import HarmonizationAudit, audit_harmonization
from toho.longitudinal import LongitudinalLMEEffects
from toho.quantile import QuantileBarycenterMap
from toho.transport import BuresWassersteinMap, CovShrinkageMode

_EPS = 1e-8
_SCHEMA_VERSION = "0.1.1"
_SUPPORTED_SCHEMA_MAJOR = 0
_MAX_SUPPORTED_SCHEMA_MINOR = 1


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


class TohoRegimeWarning(UserWarning):
    """Warning emitted when small-N site counts trigger a harmonization regime guardrail."""


class TohoHarmonizer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Transport-Optimal Harmonization Operator (`toho`) via Regularized Bures-Wasserstein OT.

    Implements a strictly train-fitted, leakage-free 4-stage harmonization pipeline:
      1. Biological covariate residualization (numeric, auto-categorical, cubic B-splines)
         and optional longitudinal subject random intercepts (`subject_col`).
      2. Optional monotone 1D Wasserstein-1 / Empirical-Bayes Shrink-Quantile marginal alignment
         (`quantile_pre="auto"` enables Shrink-Quantile when `min(n_site) >= quantile_auto_min_n`,
         and disables it with a `TohoRegimeWarning` for small-N regimes).
      3. Double-shrinkage per-site covariance estimation (Ledoit-Wolf blended with pooled global
         Ledoit-Wolf covariance by `alpha_s = min(1, n_s / max(2*P, 12))`).
      4. Bures-Wasserstein Fréchet barycenter (or pinned `reference_site`) and exact symmetric
         positive-definite Monge-Brenier optimal transport pushforward `A_s`.

    Accepts either a `pandas.DataFrame` (extracting columns via `feature_cols`, `site_col`,
    `covar_cols`, `spline_cols`, `subject_col`) or a 2D `numpy.ndarray` with explicit
    `sites=...`, `covars=...`, `subjects=...` keyword arguments.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        site_col: str = "site_id",
        covar_cols: Sequence[str] | None = None,
        spline_cols: Sequence[str] | None = None,
        subject_col: str | None = None,
        quantile_pre: bool | Literal["auto"] = "auto",
        quantile_auto_min_n: int = 25,
        n_quantiles: int = 101,
        quantile_shrinkage_n0: float = 25.0,
        cov_shrinkage: CovShrinkageMode = "double",
        reference_site: str | None = None,
        n_knots: int = 4,
        ridge_alpha: float = 1e-2,
        barycenter_iter: int = 12,
        return_features_only: bool = False,
    ) -> None:
        self.feature_cols = feature_cols
        self.site_col = site_col
        self.covar_cols = covar_cols
        self.spline_cols = spline_cols
        self.subject_col = subject_col
        self.quantile_pre = quantile_pre
        self.quantile_auto_min_n = quantile_auto_min_n
        self.n_quantiles = n_quantiles
        self.quantile_shrinkage_n0 = quantile_shrinkage_n0
        self.cov_shrinkage = cov_shrinkage
        self.reference_site = reference_site
        self.n_knots = n_knots
        self.ridge_alpha = ridge_alpha
        self.barycenter_iter = barycenter_iter
        self.return_features_only = return_features_only

    def _resolve_inputs(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | None,
        covars: pd.DataFrame | np.ndarray | None,
        subjects: Sequence[Any] | np.ndarray | None,
        is_fit: bool,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        pd.DataFrame | np.ndarray | None,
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
            return (x_arr, s_arr, cov_obj, subj_arr, fcols)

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
        return (x_arr, s_arr, covars, subj_arr, None)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        *,
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
    ) -> TohoHarmonizer:
        """Fit covariate, optional longitudinal/quantile, and BW-OT maps strictly on training data."""
        del y
        x_tr, sites_tr, cov_input, subjs_tr, fcols = self._resolve_inputs(
            X, sites=sites, covars=covars, subjects=subjects, is_fit=True
        )
        if x_tr.shape[0] == 0:
            raise ValueError("Input feature matrix X must contain at least one sample.")
        if not np.all(np.isfinite(x_tr)):
            raise ValueError("Input feature matrix contains NaN or Inf values.")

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

        # Resolve quantile_pre regime guardrail
        if self.quantile_pre == "auto":
            if min_site_n >= int(self.quantile_auto_min_n):
                use_quantile = True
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
        self.quantile_active_: bool = use_quantile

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
            ).fit(z0_tr, sites_tr, subjs_tr, c_tr)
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
            u_tr_eff = self.lme_.predict_subject_effects(subjs_tr, x_tr.shape[1])
            resid_tr = z0_tr - cov_tr_eff - u_tr_eff
        else:
            self.long_mu_ = None
            self.long_sd_ = None
            resid_tr, self.beta_ = fit_covariate_effects(
                x_tr, sites_tr, c_tr, ridge_alpha=self.ridge_alpha
            )

        # Stage 2: Optional 1D Wasserstein / Empirical-Bayes Shrink-Quantile marginal alignment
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
    ) -> pd.DataFrame | np.ndarray:
        """Apply frozen training harmonization maps to `X` with zero test leakage."""
        self._check_is_fitted()
        x_arr, sites_arr, cov_input, subjs_arr, _ = self._resolve_inputs(
            X, sites=sites, covars=covars, subjects=subjects, is_fit=False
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
                self.lme_.predict_subject_effects(subjs_arr, x_arr.shape[1])
                if subjs_arr is not None
                else np.zeros_like(z0)
            )
            resid = z0 - cov_eff - u_eff
        else:
            u_eff = None
            resid = x_arr - cov_eff

        if self.quantile_active_ and self.quantile_map_ is not None:
            resid = self.quantile_map_.transform(resid, sites_arr)

        z = (resid - self.resid_mean_) / self.resid_scale_
        z_harm = self.bw_map_.transform(z, sites_arr)
        resid_harm = z_harm * self.resid_scale_ + self.resid_mean_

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
    ) -> pd.DataFrame | np.ndarray:
        """Fit on `X` and return the harmonized representation."""
        return self.fit(X, y=y, sites=sites, covars=covars, subjects=subjects).transform(
            X, sites=sites, covars=covars, subjects=subjects
        )

    def inverse_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        sites: Sequence[Any] | np.ndarray | None = None,
        covars: pd.DataFrame | np.ndarray | None = None,
        subjects: Sequence[Any] | np.ndarray | None = None,
    ) -> pd.DataFrame | np.ndarray:
        """Exact analytical inverse of `transform()` for all training sites."""
        self._check_is_fitted()
        x_harm, sites_arr, cov_input, subjs_arr, _ = self._resolve_inputs(
            X, sites=sites, covars=covars, subjects=subjects, is_fit=False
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
                self.lme_.predict_subject_effects(subjs_arr, x_harm.shape[1])
                if subjs_arr is not None
                else np.zeros_like(z0_harm)
            )
            resid_harm = z0_harm - cov_eff - u_eff
        else:
            u_eff = None
            resid_harm = x_harm - cov_eff

        z_harm = (resid_harm - self.resid_mean_) / self.resid_scale_
        z_rec = self.bw_map_.inverse_transform(z_harm, sites_arr)
        resid_rec = z_rec * self.resid_scale_ + self.resid_mean_

        if self.quantile_active_ and self.quantile_map_ is not None:
            resid_rec = self.quantile_map_.inverse_transform(resid_rec, sites_arr)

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

    def save(self, path: str | Path) -> Path:
        """Serialize fitted harmonizer to disk.

        By default saves a pickle-free compressed `.toho` / `.npz` archive containing UTF-8 JSON
        metadata plus float64 NumPy arrays. If `path` ends with `.joblib`, uses `joblib.dump`.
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

        meta: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "params": {
                "feature_cols": list(self.feature_cols) if self.feature_cols is not None else None,
                "site_col": self.site_col,
                "covar_cols": list(self.covar_cols) if self.covar_cols is not None else None,
                "spline_cols": list(self.spline_cols) if self.spline_cols is not None else None,
                "subject_col": self.subject_col,
                "quantile_pre": self.quantile_pre,
                "quantile_auto_min_n": self.quantile_auto_min_n,
                "n_quantiles": self.n_quantiles,
                "quantile_shrinkage_n0": self.quantile_shrinkage_n0,
                "cov_shrinkage": self.cov_shrinkage,
                "reference_site": self.reference_site,
                "n_knots": self.n_knots,
                "ridge_alpha": self.ridge_alpha,
                "barycenter_iter": self.barycenter_iter,
                "return_features_only": self.return_features_only,
            },
            "fitted": {
                "feature_cols_": self.feature_cols_,
                "n_features_in_": self.n_features_in_,
                "site_counts_": self.site_counts_,
                "quantile_active_": self.quantile_active_,
                "use_longitudinal_": self.use_longitudinal_,
                "fit_warnings_": self.fit_warnings_,
                "has_beta": self.beta_ is not None,
            },
            "covariate_encoder": cov_meta,
            "bw_map": bw_meta,
            "quantile_map": q_meta,
            "lme": lme_meta,
        }
        meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        arrays["__toho_meta_json__"] = meta_bytes

        # Write via binary handle so numpy does not auto-append `.npz` to `.toho` filenames
        with out_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)  # type: ignore[arg-type]
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TohoHarmonizer:
        """Load a serialized `TohoHarmonizer` from `.toho` / `.npz` (pickle-free) or `.joblib`."""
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
            quantile_pre=params["quantile_pre"],
            quantile_auto_min_n=int(params["quantile_auto_min_n"]),
            n_quantiles=int(params["n_quantiles"]),
            quantile_shrinkage_n0=float(params["quantile_shrinkage_n0"]),
            cov_shrinkage=params["cov_shrinkage"],
            reference_site=params["reference_site"],
            n_knots=int(params["n_knots"]),
            ridge_alpha=float(params["ridge_alpha"]),
            barycenter_iter=int(params["barycenter_iter"]),
            return_features_only=bool(params["return_features_only"]),
        )
        fitted = meta["fitted"]
        obj.feature_cols_ = list(fitted["feature_cols_"])
        obj.n_features_in_ = int(fitted["n_features_in_"])
        obj.site_counts_ = {str(k): int(v) for k, v in fitted["site_counts_"].items()}
        obj.quantile_active_ = bool(fitted["quantile_active_"])
        obj.use_longitudinal_ = bool(fitted["use_longitudinal_"])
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

        obj.is_fitted_ = True
        return obj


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
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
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
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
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
    quantile_pre: bool | Literal["auto"] = "auto",
    quantile_shrinkage_n0: float = 25.0,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
    return_diagnostics: bool = False,
    run_audit_classifiers: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, HarmonizationAudit]:
    """One-line pooled table harmonization with optional diagnostic audit report."""
    harm = TohoHarmonizer(
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        subject_col=subject_col,
        quantile_pre=quantile_pre,
        quantile_shrinkage_n0=quantile_shrinkage_n0,
        cov_shrinkage=cov_shrinkage,
        reference_site=reference_site,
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
