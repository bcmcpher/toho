"""Biological covariate design encoding, Ridge mean residualization, and Gamma-GLM log-scale fitting.

Provides:
- `CovariateDesignEncoder`: strictly train-fitted encoder handling numeric columns, auto-detected
  categorical/boolean columns (reference-dropped one-hot with unseen categories ignored), cubic
  B-splines with linear boundary extrapolation, and raw 2D NumPy arrays.
- `check_site_confounding()`: test of whether each covariate can be separated from site.
- `fit_covariate_effects()` / `fit_covariate_and_site_effects()`: joint Ridge-OLS estimation of
  unpenalized site fixed intercepts and regularized biological slopes.
- `fit_log_scale_effects()`: vectorized penalized Gamma-GLM Fisher scoring for `BW-OT-LS`
  heteroscedastic biological scale modeling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from sklearn.preprocessing import SplineTransformer

_EPS = 1e-8
_RANK_TOL = 1e-8
_CONFOUNDED_TOL = 1e-7
_WEAK_SEPARATION_FRAC = 0.20  # variance inflation factor of 5

ConfoundedMode = Literal["error", "warn"]


def _is_categorical_series(series: pd.Series) -> bool:
    """Return True when a pandas Series should be treated as categorical rather than numeric."""
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_bool_dtype(dtype):
        return True
    return bool(pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype))


def _eval_bspline_linear_extrap(
    x: np.ndarray,
    knots: np.ndarray,
    degree: int,
    include_bias: bool = False,
) -> np.ndarray:
    """Evaluate a 1D B-spline basis with linear boundary extrapolation matching sklearn SplineTransformer."""
    n_basis = len(knots) - degree - 1
    eye = np.eye(n_basis, dtype=np.float64)
    bspl = BSpline(knots, eye, degree, extrapolate=False)
    bspl_d1 = bspl.derivative(1)

    lo = float(knots[degree])
    hi = float(knots[-degree - 1])
    x_f = np.asarray(x, dtype=np.float64)
    x_clip = np.clip(x_f, lo, hi)
    basis = np.asarray(bspl(x_clip), dtype=np.float64)

    lo_mask = x_f < lo
    if np.any(lo_mask):
        b_lo = np.asarray(bspl(lo), dtype=np.float64)
        d_lo = np.asarray(bspl_d1(lo), dtype=np.float64)
        basis[lo_mask] = b_lo[None, :] + (x_f[lo_mask] - lo)[:, None] * d_lo[None, :]

    hi_mask = x_f > hi
    if np.any(hi_mask):
        b_hi = np.asarray(bspl(hi), dtype=np.float64)
        d_hi = np.asarray(bspl_d1(hi), dtype=np.float64)
        basis[hi_mask] = b_hi[None, :] + (x_f[hi_mask] - hi)[:, None] * d_hi[None, :]

    if not include_bias:
        basis = basis[:, :-1]
    return basis


class CovariateDesignEncoder:
    """Strictly train-fitted design matrix encoder for numeric, categorical, and B-spline covariates.

    Supports both `pandas.DataFrame` inputs (by column name) and raw 2D `numpy.ndarray` inputs,
    standardizing every encoded block strictly using training means and standard deviations with
    pickle-free serialization via `to_state()` / `from_state()`.

    Parameters
    ----------
    covar_cols : Sequence[str], optional
        Biological covariate column names (numeric and categorical/boolean auto-detected at `fit()`).
    spline_cols : Sequence[str], optional
        Numeric covariate columns expanded into cubic B-spline bases with linear boundary
        extrapolation (matching `sklearn.preprocessing.SplineTransformer`).
    n_knots : int, default=4
        Number of knots per B-spline column (clamped to `>= 3`).
    """

    def __init__(
        self,
        covar_cols: Sequence[str] | None = None,
        spline_cols: Sequence[str] | None = None,
        n_knots: int = 4,
    ) -> None:
        self.covar_cols = list(covar_cols) if covar_cols is not None else []
        self.spline_cols = list(spline_cols) if spline_cols is not None else []
        self.n_knots = max(3, int(n_knots))

        # Fitted state
        self.array_mode_: bool = False
        self.numeric_cols_: list[str] = []
        self.numeric_mean_: np.ndarray | None = None
        self.numeric_scale_: np.ndarray | None = None

        self.cat_cols_: list[str] = []
        self.cat_categories_: dict[str, list[str]] = {}
        self.cat_reference_: dict[str, str] = {}
        self.cat_mean_: np.ndarray | None = None
        self.cat_scale_: np.ndarray | None = None

        self.spline_cols_fitted_: list[str] = []
        self.spline_knots_: list[np.ndarray] = []
        self.spline_degree_: int = 3
        self.spline_mean_: np.ndarray | None = None
        self.spline_scale_: np.ndarray | None = None

        self.n_features_out_: int = 0
        self.is_fitted_: bool = False

    def fit(self, data: pd.DataFrame | np.ndarray | None) -> CovariateDesignEncoder:
        """Fit covariate scaling, categorical encodings, and B-spline knots strictly on training data."""
        self.array_mode_ = False
        self.numeric_cols_ = []
        self.numeric_mean_ = None
        self.numeric_scale_ = None
        self.cat_cols_ = []
        self.cat_categories_ = {}
        self.cat_reference_ = {}
        self.cat_mean_ = None
        self.cat_scale_ = None
        self.spline_cols_fitted_ = []
        self.spline_knots_ = []
        self.spline_mean_ = None
        self.spline_scale_ = None
        self.n_features_out_ = 0

        if data is None:
            self.is_fitted_ = True
            return self

        if isinstance(data, np.ndarray):
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2:
                raise ValueError(f"Expected 1D or 2D covariate array; got shape {arr.shape}.")
            if arr.shape[1] == 0:
                self.is_fitted_ = True
                return self
            if not np.all(np.isfinite(arr)):
                raise ValueError("Covariate array contains NaN or Inf values.")
            self.array_mode_ = True
            self.numeric_mean_ = np.mean(arr, axis=0)
            sd = np.std(arr, axis=0)
            self.numeric_scale_ = np.where(sd > _EPS, sd, 1.0)
            self.n_features_out_ = int(arr.shape[1])
            self.is_fitted_ = True
            return self

        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, ndarray, or None for covariates; got {type(data)!r}.")

        missing_cols = list(
            dict.fromkeys(
                [c for c in self.covar_cols if c not in data.columns]
                + [c for c in self.spline_cols if c not in data.columns]
            )
        )
        if missing_cols:
            raise ValueError(f"Missing covariate/spline columns in DataFrame: {missing_cols}")

        sp_set = set(self.spline_cols)
        lin_candidates = [c for c in self.covar_cols if c not in sp_set]
        sp_candidates = list(self.spline_cols)

        for col in lin_candidates:
            if _is_categorical_series(data[col]):
                self.cat_cols_.append(col)
            else:
                self.numeric_cols_.append(col)

        out_dim = 0
        if self.numeric_cols_:
            num_arr = data[self.numeric_cols_].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(num_arr)):
                bad = [
                    c
                    for j, c in enumerate(self.numeric_cols_)
                    if not np.all(np.isfinite(num_arr[:, j]))
                ]
                raise ValueError(f"Numeric covariate columns contain NaN or Inf values: {bad}")
            self.numeric_mean_ = np.mean(num_arr, axis=0)
            sd = np.std(num_arr, axis=0)
            self.numeric_scale_ = np.where(sd > _EPS, sd, 1.0)
            out_dim += int(num_arr.shape[1])

        if self.cat_cols_:
            cat_blocks: list[np.ndarray] = []
            for col in self.cat_cols_:
                if bool(data[col].isna().any()):
                    raise ValueError(
                        f"Categorical covariate column {col!r} contains missing (NaN/None) values."
                    )
                vals = data[col].astype(str).to_numpy()
                uniq = sorted(np.unique(vals).tolist())
                # Drop first category as reference to avoid collinearity with site intercepts
                kept = uniq[1:] if len(uniq) > 1 else []
                self.cat_categories_[col] = kept
                self.cat_reference_[col] = uniq[0]
                for cat_val in kept:
                    cat_blocks.append((vals == cat_val).astype(np.float64)[:, None])
            if cat_blocks:
                cat_mat = np.hstack(cat_blocks)
                self.cat_mean_ = np.mean(cat_mat, axis=0)
                sd = np.std(cat_mat, axis=0)
                self.cat_scale_ = np.where(sd > _EPS, sd, 1.0)
                out_dim += int(cat_mat.shape[1])

        if sp_candidates:
            self.spline_cols_fitted_ = list(sp_candidates)
            sp_raw = data[self.spline_cols_fitted_].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(sp_raw)):
                bad = [
                    c
                    for j, c in enumerate(self.spline_cols_fitted_)
                    if not np.all(np.isfinite(sp_raw[:, j]))
                ]
                raise ValueError(f"Spline covariate columns contain NaN or Inf values: {bad}")
            st = SplineTransformer(
                n_knots=self.n_knots,
                degree=self.spline_degree_,
                include_bias=False,
                extrapolation="linear",
            )
            st.fit(sp_raw)
            self.spline_knots_ = [np.asarray(bs.t, dtype=np.float64) for bs in st.bsplines_]
            sp_blocks = [
                _eval_bspline_linear_extrap(
                    sp_raw[:, j],
                    self.spline_knots_[j],
                    self.spline_degree_,
                    include_bias=False,
                )
                for j in range(len(self.spline_cols_fitted_))
            ]
            sp_mat = np.hstack(sp_blocks)
            self.spline_mean_ = np.mean(sp_mat, axis=0)
            sd = np.std(sp_mat, axis=0)
            self.spline_scale_ = np.where(sd > _EPS, sd, 1.0)
            out_dim += int(sp_mat.shape[1])

        self.n_features_out_ = out_dim
        self.is_fitted_ = True
        return self

    def transform(self, data: pd.DataFrame | np.ndarray | None) -> np.ndarray | None:
        """Transform covariates using strictly train-fitted parameters."""
        if not self.is_fitted_:
            raise RuntimeError("CovariateDesignEncoder must be fitted before transform().")
        if self.n_features_out_ == 0:
            return None
        if data is None:
            raise ValueError("Covariates were provided at fit() time and must also be provided at transform().")

        if self.array_mode_:
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2:
                raise ValueError(f"Expected 1D or 2D covariate array; got shape {arr.shape}.")
            if arr.shape[1] != self.n_features_out_:
                raise ValueError(
                    f"Expected {self.n_features_out_} covariate columns, got {arr.shape[1]}."
                )
            if arr.shape[0] == 0:
                return np.empty((0, self.n_features_out_), dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError("Covariate array contains NaN or Inf values.")
            assert self.numeric_mean_ is not None and self.numeric_scale_ is not None
            return np.asarray((arr - self.numeric_mean_) / self.numeric_scale_, dtype=np.float64)

        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"Expected DataFrame matching fit() schema; got {type(data)!r}.")

        required_cols = list(
            dict.fromkeys(self.numeric_cols_ + self.cat_cols_ + self.spline_cols_fitted_)
        )
        missing_cols = [c for c in required_cols if c not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing covariate/spline columns in DataFrame: {missing_cols}")

        if len(data) == 0:
            return np.empty((0, self.n_features_out_), dtype=np.float64)

        parts: list[np.ndarray] = []

        if self.numeric_cols_:
            assert self.numeric_mean_ is not None and self.numeric_scale_ is not None
            num_arr = data[self.numeric_cols_].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(num_arr)):
                bad = [
                    c
                    for j, c in enumerate(self.numeric_cols_)
                    if not np.all(np.isfinite(num_arr[:, j]))
                ]
                raise ValueError(f"Numeric covariate columns contain NaN or Inf values: {bad}")
            parts.append((num_arr - self.numeric_mean_) / self.numeric_scale_)

        if self.cat_cols_ and self.cat_mean_ is not None and self.cat_scale_ is not None:
            cat_blocks: list[np.ndarray] = []
            for col in self.cat_cols_:
                if bool(data[col].isna().any()):
                    raise ValueError(
                        f"Categorical covariate column {col!r} contains missing (NaN/None) values."
                    )
                vals = data[col].astype(str).to_numpy()
                for cat_val in self.cat_categories_.get(col, []):
                    cat_blocks.append((vals == cat_val).astype(np.float64)[:, None])
            if cat_blocks:
                cat_mat = np.hstack(cat_blocks)
                parts.append((cat_mat - self.cat_mean_) / self.cat_scale_)

        if self.spline_cols_fitted_:
            assert self.spline_mean_ is not None and self.spline_scale_ is not None
            sp_raw = data[self.spline_cols_fitted_].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(sp_raw)):
                bad = [
                    c
                    for j, c in enumerate(self.spline_cols_fitted_)
                    if not np.all(np.isfinite(sp_raw[:, j]))
                ]
                raise ValueError(f"Spline covariate columns contain NaN or Inf values: {bad}")
            sp_blocks = [
                _eval_bspline_linear_extrap(
                    sp_raw[:, j],
                    self.spline_knots_[j],
                    self.spline_degree_,
                    include_bias=False,
                )
                for j in range(len(self.spline_cols_fitted_))
            ]
            sp_mat = np.hstack(sp_blocks)
            parts.append((sp_mat - self.spline_mean_) / self.spline_scale_)

        return np.hstack(parts) if parts else None

    def fit_transform(self, data: pd.DataFrame | np.ndarray | None) -> np.ndarray | None:
        """Fit encoder on training data and return transformed covariate matrix."""
        return self.fit(data).transform(data)

    def output_sources(self) -> list[str]:
        """Return the source covariate of each encoded output column, in output order."""
        if self.array_mode_:
            return [f"covars[:, {j}]" for j in range(self.n_features_out_)]
        out = list(self.numeric_cols_)
        for col in self.cat_cols_:
            out.extend([col] * len(self.cat_categories_.get(col, [])))
        for col, knots in zip(self.spline_cols_fitted_, self.spline_knots_, strict=True):
            out.extend([col] * (len(knots) - self.spline_degree_ - 2))
        return out

    def known_categories(self, col: str) -> set[str] | None:
        """Return the training categories of `col`, or `None` when the reference was not recorded.

        Models saved before the reference category was stored cannot tell it from an unseen one.
        """
        if col not in self.cat_reference_:
            return None
        return {self.cat_reference_[col], *self.cat_categories_.get(col, [])}

    def unseen_category_counts(
        self, data: pd.DataFrame | np.ndarray | None
    ) -> dict[str, dict[str, int]]:
        """Count rows per category that was absent at `fit()`, as `{column: {category: n_rows}}`."""
        out: dict[str, dict[str, int]] = {}
        if not isinstance(data, pd.DataFrame):
            return out
        for col in self.cat_cols_:
            known = self.known_categories(col)
            # transform() reports missing columns itself, and only if the encoder needs them
            if known is None or col not in data.columns:
                continue
            counts = data[col].astype(str).value_counts()
            unseen = {str(k): int(v) for k, v in counts.items() if str(k) not in known}
            if unseen:
                out[col] = dict(sorted(unseen.items()))
        return out

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted encoder into JSON-safe metadata + float64 NumPy arrays."""
        meta: dict[str, Any] = {
            "covar_cols": self.covar_cols,
            "spline_cols": self.spline_cols,
            "n_knots": self.n_knots,
            "array_mode": self.array_mode_,
            "numeric_cols": self.numeric_cols_,
            "cat_cols": self.cat_cols_,
            "cat_categories": self.cat_categories_,
            "cat_reference": self.cat_reference_,
            "spline_cols_fitted": self.spline_cols_fitted_,
            "spline_degree": self.spline_degree_,
            "n_features_out": self.n_features_out_,
            "n_spline_cols": len(self.spline_knots_),
        }
        arrays: dict[str, np.ndarray] = {}
        if self.numeric_mean_ is not None and self.numeric_scale_ is not None:
            arrays["cov_num_mean"] = self.numeric_mean_
            arrays["cov_num_scale"] = self.numeric_scale_
        if self.cat_mean_ is not None and self.cat_scale_ is not None:
            arrays["cov_cat_mean"] = self.cat_mean_
            arrays["cov_cat_scale"] = self.cat_scale_
        if self.spline_mean_ is not None and self.spline_scale_ is not None:
            arrays["cov_sp_mean"] = self.spline_mean_
            arrays["cov_sp_scale"] = self.spline_scale_
        for j, kn in enumerate(self.spline_knots_):
            arrays[f"cov_sp_knots_{j}"] = kn
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> CovariateDesignEncoder:
        """Reconstruct a fitted CovariateDesignEncoder from serialized metadata and arrays."""
        enc = cls(
            covar_cols=meta["covar_cols"],
            spline_cols=meta["spline_cols"],
            n_knots=int(meta["n_knots"]),
        )
        enc.array_mode_ = bool(meta["array_mode"])
        enc.numeric_cols_ = list(meta["numeric_cols"])
        enc.cat_cols_ = list(meta["cat_cols"])
        enc.cat_categories_ = {str(k): list(v) for k, v in meta["cat_categories"].items()}
        enc.cat_reference_ = {str(k): str(v) for k, v in meta.get("cat_reference", {}).items()}
        enc.spline_cols_fitted_ = list(meta["spline_cols_fitted"])
        enc.spline_degree_ = int(meta["spline_degree"])
        enc.n_features_out_ = int(meta["n_features_out"])
        if "cov_num_mean" in arrays:
            enc.numeric_mean_ = np.asarray(arrays["cov_num_mean"], dtype=np.float64)
            enc.numeric_scale_ = np.asarray(arrays["cov_num_scale"], dtype=np.float64)
        if "cov_cat_mean" in arrays:
            enc.cat_mean_ = np.asarray(arrays["cov_cat_mean"], dtype=np.float64)
            enc.cat_scale_ = np.asarray(arrays["cov_cat_scale"], dtype=np.float64)
        if "cov_sp_mean" in arrays:
            enc.spline_mean_ = np.asarray(arrays["cov_sp_mean"], dtype=np.float64)
            enc.spline_scale_ = np.asarray(arrays["cov_sp_scale"], dtype=np.float64)
        n_sp = int(meta["n_spline_cols"])
        enc.spline_knots_ = [
            np.asarray(arrays[f"cov_sp_knots_{j}"], dtype=np.float64) for j in range(n_sp)
        ]
        enc.is_fitted_ = True
        return enc


def _site_separability(
    within: np.ndarray, total: np.ndarray, src: np.ndarray
) -> tuple[list[str], dict[str, float], int]:
    """Return confounded covariates, weakly separable ones with their share, and the rank of `total`."""
    # Complete confounding: a combination of covariates that varies overall but not within site.
    # Combinations matter: a level split across dummies can be lost when no single dummy is.
    eigvals, eigvecs = np.linalg.eigh(0.5 * (total + total.T))
    keep = eigvals > _RANK_TOL * float(eigvals[-1])
    whiten = eigvecs[:, keep] / np.sqrt(eigvals[keep])
    ratios, dirs = np.linalg.eigh(whiten.T @ (0.5 * (within + within.T)) @ whiten)
    lost = np.abs(whiten @ dirs[:, ratios < _CONFOUNDED_TOL])
    confounded: list[str] = []
    if lost.shape[1] > 0:
        loads = np.max(lost / np.max(lost, axis=0, keepdims=True), axis=1)
        confounded = list(dict.fromkeys(src[loads > 1e-4].tolist()))

    # Partial confounding: for each source covariate, the largest factor by which site inflates the
    # variance of any combination of its slopes. The inverse factor is the share of variance that is
    # independent of site. Single columns are not enough: the other columns of a spline basis
    # already explain most of the between-site variation of each one.
    separable = ratios >= _CONFOUNDED_TOL
    slopes = (whiten @ dirs)[:, separable]
    weak: dict[str, float] = {}
    for name in dict.fromkeys(src.tolist()):
        if name in confounded:
            continue
        _, sv, vt = np.linalg.svd(slopes[src == name], full_matrices=False)
        basis = vt[sv > _RANK_TOL * max(float(np.max(sv, initial=0.0)), _EPS)]
        if basis.shape[0] == 0:
            continue
        inflation = float(np.linalg.eigvalsh((basis / ratios[separable]) @ basis.T)[-1])
        if 1.0 / inflation < _WEAK_SEPARATION_FRAC:
            weak[name] = 1.0 / inflation
    return confounded, weak, int(np.sum(keep))


def check_site_confounding(
    within: np.ndarray,
    total: np.ndarray,
    sources: Sequence[str],
    site_within_ss: Mapping[str, np.ndarray],
    *,
    within_dof: int,
    on_confounded: ConfoundedMode = "error",
) -> list[str]:
    """Test whether each covariate can be separated from site, using cross-products only.

    Site intercepts are unpenalized and covariate slopes are ridge-penalized. The site intercepts
    therefore absorb any covariate effect that varies only between sites, and transport removes it.

    All encoded columns of one source covariate (spline basis, category levels) are tested as one
    block, and the block is judged by its least separable combination.

    Parameters
    ----------
    within : ndarray of shape (K, K)
        Cross-products of the encoded covariates after projection on site.
    total : ndarray of shape (K, K)
        Cross-products of the encoded covariates about their overall mean.
    sources : Sequence[str]
        Source covariate of each encoded column.
    site_within_ss : Mapping[str, ndarray]
        Within-site sum of squares of each encoded column, used to name the sites in messages.
    within_dof : int
        Rows minus the rank of the site design. If the covariates have more independent columns, each
        covariate is tested alone, and a message says so.
    on_confounded : {"error", "warn"}, default="error"
        Response to a covariate that is completely confounded with site.

    Returns
    -------
    list[str]
        Warning messages for the caller to emit.

    Raises
    ------
    ValueError
        If a covariate is completely confounded with site and `on_confounded="error"`.
    """
    diag_t = np.diag(total)
    varies = diag_t > _EPS * max(float(np.max(diag_t, initial=0.0)), _EPS)
    if not np.any(varies):
        return []
    src = np.asarray(sources, dtype=object)[varies]
    inv_sd = 1.0 / np.sqrt(diag_t[varies])
    scaling = np.outer(inv_sd, inv_sd)
    t_std = total[np.ix_(varies, varies)] * scaling
    w_std = within[np.ix_(varies, varies)] * scaling

    confounded, weak, rank = _site_separability(w_std, t_std, src)
    messages: list[str] = []
    if rank > within_dof:
        # With more columns than within-site degrees of freedom, some combination always has no
        # within-site variance. The joint test then says nothing about site, so test each covariate.
        confounded, weak = [], {}
        for name in dict.fromkeys(src.tolist()):
            block = np.ix_(src == name, src == name)
            lost, block_weak, block_rank = _site_separability(w_std[block], t_std[block], src[src == name])
            if block_rank > within_dof:
                constant = np.trace(w_std[block]) <= _CONFOUNDED_TOL * np.trace(t_std[block])
                lost, block_weak = [name] if constant else [], {}
            confounded += lost
            weak |= block_weak
        messages.append(
            f"Too few rows to test all covariates together for confounding with site: the covariates "
            f"have {rank} independent encoded columns, and {within_dof} degrees of freedom remain "
            f"within sites. Each covariate was tested alone. The ridge penalty limits the estimated "
            f"effects; use fewer covariates or more rows."
        )

    if confounded:
        is_conf = np.isin(np.asarray(sources, dtype=object), confounded) & varies
        const_sites = [
            s
            for s, ss in site_within_ss.items()
            if np.all(ss[is_conf] <= _CONFOUNDED_TOL * diag_t[is_conf])
        ]
        shown = ", ".join(repr(s) for s in const_sites[:5])
        if len(const_sites) > 5:
            shown += f", and {len(const_sites) - 5} more"
        where = f" They do not vary within sites: {shown}." if const_sites else ""
        msg = (
            f"Covariates {confounded} are completely confounded with site.{where} Their effect "
            f"cannot be separated from the site effect, so harmonization would remove it."
        )
        if on_confounded == "error":
            raise ValueError(
                f"{msg} Remove these covariates or sites, or pass on_confounded='warn' to continue."
            )
        messages.append(msg)
    if weak:
        detail = ", ".join(f"{name!r} ({f:.1%})" for name, f in weak.items())
        messages.append(
            f"Covariates are strongly confounded with site. Lowest share of their variance that is "
            f"independent of site: {detail}. Their estimated effects have high variance."
        )
    return messages


def _huber_location(x: np.ndarray, *, k: float = 1.5, max_iter: int = 8) -> np.ndarray:
    """Compute vectorized per-column Huber M-estimate of location initialized at the median."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[0] == 0:
        return np.zeros(arr.shape[1], dtype=np.float64)
    if arr.shape[0] <= 2:
        return np.asarray(np.mean(arr, axis=0), dtype=np.float64)
    mu = np.median(arr, axis=0)
    mad = np.median(np.abs(arr - mu[None, :]), axis=0)
    sd_fb = np.std(arr, axis=0)
    scale = np.where(mad > _EPS, 1.4826 * mad, np.where(sd_fb > _EPS, sd_fb, 1.0))
    for _ in range(max(1, int(max_iter))):
        r = (arr - mu[None, :]) / scale[None, :]
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), _EPS))
        w_sum = np.maximum(np.sum(w, axis=0), _EPS)
        mu_new = np.sum(w * arr, axis=0) / w_sum
        if float(np.max(np.abs(mu_new - mu))) < 1e-7:
            mu = mu_new
            break
        mu = mu_new
    return np.asarray(mu, dtype=np.float64)


def compute_robust_outlier_stats(
    x: np.ndarray,
    sites: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return `(frac_gt_6mad, max_mad_z)` of site-median-centered robust z-scores on training data."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[0] < 5 or arr.shape[1] == 0:
        return (0.0, 0.0)
    e = np.array(arr, dtype=np.float64, copy=True)
    if sites is not None:
        for s in np.unique(sites):
            m = sites == s
            if int(np.sum(m)) >= 3:
                e[m] -= np.median(e[m], axis=0, keepdims=True)
            else:
                e[m] -= np.median(e, axis=0, keepdims=True)
    else:
        e -= np.median(e, axis=0, keepdims=True)
    med = np.median(e, axis=0, keepdims=True)
    mad = np.median(np.abs(e - med), axis=0)
    sd_fb = np.std(e, axis=0)
    scale = np.where(mad > _EPS, 1.4826 * mad, np.where(sd_fb > _EPS, sd_fb, 1.0))
    rz = np.abs((e - med) / scale[None, :])
    return (float(np.mean(rz > 6.0)), float(np.max(rz)))


def fit_covariate_effects(
    x_tr: np.ndarray,
    sites_tr: np.ndarray,
    c_tr: np.ndarray | None,
    ridge_alpha: float = 1e-2,
    *,
    robust: bool = False,
    huber_k: float = 1.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Estimate biological covariate slopes `beta` jointly with site fixed effects on train data.

    Solves the ridge-regularized joint system `[Site_OH | C] theta = X` where only `C`
    carries the `ridge_alpha` penalty (so site fixed effects are unpenalized), then returns
    `(x_tr - c_tr @ beta, beta)`.
    """
    resid_tr, beta, _ = fit_covariate_and_site_effects(
        x_tr, sites_tr, c_tr, ridge_alpha=ridge_alpha, robust=robust, huber_k=huber_k
    )
    return (resid_tr, beta)


def fit_covariate_and_site_effects(
    x_tr: np.ndarray,
    sites_tr: np.ndarray,
    c_tr: np.ndarray | None,
    ridge_alpha: float = 1e-2,
    *,
    robust: bool = False,
    huber_k: float = 1.5,
    robust_max_iter: int = 12,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray]]:
    """Jointly estimate unpenalized site fixed intercepts `gamma_s` and regularized slopes `beta`.

    Solves `[Site_OH | C] theta = X` with `ridge_alpha * I` applied only to the `C` block so
    site fixed effects are unpenalized while biological covariates remain well-conditioned.
    When `robust=True`, solves the penalized Huber M-estimation objective across all features
    simultaneously via Dutter's majorization-minimization algorithm using a single Cholesky factor.
    """
    uniq_sites = sorted(np.unique(sites_tr).tolist())
    if c_tr is None or c_tr.shape[1] == 0:
        if robust:
            site_means = {
                s: _huber_location(x_tr[sites_tr == s], k=huber_k) for s in uniq_sites
            }
        else:
            site_means = {s: np.mean(x_tr[sites_tr == s], axis=0) for s in uniq_sites}
        return (x_tr.copy(), None, site_means)

    s_oh = np.column_stack([(sites_tr == s).astype(np.float64) for s in uniq_sites])
    design = np.hstack([s_oh, c_tr])
    n_s = s_oh.shape[1]
    n_c = c_tr.shape[1]

    reg = np.zeros((n_s + n_c, n_s + n_c), dtype=np.float64)
    reg[n_s:, n_s:] = float(ridge_alpha) * np.eye(n_c, dtype=np.float64)
    # Tiny numerical ridge on site block only if rank-deficient (e.g., degenerate dummy)
    gram = design.T @ design + reg
    gram[:n_s, :n_s] += 1e-10 * np.eye(n_s, dtype=np.float64)

    if not robust:
        theta = np.linalg.solve(gram, design.T @ x_tr)
    else:
        n_p = x_tr.shape[1]
        theta = np.zeros((n_s + n_c, n_p), dtype=np.float64)
        for i, s in enumerate(uniq_sites):
            m = sites_tr == s
            if np.any(m):
                theta[i] = np.median(x_tr[m], axis=0)
        chol = np.linalg.cholesky(gram)
        k_f = max(float(huber_k), 0.5)
        for _ in range(max(1, int(robust_max_iter))):
            resid = x_tr - design @ theta
            med = np.median(resid, axis=0, keepdims=True)
            mad = np.median(np.abs(resid - med), axis=0, keepdims=True)
            sd_fb = np.std(resid, axis=0, keepdims=True)
            scale = np.where(mad > _EPS, 1.4826 * mad, np.where(sd_fb > _EPS, sd_fb, 1.0))
            psi = np.clip(resid / scale, -k_f, k_f)
            y_pseudo = design @ theta + scale * psi
            rhs = design.T @ y_pseudo
            y_tmp = np.linalg.solve(chol, rhs)
            theta_new = np.linalg.solve(chol.T, y_tmp)
            step = float(np.max(np.abs(theta_new - theta)))
            theta = theta_new
            if step < 1e-6:
                break

    gamma = np.asarray(theta[:n_s, :], dtype=np.float64)
    beta = np.asarray(theta[n_s:, :], dtype=np.float64)
    site_intercepts = {s: gamma[i].copy() for i, s in enumerate(uniq_sites)}
    resid_tr = x_tr - c_tr @ beta
    return (resid_tr, beta, site_intercepts)


def fit_log_scale_effects(
    e_tr: np.ndarray,
    sites_tr: np.ndarray,
    c_tr: np.ndarray | None,
    *,
    ridge_alpha: float = 1.0,
    max_iter: int = 12,
    tol: float = 1e-6,
    log_clip: float = 2.0,
) -> np.ndarray | None:
    """Fit penalized Gamma-GLM biological log-variance slopes jointly with site log-variance intercepts.

    Maximizes the exact penalized normal/Gamma profile log-likelihood for
    `e_{i,p} ~ N(0, exp(alpha_{s_i, p} + c_i^T theta_p))` using vectorized Fisher scoring
    with a single pre-factored constant Hessian across all `P` features simultaneously.

    Parameters
    ----------
    e_tr : ndarray of shape (n_samples, n_features)
        Zero-mean site-centered training residuals (after removing site means and biological mean).
    sites_tr : ndarray of shape (n_samples,)
        Training site identifiers.
    c_tr : ndarray of shape (n_samples, n_covars) or None
        Standardized training biological covariate design matrix.
    ridge_alpha : float, default=1.0
        Ridge regularization strength applied to biological log-variance slopes.
    max_iter : int, default=12
        Maximum damped Fisher scoring iterations.
    tol : float, default=1e-6
        Convergence tolerance on maximum absolute parameter update.
    log_clip : float, default=2.0
        Log-SD clip bound used to guard the linear predictor `eta`.

    Returns
    -------
    ndarray of shape (n_covars, n_features) or None
        Estimated `scale_beta` modeling `log(sigma^2_bio(c))`, so `sigma_bio(c) = exp(0.5 * c @ scale_beta)`.
    """
    if c_tr is None or c_tr.shape[1] == 0:
        return None

    uniq_sites = sorted(np.unique(sites_tr).tolist())
    n_s = len(uniq_sites)
    n_c = c_tr.shape[1]
    n_p = e_tr.shape[1]

    s_oh = np.column_stack([(sites_tr == s).astype(np.float64) for s in uniq_sites])
    design = np.hstack([s_oh, c_tr])

    # Normalize per-feature scale before squaring for numerical invariance across feature units
    feat_sd = np.std(e_tr, axis=0)
    feat_sd = np.where(feat_sd > _EPS, feat_sd, 1.0)
    e_sq = (e_tr / feat_sd[None, :]) ** 2

    # Initialize site log-variance intercepts from per-site empirical variance
    omega = np.zeros((n_s + n_c, n_p), dtype=np.float64)
    for i, s in enumerate(uniq_sites):
        m = sites_tr == s
        v_s = np.mean(e_sq[m], axis=0) if np.any(m) else np.ones(n_p, dtype=np.float64)
        omega[i] = np.log(np.maximum(v_s, 1e-4))

    # Constant Fisher information matrix (D^T D + 2 R), Cholesky-factored once
    reg = np.zeros((n_s + n_c, n_s + n_c), dtype=np.float64)
    reg[:n_s, :n_s] = 1e-6 * np.eye(n_s, dtype=np.float64)
    reg[n_s:, n_s:] = max(float(ridge_alpha), 1e-4) * np.eye(n_c, dtype=np.float64)
    fisher = design.T @ design + 2.0 * reg
    chol = np.linalg.cholesky(fisher)

    eta_lim = max(4.0, 2.0 * float(log_clip) + 2.0)
    for _ in range(max(1, int(max_iter))):
        eta = np.clip(design @ omega, -eta_lim, eta_lim)
        ratio = np.minimum(e_sq * np.exp(-eta), 25.0)
        grad = design.T @ (ratio - 1.0) - 2.0 * (reg @ omega)
        # Solve (L L^T) step = grad
        y_tmp = np.linalg.solve(chol, grad)
        step = np.linalg.solve(chol.T, y_tmp)
        # Damp large Newton steps for guaranteed monotone convergence
        max_step = float(np.max(np.abs(step)))
        if max_step > 1.5:
            step = step * (1.5 / max_step)
        omega = omega + step
        if float(np.max(np.abs(step))) < tol:
            break

    scale_beta = np.asarray(omega[n_s:, :], dtype=np.float64)
    return scale_beta
