"""Federated Bures-Wasserstein optimal transport (`BW-OT`) from per-site summary statistics.

**Experimental.** This module is a proof of concept and not a vetted privacy tool. It has no secure
aggregation and no differential privacy. A deployment with real patient data needs a separate review
by a privacy specialist.

What each site sends
--------------------
The coordinator receives these statistics of each site separately. No table row is sent as such.

- **Schema (DataFrames only):** the number of rows, the column names, the names of the categories, and
  the bounds of each spline covariate. The bounds are rounded outward, or supplied by the user.
- **Round 1:** the sums of the features and of their squares, the covariate means, and the centered
  cross-products `C^T C` and `C^T X`. The coordinator solves the pooled ridge system for the slopes.
  `C` includes the columns of `fit_only_covar_cols`, such as a diagnosis.
- **Quantile exchange (only when `quantile_pre` applies):** a few quantiles of each feature, and the mean
  absolute skewness. Then the sums of the aligned residuals and of their squares.
- **Round 2:** the mean, the covariance and the scatter of the standardized residuals, and the sum of
  their fourth-order norms. The coordinator computes the barycenter and the map of each site.

Limits on small groups
----------------------
- `min_site_n`: a site with fewer rows sends nothing.
- `min_cell_n`: a site refuses to send cross-products if a category, or any other column of the covariate
  design, singles out fewer rows. A site also refuses if one row gives more than 80% of the sum of
  squares of a column about its mean, such as a person far from all others. `min_cell_n` also limits the number of
  quantiles, so that at least this number of rows lies between two of them and outside the first and the
  last.

Remaining risks
---------------
- Repeated fits: the difference between two fits with and without a person gives the data of that person.
- Combinations: `C^T C` gives the number of people in each pair of categories, however small.
  With a diagnosis in `C`, this includes the number of patients of each sex, even if it is one.
  Several statistics together can narrow down the values of a person in a small group.
  The columns are checked one by one, so a combination of columns can still single out a person.
- Round 1 gives the mean features of the people in each category at each site, such as the patients.
- An influential person below the 80% limit: the cross-products still give a rough estimate of the
  features of that person. Two to four people who are far from all others are not detected.
- A site with few rows relative to the number of features: its mean, scatter and cross-products
  constrain the rows strongly.
- A quantile can be the exact value of one person, such as the median of an odd number of rows.
- The limits use the columns as given. A category that the caller has coded as separate numeric columns
  is checked column by column, and its omitted level is not checked.
- The coordinator and the fitted model hold the statistics of every site. `extract_site_harmonizer()`
  gives a model for one site, but pooled values remain in it, and the names of all covariate categories.

Relation to the pooled fit
--------------------------
The estimates are not robust to outliers. The result equals `TohoHarmonizer(robust=False).fit()` to
rounding error if the spline bounds are those of the pooled data and no site had its number of
quantiles limited. The pooled default is `robust="auto"`, which differs on data with outliers.
"""

from __future__ import annotations

import copy
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import SplineTransformer

from toho._warnings import warn_user
from toho.covariates import (
    ConfoundedMode,
    CovariateDesignEncoder,
    _eval_bspline_linear_extrap,
    _is_categorical_series,
    check_site_confounding,
)
from toho.quantile import (
    QuantileBarycenterMap,
    _enforce_strictly_increasing,
    max_skew_excess,
    mean_abs_skewness,
    resolve_quantile_rule,
    skipped_sites_message,
)
from toho.transport import (
    _MIN_WITHIN_DF,
    MEAN_SHRINKAGE_OFF_MESSAGE,
    BuresWassersteinMap,
    CovShrinkageMode,
    MeanShrinkageMode,
    _monge_brenier_pair,
    blas_thread_limit,
    compute_bures_wasserstein_barycenter,
    estimate_between_site_variance,
    shrink_site_mean,
    small_site_message,
    stabilize_pooled_cov,
)

if TYPE_CHECKING:
    from toho.estimator import TohoHarmonizer

_EPS = 1e-8

# Largest part of the sum of squares of a covariate column that one row may give. At 80%, the features of
# this person can be estimated with a standard error of 0.5 SD. The site mean alone has an error of 1 SD.
_MAX_DOMINANCE = 0.8


def _serialize_stats_npz(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    """Serialize metadata JSON and float64 arrays into a pickle-free compressed `.npz` byte buffer."""
    payload = dict(arrays)
    payload["__toho_fed_meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, **payload)  # type: ignore[arg-type]
    return buf.getvalue()


def _deserialize_stats_npz(raw: bytes | str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Deserialize a pickle-free `.npz` stats payload from bytes or file path."""
    source: io.BytesIO | Path = io.BytesIO(raw) if isinstance(raw, bytes) else Path(raw)
    with np.load(source, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}
    if "__toho_fed_meta__" not in arrays:
        raise ValueError("Invalid federated stats archive: missing __toho_fed_meta__.")
    meta = json.loads(bytes(arrays.pop("__toho_fed_meta__").tolist()).decode("utf-8"))
    return (meta, arrays)


def _check_min_site_n(site_id: str, n_samples: int, min_site_n: int) -> None:
    """Raise an error if a site has fewer rows than `min_site_n`."""
    if n_samples < int(min_site_n):
        raise ValueError(
            f"Privacy disclosure guardrail triggered for site {site_id!r}: "
            f"n_samples={n_samples} < min_site_n={int(min_site_n)}."
        )


def _small_cell_error(site_id: str, what: str, n_rows: int, min_cell_n: int) -> ValueError:
    """Build the error for a covariate that singles out a few rows. It is for the site itself only."""
    return ValueError(
        f"Privacy disclosure guardrail triggered for site {site_id!r}: {what} singles out {n_rows} "
        f"row(s) < min_cell_n={min_cell_n}, so the cross-products would expose them. Merge rare "
        f"categories, or remove these rows or this covariate. For a spline covariate, use only covar_cols "
        f"instead, or give narrower spline_bounds that leave several rows outside at each end."
    )


def _check_category_counts(site_id: str, col: str, values: pd.Series, min_cell_n: int) -> None:
    """Raise an error if a category of `col` has fewer rows than `min_cell_n`."""
    counts = values.value_counts()
    counts = counts[counts > 0]
    # A single category has the same cross-products as the site itself
    if len(counts) > 1 and int(counts.min()) < min_cell_n:
        what = f"category {counts.idxmin()!r} of covariate {col!r}"
        raise _small_cell_error(site_id, what, int(counts.min()), min_cell_n)


def _check_design_cells(
    site_id: str, c_arr: np.ndarray, sources: Sequence[str] | None, min_cell_n: int
) -> None:
    """Raise an error if a column of the covariate design singles out fewer rows than `min_cell_n`.

    A column does that if all other rows share one value. The centered cross-product with the features
    then contains only those rows. An example is the end segment of a spline that holds one old person.
    A column in which all values differ has no common value and passes this test. A second test refuses a
    column if one row gives nearly all of its sum of squares, such as a person far from all others.
    The columns of one source also give `1 - sum`, which is the omitted category or spline column.
    """
    names = list(sources) if sources is not None else [f"column {j}" for j in range(c_arr.shape[1])]
    if len(names) != c_arr.shape[1]:
        raise ValueError(f"sources has {len(names)} entries for {c_arr.shape[1]} covariate columns.")
    for name in dict.fromkeys(names):
        block = c_arr[:, [k == name for k in names]]
        for col in [*block.T, 1.0 - np.sum(block, axis=1)]:
            scale = float(np.max(np.abs(col - col[0])))
            if scale <= 1e-12 * max(1.0, float(np.max(np.abs(col)))):
                continue
            # Rounding error of the spline basis must not make equal values differ
            counts = np.unique(np.round((col - col[0]) / scale, 9), return_counts=True)[1]
            n_common = int(np.max(counts))
            n_other = len(col) - n_common
            if n_common > 1 and n_other < min_cell_n:
                raise _small_cell_error(site_id, f"covariate {name!r}", n_other, min_cell_n)
            squares = ((col - np.mean(col)) / scale) ** 2
            if min_cell_n > 1 and np.max(squares) > _MAX_DOMINANCE * np.sum(squares):
                raise _small_cell_error(site_id, f"covariate {name!r}", 1, min_cell_n)


def _round_outward(low: float, high: float) -> tuple[float, float]:
    """Round bounds outward to a multiple of 1, 2 or 5 times a power of 10, at least 10% of the range."""
    span = high - low
    raw = (span if span > 0.0 else max(abs(low), 1.0)) / 10.0
    power = 10.0 ** np.floor(np.log10(raw))
    step = next(m * power for m in (1.0, 2.0, 5.0, 10.0) if m * power >= raw * (1.0 - 1e-9))
    lo, hi = float(np.floor(low / step) * step), float(np.ceil(high / step) * step)
    # Rounding error of the multiple must not put a bound inside the data
    lo, hi = min(lo, low), max(hi, high)
    return (lo, hi if hi > lo else lo + float(step))


def _quantile_probs(n_rows: int, n_quantiles: int, min_cell_n: int) -> np.ndarray:
    """Return the probabilities of the quantiles that a site may send, or none for a small site.

    At least `min_cell_n` rows lie between two quantiles, below the first and above the last one.
    `np.quantile` puts probability `p` at the rank `p * (n_rows - 1)`, counted from 0.
    """
    full = np.linspace(0.01, 0.99, max(5, int(n_quantiles)), dtype=np.float64)
    if min_cell_n <= 0:
        return full
    if n_rows < 4 * min_cell_n:
        return np.empty(0, dtype=np.float64)
    # The first quantile lies halfway between two rows, with `min_cell_n` rows below it
    tail = max(0.01, (min_cell_n - 0.5) / (n_rows - 1.0))
    n_probs = 1 + int(np.floor((1.0 - 2.0 * tail) * (n_rows - 1.0) / min_cell_n + 1e-9))
    if tail == 0.01 and n_probs >= len(full):
        return full
    return np.linspace(tail, 1.0 - tail, min(n_probs, len(full)), dtype=np.float64)


def _expand_knots(knots: np.ndarray, probs: np.ndarray, n_quantiles: int) -> np.ndarray:
    """Interpolate the quantiles of a site to the full grid, linearly in the normal score.

    The end segments extend into the tails. This is exact for a normal distribution.
    """
    full = np.linspace(0.01, 0.99, max(5, int(n_quantiles)), dtype=np.float64)
    if np.array_equal(probs, full):
        return np.array(knots, dtype=np.float64)
    x, x_site = ndtri(full), ndtri(probs)
    seg = np.clip(np.searchsorted(x_site, x) - 1, 0, len(x_site) - 2)
    frac = ((x - x_site[seg]) / (x_site[seg + 1] - x_site[seg]))[:, None]
    expanded = np.asarray(knots[seg] + frac * (knots[seg + 1] - knots[seg]), dtype=np.float64)
    return _enforce_strictly_increasing(expanded)


def _pooled_ledoit_wolf_cov(n_rows: int, scatter: np.ndarray, sum_norm4: float) -> np.ndarray:
    """Reconstruct the `sklearn.covariance.LedoitWolf` covariance of centered rows from their sums.

    Matches `LedoitWolf().fit(rows).covariance_` to ~1e-15 for rows with mean zero, using only
    `(n, Z^T Z, sum_i ||z_i||_2^4)`.
    """
    p = int(scatter.shape[0])
    n_f = float(n_rows)
    emp_cov = scatter / n_f
    emp_cov = 0.5 * (emp_cov + emp_cov.T)

    mu_trace = float(np.trace(emp_cov)) / float(p)
    delta = float(np.sum((emp_cov - mu_trace * np.eye(p, dtype=np.float64)) ** 2)) / float(p)
    if delta <= 0.0:
        return np.asarray(emp_cov, dtype=np.float64)

    beta_num = (sum_norm4 / n_f - float(np.sum(emp_cov**2))) / (float(p) * n_f)
    shrinkage = min(max(beta_num, 0.0), delta) / delta
    cov = (1.0 - shrinkage) * emp_cov + shrinkage * mu_trace * np.eye(p, dtype=np.float64)
    return np.asarray(0.5 * (cov + cov.T), dtype=np.float64)


@dataclass(frozen=True)
class SiteSchemaStats:
    """Covariate schema of one site: column types, category names and spline bounds."""

    site_id: str
    n_samples: int
    feature_cols: list[str]
    numeric_cols: list[str]
    cat_cols: list[str]
    cat_values: dict[str, list[str]]
    spline_cols: list[str]
    spline_min: np.ndarray | None = None
    spline_max: np.ndarray | None = None

    def to_bytes(self) -> bytes:
        """Serialize schema stats to pickle-free compressed `.npz` bytes."""
        meta = {
            "kind": "SiteSchemaStats",
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "feature_cols": self.feature_cols,
            "numeric_cols": self.numeric_cols,
            "cat_cols": self.cat_cols,
            "cat_values": self.cat_values,
            "spline_cols": self.spline_cols,
        }
        arrays: dict[str, np.ndarray] = {}
        if self.spline_min is not None and self.spline_max is not None:
            arrays["spline_min"] = self.spline_min
            arrays["spline_max"] = self.spline_max
        return _serialize_stats_npz(meta, arrays)

    def save(self, path: str | Path) -> Path:
        """Write schema stats to a pickle-free `.npz` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    @classmethod
    def load(cls, source: bytes | str | Path) -> SiteSchemaStats:
        """Load `SiteSchemaStats` from bytes or a `.npz` file."""
        meta, arrays = _deserialize_stats_npz(source)
        return cls(
            site_id=str(meta["site_id"]),
            n_samples=int(meta["n_samples"]),
            feature_cols=list(meta["feature_cols"]),
            numeric_cols=list(meta["numeric_cols"]),
            cat_cols=list(meta["cat_cols"]),
            cat_values={str(k): list(v) for k, v in meta["cat_values"].items()},
            spline_cols=list(meta["spline_cols"]),
            spline_min=np.asarray(arrays["spline_min"], dtype=np.float64) if "spline_min" in arrays else None,
            spline_max=np.asarray(arrays["spline_max"], dtype=np.float64) if "spline_max" in arrays else None,
        )


@dataclass(frozen=True)
class SiteRound1Stats:
    """Round-1 aggregate covariate and feature cross-product sufficient statistics for one site."""

    site_id: str
    n_samples: int
    sum_x: np.ndarray
    sum_x2: np.ndarray
    # Cross-products are centered on the site mean. Uncentered ones lose all precision when the mean
    # of a covariate is large relative to its spread.
    mean_c: np.ndarray | None = None
    ctc_centered: np.ndarray | None = None
    ctx_centered: np.ndarray | None = None

    def to_bytes(self) -> bytes:
        """Serialize Round-1 sufficient statistics to pickle-free compressed `.npz` bytes."""
        meta = {
            "kind": "SiteRound1Stats",
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "has_covars": self.mean_c is not None,
        }
        arrays: dict[str, np.ndarray] = {
            "sum_x": self.sum_x,
            "sum_x2": self.sum_x2,
        }
        if (
            self.mean_c is not None
            and self.ctc_centered is not None
            and self.ctx_centered is not None
        ):
            arrays["mean_c"] = self.mean_c
            arrays["ctc_centered"] = self.ctc_centered
            arrays["ctx_centered"] = self.ctx_centered
        return _serialize_stats_npz(meta, arrays)

    def save(self, path: str | Path) -> Path:
        """Write Round-1 statistics to a pickle-free `.npz` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    @classmethod
    def load(cls, source: bytes | str | Path) -> SiteRound1Stats:
        """Load `SiteRound1Stats` from bytes or a `.npz` file."""
        meta, arrays = _deserialize_stats_npz(source)
        has_c = bool(meta["has_covars"])
        return cls(
            site_id=str(meta["site_id"]),
            n_samples=int(meta["n_samples"]),
            sum_x=np.asarray(arrays["sum_x"], dtype=np.float64),
            sum_x2=np.asarray(arrays["sum_x2"], dtype=np.float64),
            mean_c=np.asarray(arrays["mean_c"], dtype=np.float64) if has_c else None,
            ctc_centered=np.asarray(arrays["ctc_centered"], dtype=np.float64) if has_c else None,
            ctx_centered=np.asarray(arrays["ctx_centered"], dtype=np.float64) if has_c else None,
        )


@dataclass(frozen=True)
class Round1Aggregate:
    """Coordinator broadcast at the end of Round 1 containing exact pooled covariate parameters."""

    beta: np.ndarray | None
    site_intercepts: dict[str, np.ndarray]
    resid_mean: np.ndarray
    resid_scale: np.ndarray
    cov_mean: np.ndarray | None
    cov_scale: np.ndarray | None
    site_counts: dict[str, int]


@dataclass(frozen=True)
class SiteQuantileStats:
    """Quantiles of each feature and the mean absolute skewness of one site.

    `probs` holds the probabilities of the rows of `knots`. Both are empty if the site is too small.
    """

    site_id: str
    n_samples: int
    knots: np.ndarray
    mean_abs_skew: float
    probs: np.ndarray

    def to_bytes(self) -> bytes:
        """Serialize site quantile knots to pickle-free compressed `.npz` bytes."""
        meta = {
            "kind": "SiteQuantileStats",
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "mean_abs_skew": self.mean_abs_skew,
        }
        return _serialize_stats_npz(meta, {"knots": self.knots, "probs": self.probs})

    def save(self, path: str | Path) -> Path:
        """Write site quantile stats to a pickle-free `.npz` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    @classmethod
    def load(cls, source: bytes | str | Path) -> SiteQuantileStats:
        """Load `SiteQuantileStats` from bytes or a `.npz` file."""
        meta, arrays = _deserialize_stats_npz(source)
        return cls(
            site_id=str(meta["site_id"]),
            n_samples=int(meta["n_samples"]),
            knots=np.asarray(arrays["knots"], dtype=np.float64),
            mean_abs_skew=float(meta["mean_abs_skew"]),
            probs=np.asarray(arrays["probs"], dtype=np.float64),
        )


@dataclass(frozen=True)
class SiteRound2Stats:
    """Round-2 local & global Ledoit-Wolf covariance sufficient statistics for one site."""

    site_id: str
    n_samples: int
    mu_z: np.ndarray
    cov_lw: np.ndarray | None
    cov_emp: np.ndarray | None
    # Sums about the site mean, so the pooled covariance does not contain the site offsets
    scatter: np.ndarray
    sum_norm4_centered: float

    def to_bytes(self) -> bytes:
        """Serialize Round-2 covariance sufficient statistics to pickle-free `.npz` bytes."""
        meta = {
            "kind": "SiteRound2Stats",
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "sum_norm4_centered": self.sum_norm4_centered,
            "has_cov_lw": self.cov_lw is not None,
            "has_cov_emp": self.cov_emp is not None,
        }
        arrays: dict[str, np.ndarray] = {
            "mu_z": self.mu_z,
            "scatter": self.scatter,
        }
        if self.cov_lw is not None:
            arrays["cov_lw"] = self.cov_lw
        if self.cov_emp is not None:
            arrays["cov_emp"] = self.cov_emp
        return _serialize_stats_npz(meta, arrays)

    def save(self, path: str | Path) -> Path:
        """Write Round-2 statistics to a pickle-free `.npz` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    @classmethod
    def load(cls, source: bytes | str | Path) -> SiteRound2Stats:
        """Load `SiteRound2Stats` from bytes or a `.npz` file."""
        meta, arrays = _deserialize_stats_npz(source)
        return cls(
            site_id=str(meta["site_id"]),
            n_samples=int(meta["n_samples"]),
            mu_z=np.asarray(arrays["mu_z"], dtype=np.float64),
            cov_lw=np.asarray(arrays["cov_lw"], dtype=np.float64) if meta["has_cov_lw"] else None,
            cov_emp=np.asarray(arrays["cov_emp"], dtype=np.float64) if meta["has_cov_emp"] else None,
            scatter=np.asarray(arrays["scatter"], dtype=np.float64),
            sum_norm4_centered=float(meta["sum_norm4_centered"]),
        )


@dataclass(frozen=True)
class FederatedFitReport:
    """Audit metadata returned alongside a federated `TohoHarmonizer` fit."""

    n_sites: int
    n_samples_total: int
    n_features: int
    n_rounds: int
    quantile_active: bool
    min_site_n_guardrail: int
    total_payload_bytes: int
    per_site_payload_bytes: dict[str, int] = field(default_factory=dict)
    min_cell_n_guardrail: int = 0
    # The federated estimates are never robust to outliers, unlike the pooled default
    robust: bool = False

    def summary(self) -> str:
        """Format a concise human-readable summary of federated communication cost."""
        kb = self.total_payload_bytes / 1024.0
        return (
            f"toho Federated Fit Report (sites={self.n_sites}, N={self.n_samples_total}, "
            f"P={self.n_features}, rounds={self.n_rounds}, quantile_active={self.quantile_active}, "
            f"robust={self.robust}, min_site_n={self.min_site_n_guardrail}, "
            f"min_cell_n={self.min_cell_n_guardrail}, payload={kb:.1f} KB total)"
        )


def _check_spline_bounds(
    spline_bounds: Mapping[str, tuple[float, float]] | None, spline_cols: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Validate the spline bounds that the caller supplied."""
    out: dict[str, tuple[float, float]] = {}
    for col, (low, high) in (spline_bounds or {}).items():
        if col not in spline_cols:
            raise ValueError(f"spline_bounds has an entry for {col!r}, which is not in spline_cols.")
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError(f"spline_bounds[{col!r}] must be finite with low < high; got {(low, high)}.")
        out[col] = (float(low), float(high))
    return out


def compute_site_schema_stats(
    site_id: str,
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    min_site_n: int = 5,
    min_cell_n: int = 5,
    spline_bounds: Mapping[str, tuple[float, float]] | None = None,
) -> SiteSchemaStats:
    """Compute local covariate schema summary (column types, categories, spline bounds) for one site.

    Parameters
    ----------
    site_id : str
        Unique site identifier.
    df : DataFrame
        Site-local training table.
    feature_cols, site_col, covar_cols, spline_cols : optional
        Column specifications matching `TohoHarmonizer`.
    min_site_n : int, default=5
        Smallest number of rows of a site that sends anything.
    min_cell_n : int, default=5
        Smallest number of rows of a category. A rarer category raises an error, which names it.
    spline_bounds : mapping of str to (float, float), optional
        Lower and upper bound of spline covariates, which all sites must agree on. The minimum and
        maximum of the site, rounded outward, are used for a covariate without an entry.

    Returns
    -------
    SiteSchemaStats
        Column types, category names and spline bounds.
    """
    n_s = len(df)
    _check_min_site_n(site_id, n_s, min_site_n)

    cov_list = list(covar_cols) if covar_cols is not None else []
    sp_list = list(spline_cols) if spline_cols is not None else []
    missing_cov = list(
        dict.fromkeys([c for c in cov_list if c not in df.columns] + [c for c in sp_list if c not in df.columns])
    )
    if missing_cov:
        raise ValueError(f"Site {site_id!r} missing covariate/spline columns: {missing_cov}")

    if feature_cols is not None:
        fcols = list(feature_cols)
        missing_f = [c for c in fcols if c not in df.columns]
        if missing_f:
            raise ValueError(f"Site {site_id!r} missing feature_cols: {missing_f}")
    else:
        raise ValueError("feature_cols is required when a site table is a DataFrame.")

    sp_set = set(sp_list)
    numeric_cols: list[str] = []
    cat_cols: list[str] = []
    cat_values: dict[str, list[str]] = {}
    for col in [c for c in cov_list if c not in sp_set]:
        if _is_categorical_series(df[col]):
            if bool(df[col].isna().any()):
                raise ValueError(
                    f"Site {site_id!r} categorical covariate {col!r} contains missing values."
                )
            _check_category_counts(site_id, col, df[col].astype(str), min_cell_n)
            cat_cols.append(col)
            cat_values[col] = sorted(df[col].astype(str).unique().tolist())
        else:
            vals = df[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Site {site_id!r} numeric covariate {col!r} contains NaN/Inf.")
            numeric_cols.append(col)

    given = _check_spline_bounds(spline_bounds, sp_list)
    sp_min: np.ndarray | None = None
    sp_max: np.ndarray | None = None
    if sp_list:
        sp_arr = df[sp_list].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(sp_arr)):
            raise ValueError(f"Site {site_id!r} spline covariates contain NaN/Inf.")
        bounds = [
            given[c] if c in given else _round_outward(float(np.min(v)), float(np.max(v)))
            for c, v in zip(sp_list, sp_arr.T, strict=True)
        ]
        sp_min, sp_max = (np.array(side, dtype=np.float64) for side in zip(*bounds, strict=True))

    return SiteSchemaStats(
        site_id=str(site_id),
        n_samples=n_s,
        feature_cols=fcols,
        numeric_cols=numeric_cols,
        cat_cols=cat_cols,
        cat_values=cat_values,
        spline_cols=sp_list,
        spline_min=sp_min,
        spline_max=sp_max,
    )


def _check_column_types(schema_stats: Sequence[SiteSchemaStats]) -> None:
    """Raise an error if the sites do not have the same covariates, each with the same type."""
    first = schema_stats[0]
    for st in schema_stats[1:]:
        for kind, cols, ref in (
            ("numeric", st.numeric_cols, first.numeric_cols),
            ("categorical", st.cat_cols, first.cat_cols),
            ("spline", st.spline_cols, first.spline_cols),
        ):
            differ = sorted(set(cols) ^ set(ref))
            if differ:
                raise ValueError(
                    f"Covariates {differ} are {kind} at only one of the sites {first.site_id!r} and "
                    f"{st.site_id!r}. Use the same columns and the same coding at all sites, such as text "
                    f"labels for categories."
                )


def build_shared_covariate_template(
    schema_stats: Sequence[SiteSchemaStats],
    *,
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    n_knots: int = 4,
) -> tuple[list[str], CovariateDesignEncoder]:
    """Assemble a shared unstandardized `CovariateDesignEncoder` template from site schema stats.

    Establishes identical column order, global reference-dropped categorical vocabularies, and
    B-spline knot vectors from the widest bounds, for all sites.
    """
    if not schema_stats:
        raise ValueError("At least one SiteSchemaStats entry is required.")
    fcols = list(schema_stats[0].feature_cols)
    for st in schema_stats[1:]:
        if st.feature_cols != fcols:
            raise ValueError(
                f"Feature column mismatch between sites: {schema_stats[0].site_id!r} vs {st.site_id!r}."
            )
    _check_column_types(schema_stats)

    enc = CovariateDesignEncoder(
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        n_knots=n_knots,
    )
    enc.array_mode_ = False
    enc.numeric_cols_ = list(schema_stats[0].numeric_cols)
    enc.cat_cols_ = list(schema_stats[0].cat_cols)
    enc.spline_cols_fitted_ = list(schema_stats[0].spline_cols)

    out_dim = len(enc.numeric_cols_)
    if enc.numeric_cols_:
        enc.numeric_mean_ = np.zeros(len(enc.numeric_cols_), dtype=np.float64)
        enc.numeric_scale_ = np.ones(len(enc.numeric_cols_), dtype=np.float64)

    n_cat_cols = 0
    for col in enc.cat_cols_:
        all_vals = sorted({v for st in schema_stats for v in st.cat_values.get(col, [])})
        kept = all_vals[1:] if len(all_vals) > 1 else []
        enc.cat_categories_[col] = kept
        if all_vals:
            enc.cat_reference_[col] = all_vals[0]
        n_cat_cols += len(kept)
    if n_cat_cols > 0:
        enc.cat_mean_ = np.zeros(n_cat_cols, dtype=np.float64)
        enc.cat_scale_ = np.ones(n_cat_cols, dtype=np.float64)
        out_dim += n_cat_cols

    if enc.spline_cols_fitted_:
        mins = np.min(np.vstack([st.spline_min for st in schema_stats if st.spline_min is not None]), axis=0)
        maxs = np.max(np.vstack([st.spline_max for st in schema_stats if st.spline_max is not None]), axis=0)
        bounds_arr = np.vstack([mins, maxs])
        st_fit = SplineTransformer(
            n_knots=enc.n_knots,
            degree=enc.spline_degree_,
            include_bias=False,
            extrapolation="linear",
        ).fit(bounds_arr)
        enc.spline_knots_ = [np.asarray(bs.t, dtype=np.float64) for bs in st_fit.bsplines_]
        n_sp_out = sum(
            _eval_bspline_linear_extrap(bounds_arr[:, j], enc.spline_knots_[j], enc.spline_degree_).shape[1]
            for j in range(len(enc.spline_cols_fitted_))
        )
        enc.spline_mean_ = np.zeros(n_sp_out, dtype=np.float64)
        enc.spline_scale_ = np.ones(n_sp_out, dtype=np.float64)
        out_dim += n_sp_out

    enc.n_features_out_ = out_dim
    enc.is_fitted_ = True
    return (fcols, enc)


def _finalize_encoder_scaling(
    template: CovariateDesignEncoder,
    cov_mean: np.ndarray | None,
    cov_scale: np.ndarray | None,
) -> CovariateDesignEncoder:
    """Populate exact pooled `(mean, scale)` blocks onto a fitted `CovariateDesignEncoder`."""
    enc = copy.deepcopy(template)
    if cov_mean is None or cov_scale is None or enc.n_features_out_ == 0:
        return enc
    if enc.array_mode_:
        enc.numeric_mean_ = cov_mean.copy()
        enc.numeric_scale_ = cov_scale.copy()
        return enc

    cursor = 0
    if enc.numeric_cols_:
        k = len(enc.numeric_cols_)
        enc.numeric_mean_ = cov_mean[cursor : cursor + k].copy()
        enc.numeric_scale_ = cov_scale[cursor : cursor + k].copy()
        cursor += k
    if enc.cat_cols_ and enc.cat_mean_ is not None:
        k = int(enc.cat_mean_.shape[0])
        enc.cat_mean_ = cov_mean[cursor : cursor + k].copy()
        enc.cat_scale_ = cov_scale[cursor : cursor + k].copy()
        cursor += k
    if enc.spline_cols_fitted_ and enc.spline_mean_ is not None:
        k = int(enc.spline_mean_.shape[0])
        enc.spline_mean_ = cov_mean[cursor : cursor + k].copy()
        enc.spline_scale_ = cov_scale[cursor : cursor + k].copy()
        cursor += k
    return enc


def compute_site_round1_stats(
    site_id: str,
    x_site: np.ndarray,
    c_raw_site: np.ndarray | None = None,
    *,
    min_site_n: int = 5,
    min_cell_n: int = 5,
    sources: Sequence[str] | None = None,
) -> SiteRound1Stats:
    """Compute Round-1 covariate and feature cross-product sufficient statistics locally at one site.

    Parameters
    ----------
    site_id : str
        Unique site identifier.
    x_site : ndarray of shape (n_s, P)
        Local site feature matrix (must be finite).
    c_raw_site : ndarray of shape (n_s, K), optional
        Unstandardized local covariate design matrix evaluated via the shared template.
    min_site_n : int, default=5
        Smallest number of rows of a site that sends anything.
    min_cell_n : int, default=5
        A design column that singles out fewer rows raises an error. `0` turns this check off.
    sources : sequence of str, optional
        Covariate of each design column, from `output_sources()` of the shared template. With it, the
        check includes the omitted category and the omitted spline column.

    Returns
    -------
    SiteRound1Stats
        Sums and cross-products of the features and covariates.
    """
    x_arr = np.asarray(x_site, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature array for site {site_id!r}; got shape {x_arr.shape}.")
    n_s = int(x_arr.shape[0])
    _check_min_site_n(site_id, n_s, min_site_n)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError(f"Site {site_id!r} feature matrix contains NaN or Inf values.")

    sum_x = np.sum(x_arr, axis=0)
    sum_x2 = np.sum(x_arr**2, axis=0)

    if c_raw_site is None or c_raw_site.shape[1] == 0:
        return SiteRound1Stats(
            site_id=str(site_id),
            n_samples=n_s,
            sum_x=sum_x,
            sum_x2=sum_x2,
        )

    c_arr = np.asarray(c_raw_site, dtype=np.float64)
    if c_arr.ndim == 1:
        c_arr = c_arr[:, None]
    if c_arr.shape[0] != n_s:
        raise ValueError(f"Site {site_id!r} covariate rows ({c_arr.shape[0]}) != X rows ({n_s}).")
    if not np.all(np.isfinite(c_arr)):
        raise ValueError(f"Site {site_id!r} covariates contain NaN or Inf values.")

    _check_design_cells(site_id, c_arr, sources, min_cell_n)

    mean_c = np.mean(c_arr, axis=0)
    mean_c = mean_c + np.mean(c_arr - mean_c, axis=0)  # second pass removes summation error
    c_centered = c_arr - mean_c
    return SiteRound1Stats(
        site_id=str(site_id),
        n_samples=n_s,
        sum_x=sum_x,
        sum_x2=sum_x2,
        mean_c=mean_c,
        ctc_centered=c_centered.T @ c_centered,
        ctx_centered=c_centered.T @ x_arr,
    )


def _pool_covariate_moments(
    round1_stats: Sequence[SiteRound1Stats],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pooled covariate mean, and the within-site and total centered cross-products."""
    origin = round1_stats[0].mean_c
    assert origin is not None
    n_tot = float(sum(st.n_samples for st in round1_stats))
    shift = np.zeros_like(origin)
    for st in round1_stats:
        assert st.mean_c is not None
        shift += st.n_samples * (st.mean_c - origin)
    cov_mean = origin + shift / n_tot
    within = np.zeros((len(origin), len(origin)), dtype=np.float64)
    between = np.zeros_like(within)
    for st in round1_stats:
        assert st.mean_c is not None and st.ctc_centered is not None
        dev = st.mean_c - cov_mean
        within += st.ctc_centered
        between += st.n_samples * np.outer(dev, dev)
    return (cov_mean, within, within + between)


def aggregate_round1_stats(
    round1_stats: Sequence[SiteRound1Stats],
    *,
    ridge_alpha: float = 1e-2,
    min_site_n: int = 5,
) -> Round1Aggregate:
    """Solve exact pooled biological covariate slopes `beta` and residual scaling from Round-1 stats.

    Algebraically transforms site-centered cross-products into exact globally standardized
    covariate cross-products and solves `[Site_OH | C_std] theta = X` identically to pooled
    `fit_covariate_and_site_effects()`.

    Parameters
    ----------
    round1_stats : Sequence[SiteRound1Stats]
        Round-1 sufficient statistics from all participating sites.
    ridge_alpha : float, default=1e-2
        Ridge regularization strength on biological covariate slopes.
    min_site_n : int, default=5
        Smallest number of rows of a site that sends anything.

    Returns
    -------
    Round1Aggregate
        Exact pooled `beta`, site intercepts, covariate `(mean, scale)`, and residual `(mean, scale)`.
    """
    if not round1_stats:
        raise ValueError("round1_stats must contain at least one site.")
    ordered = sorted(round1_stats, key=lambda st: st.site_id)
    for st in ordered:
        _check_min_site_n(st.site_id, st.n_samples, min_site_n)

    n_s = len(ordered)
    n_tot = sum(st.n_samples for st in ordered)
    n_tot_f = float(n_tot)
    p = int(ordered[0].sum_x.shape[0])
    site_counts = {st.site_id: st.n_samples for st in ordered}

    has_c = ordered[0].mean_c is not None
    if not has_c:
        site_ints = {st.site_id: st.sum_x / float(st.n_samples) for st in ordered}
        sum_r = sum((st.sum_x for st in ordered), np.zeros(p, dtype=np.float64))
        sum_r2 = sum((st.sum_x2 for st in ordered), np.zeros(p, dtype=np.float64))
        r_mean = sum_r / n_tot_f
        r_var = np.maximum(sum_r2 / n_tot_f - r_mean**2, 0.0)
        r_sd = np.sqrt(r_var)
        r_scale = np.where(r_sd > _EPS, r_sd, 1.0)
        return Round1Aggregate(
            beta=None,
            site_intercepts=site_ints,
            resid_mean=r_mean,
            resid_scale=r_scale,
            cov_mean=None,
            cov_scale=None,
            site_counts=site_counts,
        )

    cov_mean, _, ctc_tot = _pool_covariate_moments(ordered)
    n_c = int(cov_mean.shape[0])
    cov_var = np.diag(ctc_tot) / n_tot_f
    cov_sd = np.sqrt(cov_var)
    cov_scale = np.where(cov_sd > _EPS, cov_sd, 1.0)
    inv_sc = 1.0 / cov_scale

    # Assemble exact global Gram matrix for [Site_OH | C_std] and RHS [Site_OH | C_std]^T X
    gram = np.zeros((n_s + n_c, n_s + n_c), dtype=np.float64)
    rhs = np.zeros((n_s + n_c, p), dtype=np.float64)
    ctc_std_tot = ctc_tot * np.outer(inv_sc, inv_sc)
    ctx_std_tot = np.zeros((n_c, p), dtype=np.float64)
    sum_c_std_tot = np.zeros(n_c, dtype=np.float64)
    sum_x_tot = np.zeros(p, dtype=np.float64)
    sum_x2_tot = np.zeros(p, dtype=np.float64)

    for i, st in enumerate(ordered):
        assert st.mean_c is not None and st.ctx_centered is not None
        ns_f = float(st.n_samples)
        dev = st.mean_c - cov_mean
        sum_c_std = ns_f * dev * inv_sc
        ctx_std = (st.ctx_centered + np.outer(dev, st.sum_x)) * inv_sc[:, None]

        gram[i, i] = ns_f + 1e-10
        gram[i, n_s:] = sum_c_std
        gram[n_s:, i] = sum_c_std
        rhs[i, :] = st.sum_x

        ctx_std_tot += ctx_std
        sum_c_std_tot += sum_c_std
        sum_x_tot += st.sum_x
        sum_x2_tot += st.sum_x2

    gram[n_s:, n_s:] = ctc_std_tot + float(ridge_alpha) * np.eye(n_c, dtype=np.float64)
    rhs[n_s:, :] = ctx_std_tot

    theta = np.linalg.solve(gram, rhs)
    gamma = np.asarray(theta[:n_s, :], dtype=np.float64)
    beta = np.asarray(theta[n_s:, :], dtype=np.float64)
    site_ints = {ordered[i].site_id: gamma[i].copy() for i in range(n_s)}

    # Exact pooled residual moments for resid = X - C_std @ beta
    sum_r = sum_x_tot - sum_c_std_tot @ beta
    r_mean = sum_r / n_tot_f
    # diag(R^T R) = sum(X^2) - 2 diag(beta^T C^T X) + diag(beta^T C^T C beta)
    cross_term = np.sum(beta * ctx_std_tot, axis=0)
    quad_term = np.sum(beta * (ctc_std_tot @ beta), axis=0)
    sum_r2 = sum_x2_tot - 2.0 * cross_term + quad_term
    r_var = np.maximum(sum_r2 / n_tot_f - r_mean**2, 0.0)
    r_sd = np.sqrt(r_var)
    r_scale = np.where(r_sd > _EPS, r_sd, 1.0)

    return Round1Aggregate(
        beta=beta,
        site_intercepts=site_ints,
        resid_mean=r_mean,
        resid_scale=r_scale,
        cov_mean=cov_mean,
        cov_scale=cov_scale,
        site_counts=site_counts,
    )


def compute_site_quantile_stats(
    site_id: str,
    resid_site: np.ndarray,
    *,
    n_quantiles: int = 101,
    min_site_n: int = 5,
    min_cell_n: int = 5,
) -> SiteQuantileStats:
    """Compute the quantiles of each feature and the mean absolute skewness of one site.

    The number of quantiles is at most `n_quantiles`. It is smaller if fewer than `min_cell_n` rows would
    lie between two of them. A site with fewer than `4 * min_cell_n` rows sends none.
    """
    arr = np.asarray(resid_site, dtype=np.float64)
    n_s = int(arr.shape[0])
    _check_min_site_n(site_id, n_s, min_site_n)
    probs = _quantile_probs(n_s, n_quantiles, min_cell_n)
    knots = (
        _enforce_strictly_increasing(np.quantile(arr, probs, axis=0))
        if len(probs) > 0
        else np.empty((0, arr.shape[1]), dtype=np.float64)
    )
    return SiteQuantileStats(
        site_id=str(site_id),
        n_samples=n_s,
        knots=knots,
        mean_abs_skew=mean_abs_skewness(arr),
        probs=probs,
    )


def aggregate_quantile_stats(
    q_stats: Sequence[SiteQuantileStats],
    *,
    n_quantiles: int = 101,
    shrinkage_n0: float = 25.0,
    reference_site: str | None = None,
    min_site_n: int = 0,
) -> tuple[QuantileBarycenterMap, float]:
    """Assemble a `QuantileBarycenterMap` from the quantiles of each site.

    A site without quantiles skips the stage. `min_site_n` is the value of the quantile rule, and smaller
    sites do not count for the skewness. Returns `(quantile_map, max_site_skew_excess)`.
    """
    ordered = sorted(q_stats, key=lambda st: st.site_id)
    site_knots = {
        st.site_id: _expand_knots(st.knots, st.probs, n_quantiles) for st in ordered if len(st.probs) > 0
    }
    if reference_site is not None and reference_site not in site_knots:
        raise ValueError(
            f"reference_site={reference_site!r} sent no quantiles; sites with quantiles: {list(site_knots)}."
        )
    qm = QuantileBarycenterMap(
        n_quantiles=n_quantiles,
        shrinkage_n0=shrinkage_n0,
        reference_site=reference_site,
        min_site_n=min_site_n,
    )
    qm.skipped_sites_ = [st.site_id for st in ordered if st.site_id not in site_knots]
    qm.set_site_knots(site_knots, {st.site_id: st.n_samples for st in ordered})
    excess = max_skew_excess(
        [(st.n_samples, st.mean_abs_skew) for st in ordered], min_site_n=min_site_n
    )
    return (qm, excess)


def compute_site_round2_stats(
    site_id: str,
    z_site: np.ndarray,
    *,
    cov_shrinkage: CovShrinkageMode = "double",
    min_site_n: int = 5,
) -> SiteRound2Stats:
    """Compute Round-2 local and global Ledoit-Wolf covariance sufficient stats at one site.

    Parameters
    ----------
    site_id : str
        Unique site identifier.
    z_site : ndarray of shape (n_s, P)
        Globally standardized local residuals `(resid - resid_mean) / resid_scale`.
    cov_shrinkage : {"double", "lw", "none"}, default="double"
        Covariance shrinkage mode determining whether local `LedoitWolf` or sample covariance
        is attached.
    min_site_n : int, default=5
        Smallest number of rows of a site that sends anything.

    Returns
    -------
    SiteRound2Stats
        Mean, covariance and scatter of the standardized residuals.
    """
    z_arr = np.asarray(z_site, dtype=np.float64)
    n_s = int(z_arr.shape[0])
    _check_min_site_n(site_id, n_s, min_site_n)

    mu_z = np.mean(z_arr, axis=0)
    z_centered = z_arr - mu_z
    scatter = z_centered.T @ z_centered
    # Exact fourth-order scalar needed for pooled sklearn LedoitWolf shrinkage
    sum_norm4 = float(np.sum(np.sum(z_centered**2, axis=1) ** 2))

    cov_lw: np.ndarray | None = None
    cov_emp: np.ndarray | None = None
    if n_s >= 5:
        if cov_shrinkage == "none":
            cov_emp = np.atleast_2d(np.cov(z_arr, rowvar=False))
        else:
            cov_lw = np.asarray(LedoitWolf(store_precision=False).fit(z_arr).covariance_, dtype=np.float64)

    return SiteRound2Stats(
        site_id=str(site_id),
        n_samples=n_s,
        mu_z=mu_z,
        cov_lw=cov_lw,
        cov_emp=cov_emp,
        scatter=scatter,
        sum_norm4_centered=sum_norm4,
    )


def aggregate_round2_stats(
    round2_stats: Sequence[SiteRound2Stats],
    *,
    n_iter: int = 12,
    cov_shrinkage: CovShrinkageMode = "double",
    reference_site: str | None = None,
    eig_floor: float = 1e-5,
    tol: float = 1e-9,
    min_site_n: int = 5,
    mean_shrinkage: MeanShrinkageMode = "eb",
) -> BuresWassersteinMap:
    """Assemble an exact `BuresWassersteinMap` from Round-2 site sufficient statistics.

    Reconstructs the exact pooled within-site `LedoitWolf` covariance, shrinks the site means, applies double covariance
    shrinkage, solves the Bures-Wasserstein Fréchet barycenter (or pins `reference_site`),
    and computes exact Monge-Brenier maps `(A_s, A_s^{-1})` for every participating site.
    """
    if not round2_stats:
        raise ValueError("round2_stats must contain at least one site.")
    ordered = sorted(round2_stats, key=lambda st: st.site_id)
    for st in ordered:
        _check_min_site_n(st.site_id, st.n_samples, min_site_n)

    uniq_sites = [st.site_id for st in ordered]
    if reference_site is not None and reference_site not in uniq_sites:
        raise ValueError(
            f"reference_site={reference_site!r} was not found in training sites {uniq_sites}."
        )

    n_tot = sum(st.n_samples for st in ordered)
    n_p = int(ordered[0].mu_z.shape[0])
    # A site with one row has no within-site information, as in `BuresWassersteinMap.fit()`
    spread = [st for st in ordered if st.n_samples >= 2]
    n_within = sum(st.n_samples for st in spread)
    within_df = n_within - len(spread)
    if within_df < 1:
        cov_glob = np.eye(n_p, dtype=np.float64)
        sigma2 = np.ones(n_p, dtype=np.float64)
    else:
        scatter = sum((st.scatter for st in spread), np.zeros((n_p, n_p), dtype=np.float64))
        sigma2 = np.diag(scatter) / float(within_df)
        cov_glob = (
            _pooled_ledoit_wolf_cov(n_within, scatter, sum(st.sum_norm4_centered for st in spread))
            * (float(n_within) / float(within_df))
            + 1e-4 * np.eye(n_p)
        )
        cov_glob = stabilize_pooled_cov(cov_glob, within_df)

    site_means: dict[str, np.ndarray] = {}
    site_covs: dict[str, np.ndarray] = {}
    site_counts: dict[str, int] = {}
    site_alphas: dict[str, float] = {}
    weights: dict[str, float] = {}

    for st in ordered:
        s = st.site_id
        n_s = st.n_samples
        site_counts[s] = n_s
        weights[s] = float(n_s) / float(n_tot)
        site_means[s] = st.mu_z.copy()
        if n_s >= 5:
            if cov_shrinkage == "none":
                assert st.cov_emp is not None
                site_covs[s] = st.cov_emp + 1e-4 * np.eye(n_p)
                site_alphas[s] = 1.0
            else:
                assert st.cov_lw is not None
                cov_s = st.cov_lw + 1e-4 * np.eye(n_p)
                if cov_shrinkage == "lw":
                    site_covs[s] = cov_s
                    site_alphas[s] = 1.0
                else:
                    alpha = min(1.0, float(n_s) / float(max(2 * n_p, 12)))
                    site_covs[s] = alpha * cov_s + (1.0 - alpha) * cov_glob
                    site_alphas[s] = alpha
        else:
            site_covs[s] = cov_glob.copy()
            site_alphas[s] = 0.0

    if reference_site is not None:
        target_mean = site_means[reference_site].copy()
        target_cov = site_covs[reference_site].copy()
        bary_delta = 0.0
    else:
        target_mean = np.zeros(n_p, dtype=np.float64)
        for s in uniq_sites:
            target_mean += weights[s] * site_means[s]
        target_cov, bary_delta = compute_bures_wasserstein_barycenter(
            site_covs,
            weights,
            n_iter=n_iter,
            floor=eig_floor,
            tol=tol,
        )

    site_maps: dict[str, np.ndarray] = {}
    site_inv_maps: dict[str, np.ndarray] = {}
    with blas_thread_limit(n_p):
        for s in uniq_sites:
            if reference_site is not None and s == reference_site:
                a_s = np.eye(n_p, dtype=np.float64)
                a_inv = np.eye(n_p, dtype=np.float64)
            else:
                a_s, a_inv = _monge_brenier_pair(site_covs[s], target_cov, floor=eig_floor)
            site_maps[s] = a_s
            site_inv_maps[s] = a_inv

    bw = BuresWassersteinMap(
        n_iter=n_iter,
        cov_shrinkage=cov_shrinkage,
        reference_site=reference_site,
        eig_floor=eig_floor,
        tol=tol,
        mean_shrinkage=mean_shrinkage,
    )
    tau2 = (
        estimate_between_site_variance(site_means, site_counts, sigma2)
        if mean_shrinkage == "eb" and within_df >= _MIN_WITHIN_DF
        else None
    )
    if tau2 is not None:
        prior_mean = sum((weights[s] * site_means[s] for s in uniq_sites), np.zeros(n_p, dtype=np.float64))
        bw.prior_mean_, bw.tau2_, bw.sigma2_ = prior_mean, tau2, sigma2
        site_means = {
            s: mu if s == reference_site else shrink_site_mean(mu, site_counts[s], prior_mean, tau2, sigma2)
            for s, mu in site_means.items()
        }
    bw.target_mean_ = np.asarray(target_mean, dtype=np.float64)
    bw.target_cov_ = np.asarray(target_cov, dtype=np.float64)
    bw.global_cov_ = cov_glob
    bw.site_means_ = site_means
    bw.site_covs_ = site_covs
    bw.site_maps_ = site_maps
    bw.site_inv_maps_ = site_inv_maps
    bw.site_counts_ = site_counts
    bw.site_blend_alphas_ = site_alphas
    bw.barycenter_delta_ = bary_delta
    bw.is_fitted_ = True
    return bw


def extract_site_harmonizer(harmonizer: TohoHarmonizer, site_id: str) -> TohoHarmonizer:
    """Return a copy of `harmonizer` that contains the statistics of only one site.

    The copy gives the same `transform()` and `inverse_transform()` output for the rows of `site_id`. The
    exception is a training subject of another site who later has a row at this one. The copy has no
    stored effect for that subject, and predicts it from the rows in the call. It
    has no means, covariances, quantile knots, maps, names or fit warnings of other sites. It keeps the
    names of all covariate categories, also of those that occur only at other sites.

    - A model with nested site columns keeps the parent batches of the site, such as its vendor. Their
      statistics include the other sites of the same parent. Other parent batches are removed.
    - A model with `subject_col` keeps the subjects who have a training row at the site. The stored effect of
      a subject who was also at another site depends on the rows from there. `save()` leaves out the
      subjects by default. The loaded model then gives a different output for such a subject, because the
      rows from the other site are absent. Save with `include_subjects=True` to keep the output.

    The export also drops the between-site and within-site variances, so `adapt_unseen_site()` on it uses
    the sample mean of a new site. It keeps pooled quantities (the target, the pooled covariance, the
    residual scale and the variance components). With very few sites, or few sites per parent, these
    still allow approximate conclusions about the others.

    Raises `ValueError` for a model with crossed or sequential batch columns, and for a nested or
    longitudinal model that an earlier version of `toho` fitted.
    """
    harmonizer._check_is_fitted()
    if harmonizer.bw_map_ is None:
        raise ValueError(
            "extract_site_harmonizer requires a model with one site column or nested site columns."
        )
    s_key = str(site_id)
    if s_key not in harmonizer.bw_map_.site_maps_:
        raise ValueError(f"Site {s_key!r} is not present in this TohoHarmonizer.")

    scoped = copy.copy(harmonizer)
    scoped.bw_map_ = harmonizer.bw_map_.for_site(s_key)
    parents = scoped.bw_map_.site_parents_.get(s_key, [])
    if harmonizer.lme_ is not None:
        scoped.lme_ = harmonizer.lme_.for_site(s_key, parents)
    scoped = copy.deepcopy(scoped)
    scoped.site_counts_ = {s_key: scoped.site_counts_[s_key]}
    if isinstance(scoped.reference_site, Mapping):
        own: dict[str | None, str] = dict(zip(scoped.parent_cols_, parents, strict=True))
        own[scoped.leaf_site_col_] = s_key
        scoped.reference_site = {
            c: s for c, s in scoped.reference_site.items() if own.get(str(c)) == str(s)
        } or None
    elif scoped.reference_site != s_key:
        scoped.reference_site = None

    if scoped.quantile_map_ is not None:
        qm = scoped.quantile_map_
        # The quantile stage can skip small sites, and a skipped site has no entry of its own
        qm.site_knots_ = {s: v for s, v in qm.site_knots_.items() if s == s_key}
        qm.site_counts_ = {s: v for s, v in qm.site_counts_.items() if s == s_key}
        qm.effective_shrinkage_weights_ = {
            s: v for s, v in qm.effective_shrinkage_weights_.items() if s == s_key
        }
        qm.skipped_sites_ = [s for s in qm.skipped_sites_ if s == s_key]
        if qm.reference_site is not None and qm.reference_site != s_key:
            qm.reference_site = None

    if scoped.scale_site_offsets_:
        scoped.scale_site_offsets_ = (
            {s_key: scoped.scale_site_offsets_[s_key]}
            if s_key in scoped.scale_site_offsets_
            else {}
        )
    # Pooled effects and category shares of the fit-only covariates. transform() does not need them,
    # and adapt_unseen_site() warns that they are absent.
    scoped.fit_only_encoder_ = None
    scoped.fit_only_beta_ = None
    # Fit warnings describe the pooled cohort: they name other sites and give their sample sizes
    scoped.fit_warnings_ = []
    return scoped


def _check_round1_confounding(
    round1_stats: Sequence[SiteRound1Stats],
    sources: Sequence[str],
    *,
    on_confounded: ConfoundedMode,
) -> list[str]:
    """Run `check_site_confounding()` on Round 1 cross-products, with no additional site payload."""
    if round1_stats[0].mean_c is None:
        return []
    cov_mean, within, total = _pool_covariate_moments(round1_stats)
    site_ss: dict[str, np.ndarray] = {}
    for st in round1_stats:
        assert st.ctc_centered is not None
        site_ss[st.site_id] = np.diag(st.ctc_centered)
    # Raw covariates have mixed units, and a constant column can leave rounding error of the mean
    diag_t = np.diag(total)
    pooled_sd = np.sqrt(diag_t / sum(st.n_samples for st in round1_stats))
    varies = pooled_sd > np.maximum(_EPS, 64.0 * np.finfo(np.float64).eps * np.abs(cov_mean))
    inv_sd = np.where(varies, 1.0 / np.sqrt(np.where(varies, diag_t, 1.0)), 0.0)
    scaling = np.outer(inv_sd, inv_sd)
    return check_site_confounding(
        within * scaling,
        total * scaling,
        sources,
        {s: ss * inv_sd**2 for s, ss in site_ss.items()},
        within_dof=sum(st.n_samples for st in round1_stats) - len(round1_stats),
        on_confounded=on_confounded,
    )


def fit_federated(
    site_tables: Mapping[str, pd.DataFrame | tuple[np.ndarray, np.ndarray | None]],
    *,
    feature_cols: Sequence[str] | None = None,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    fit_only_covar_cols: Sequence[str] | None = None,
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

    Runs the protocol in one process across `{site_id: table}` (DataFrames or `(X, covars)` NumPy
    tuples), and measures the size of what each site would send. The module docstring lists the
    statistics that a site sends and the remaining privacy risks.

    Parameters
    ----------
    site_tables : Mapping[str, DataFrame or tuple[ndarray, ndarray | None]]
        Local dataset of each site.
    feature_cols, site_col, covar_cols, spline_cols : optional
        Column specifications matching `TohoHarmonizer`.
    fit_only_covar_cols : sequence of str, optional
        Covariates that are used in the fit, but not by `transform()`, as in `TohoHarmonizer`. Put a
        prediction target such as a diagnosis here. Requires DataFrames. Each site sends the same
        statistics for these columns as for `covar_cols`.
    quantile_pre : bool or "auto", default=False
        Controls optional aggregate quantile exchange (`False` uses strictly 2 rounds).
    quantile_auto_min_n : int, default=25
        Minimum per-site count for auto-enabling quantile pre-alignment.
    quantile_auto_min_skew : float, default=0.35
        Minimum excess between-site skewness for `quantile_pre="auto"`.
    n_quantiles : int, default=101
        Number of quantile knots per feature when quantiles are active. A site with fewer than about
        `min_cell_n * n_quantiles` rows sends fewer quantiles.
    quantile_shrinkage_n0 : float, default=25.0
        Empirical-Bayes quantile shrinkage prior `n0`.
    cov_shrinkage : {"double", "lw", "none"}, default="double"
        Site covariance regularization mode.
    mean_shrinkage : {"eb", "none"}, default="eb"
        Site mean regularization mode, as in `TohoHarmonizer`.
    reference_site : str, optional
        Optional canonical reference site (`None` aligns to Bures-Wasserstein barycenter).
    n_knots : int, default=4
        Number of cubic B-spline knots for `spline_cols`.
    ridge_alpha : float, default=1e-2
        Ridge regularization penalty on biological covariate slopes.
    barycenter_iter : int, default=12
        Maximum fixed-point iterations for Bures-Wasserstein barycenter.
    min_site_n : int, default=5
        Smallest number of rows of a site that sends anything.
    min_cell_n : int, default=5
        Smallest number of rows that a category or another covariate column may single out, and that
        may lie between two quantiles. A violation raises an error. `0` turns both limits off.
    spline_bounds : mapping of str to (float, float), optional
        Lower and upper bound of spline covariates. Without an entry, each site sends its minimum and
        maximum, rounded outward.
    return_features_only : bool, default=False
        Passed through to the constructed `TohoHarmonizer`.
    on_confounded : {"error", "warn"}, default="error"
        Response to a covariate that is completely confounded with site. The test uses the
        Round 1 cross-products only.

    Returns
    -------
    tuple[TohoHarmonizer, FederatedFitReport]
        Fitted `TohoHarmonizer` and a report of the settings and the communication cost. The model
        equals the pooled fit with `robust=False` if the spline bounds are those of the pooled data
        and no site had its number of quantiles limited.
    """
    from toho.estimator import TohoHarmonizer, _hstack
    from toho.inputs import check_column_roles

    if on_confounded not in ("error", "warn"):
        raise ValueError(f"on_confounded must be 'error' or 'warn'; got {on_confounded!r}.")
    if not site_tables:
        raise ValueError("site_tables must contain at least one site.")
    harm = TohoHarmonizer(
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        fit_only_covar_cols=fit_only_covar_cols,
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
        robust=False,
        domain_mode="none",
        return_features_only=return_features_only,
        on_confounded=on_confounded,
    )
    check_column_roles(harm)

    ordered_sites = sorted(str(k) for k in site_tables)
    per_site_bytes: dict[str, int] = {s: 0 for s in ordered_sites}
    is_df_mode = isinstance(site_tables[ordered_sites[0]], pd.DataFrame)

    # Pre-round schema alignment (for DataFrames) or NumPy array extraction
    x_by_site: dict[str, np.ndarray] = {}
    c_raw_by_site: dict[str, np.ndarray | None] = {}
    fcols: list[str]
    template_enc: CovariateDesignEncoder
    fit_only_template: CovariateDesignEncoder | None = None

    if is_df_mode:
        schema_list: list[SiteSchemaStats] = []
        fit_only_schemas: list[SiteSchemaStats] = []
        for s in ordered_sites:
            tbl = site_tables[s]
            if not isinstance(tbl, pd.DataFrame):
                raise TypeError("All entries in site_tables must share the same type (DataFrame or tuple).")
            st_schema = compute_site_schema_stats(
                s,
                tbl,
                feature_cols=feature_cols,
                site_col=site_col,
                covar_cols=covar_cols,
                spline_cols=spline_cols,
                min_site_n=min_site_n,
                min_cell_n=min_cell_n,
                spline_bounds=spline_bounds,
            )
            per_site_bytes[s] += len(st_schema.to_bytes())
            schema_list.append(st_schema)
            if fit_only_covar_cols:
                st_fit_only = compute_site_schema_stats(
                    s,
                    tbl,
                    feature_cols=feature_cols,
                    site_col=site_col,
                    covar_cols=fit_only_covar_cols,
                    min_site_n=min_site_n,
                    min_cell_n=min_cell_n,
                )
                per_site_bytes[s] += len(st_fit_only.to_bytes())
                fit_only_schemas.append(st_fit_only)
        fcols, template_enc = build_shared_covariate_template(
            schema_list,
            covar_cols=covar_cols,
            spline_cols=spline_cols,
            n_knots=n_knots,
        )
        if fit_only_schemas:
            _, fit_only_template = build_shared_covariate_template(
                fit_only_schemas, covar_cols=fit_only_covar_cols
            )
        for s in ordered_sites:
            tbl_df = site_tables[s]
            assert isinstance(tbl_df, pd.DataFrame)
            x_by_site[s] = tbl_df[fcols].to_numpy(dtype=np.float64)
            c_raw_by_site[s] = _hstack(
                template_enc.transform(tbl_df),
                fit_only_template.transform(tbl_df) if fit_only_template is not None else None,
            )
    else:
        if fit_only_covar_cols:
            raise ValueError("fit_only_covar_cols names columns, so each site table must be a DataFrame.")
        _check_spline_bounds(spline_bounds, [])
        n_p_ref: int | None = None
        n_c_ref: int | None = None
        for s in ordered_sites:
            entry = site_tables[s]
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("NumPy site_tables entries must be `(X_site, covars_site | None)` tuples.")
            xs, cs = entry
            x_arr = np.asarray(xs, dtype=np.float64)
            if n_p_ref is None:
                n_p_ref = int(x_arr.shape[1])
            elif x_arr.shape[1] != n_p_ref:
                raise ValueError(f"Feature count mismatch at site {s!r}: {x_arr.shape[1]} != {n_p_ref}.")
            x_by_site[s] = x_arr
            if cs is not None:
                c_arr = np.asarray(cs, dtype=np.float64)
                if c_arr.ndim == 1:
                    c_arr = c_arr[:, None]
                if n_c_ref is None:
                    n_c_ref = int(c_arr.shape[1])
                elif c_arr.shape[1] != n_c_ref:
                    raise ValueError(f"Covariate count mismatch at site {s!r}.")
                c_raw_by_site[s] = c_arr
            else:
                c_raw_by_site[s] = None

        without = [s for s in ordered_sites if c_raw_by_site[s] is None]
        if n_c_ref and without:
            raise ValueError(f"Sites {without} have no covariates, but other sites do. Supply them for all sites.")

        assert n_p_ref is not None
        fcols = list(feature_cols) if feature_cols is not None else [f"x{j}" for j in range(n_p_ref)]
        template_enc = CovariateDesignEncoder()
        template_enc.array_mode_ = n_c_ref is not None and n_c_ref > 0
        template_enc.n_features_out_ = int(n_c_ref or 0)
        template_enc.is_fitted_ = True

    # The design holds the protected covariates, then the fit-only covariates
    n_c = template_enc.n_features_out_
    sources = template_enc.output_sources()
    if fit_only_template is not None:
        sources += fit_only_template.output_sources()

    # Round 1: Local covariate & feature cross-product sufficient statistics
    r1_stats: list[SiteRound1Stats] = []
    for s in ordered_sites:
        st1 = compute_site_round1_stats(
            s,
            x_by_site[s],
            c_raw_by_site[s],
            min_site_n=min_site_n,
            min_cell_n=min_cell_n,
            sources=sources if c_raw_by_site[s] is not None else None,
        )
        per_site_bytes[s] += len(st1.to_bytes())
        r1_stats.append(st1)

    fit_warnings: list[str] = _check_round1_confounding(r1_stats, sources, on_confounded=on_confounded)
    for conf_msg in fit_warnings:
        warn_user(conf_msg)

    r1_agg = aggregate_round1_stats(r1_stats, ridge_alpha=ridge_alpha, min_site_n=min_site_n)

    # Local covariate residualization at each site using broadcast beta, with the fit-only effects
    resid_by_site: dict[str, np.ndarray] = {}
    for s in ordered_sites:
        if r1_agg.beta is not None and c_raw_by_site[s] is not None:
            assert r1_agg.cov_mean is not None and r1_agg.cov_scale is not None
            c_std = (c_raw_by_site[s] - r1_agg.cov_mean) / r1_agg.cov_scale
            resid_by_site[s] = x_by_site[s] - c_std @ r1_agg.beta
        else:
            resid_by_site[s] = x_by_site[s].copy()

    small_msg = small_site_message(r1_agg.site_counts)
    if small_msg is not None:
        fit_warnings.append(small_msg)
        warn_user(small_msg)

    q_rule = resolve_quantile_rule(
        quantile_pre,
        list(r1_agg.site_counts.values()),
        min_n=int(quantile_auto_min_n),
        min_skew=float(quantile_auto_min_skew),
    )
    if q_rule.message is not None:
        fit_warnings.append(q_rule.message)
        warn_user(q_rule.message)

    # Optional quantile exchange (only when quantile_pre is True or candidate for 'auto')
    n_rounds = 2
    quantile_active = False
    quantile_skew_excess = 0.0
    quantile_map: QuantileBarycenterMap | None = None
    resid_mean = r1_agg.resid_mean
    resid_scale = r1_agg.resid_scale

    if q_rule.active:
        q_stats_list: list[SiteQuantileStats] = []
        by_size: list[str] = []
        for s in ordered_sites:
            if r1_agg.site_counts[s] < q_rule.min_site_n and s != reference_site:
                by_size.append(s)
                continue
            qs = compute_site_quantile_stats(
                s, resid_by_site[s], n_quantiles=n_quantiles, min_site_n=min_site_n, min_cell_n=min_cell_n
            )
            per_site_bytes[s] += len(qs.to_bytes())
            q_stats_list.append(qs)
        withheld = [st.site_id for st in q_stats_list if len(st.probs) == 0]
        # The quantiles of one site alone align nothing, but an active stage turns off the mean shrinkage
        use_quantiles = not withheld or len(q_stats_list) - len(withheld) >= 2
        if reference_site in withheld:
            # An explicit request with this reference gives an error in aggregate_quantile_stats()
            use_quantiles = quantile_pre != "auto"
        if withheld:
            withheld_msg = (
                f"Sites {withheld} have too few rows to send quantiles with min_cell_n={min_cell_n}. "
                + (
                    "They skip the quantile stage."
                    if use_quantiles
                    else "The quantile stage is off, because it needs the reference site and at least two sites."
                )
            )
            fit_warnings.append(withheld_msg)
            warn_user(withheld_msg)
        cand_qm: QuantileBarycenterMap | None = None
        if use_quantiles:
            cand_qm, skew_excess = aggregate_quantile_stats(
                q_stats_list,
                n_quantiles=n_quantiles,
                shrinkage_n0=quantile_shrinkage_n0,
                reference_site=reference_site,
                min_site_n=q_rule.min_site_n,
            )
            # As in a pooled fit, the attribute is 0 if the rule does not use the skewness
            quantile_skew_excess = skew_excess if q_rule.check_skew else 0.0
        if cand_qm is not None and (
            not q_rule.check_skew or quantile_skew_excess >= float(quantile_auto_min_skew)
        ):
            if by_size:
                fit_warnings.append(skipped_sites_message(by_size, q_rule.min_site_n))
            cand_qm.skipped_sites_ = sorted([*by_size, *withheld])
            cand_qm.site_counts_ = dict(r1_agg.site_counts)
            quantile_active = True
            quantile_map = cand_qm
            n_rounds = 3
            # Apply local quantile alignment and aggregate exact post-quantile residual mean/SD
            n_tot_f = float(sum(r1_agg.site_counts.values()))
            p_dim = len(fcols)
            sum_rq = np.zeros(p_dim, dtype=np.float64)
            sum_rq2 = np.zeros(p_dim, dtype=np.float64)
            for s in ordered_sites:
                rq_s = quantile_map.transform(resid_by_site[s], np.full(len(resid_by_site[s]), s))
                resid_by_site[s] = rq_s
                sum_rq += np.sum(rq_s, axis=0)
                sum_rq2 += np.sum(rq_s**2, axis=0)
                per_site_bytes[s] += 2 * p_dim * 8
            resid_mean = sum_rq / n_tot_f
            r_sd = np.sqrt(np.maximum(sum_rq2 / n_tot_f - resid_mean**2, 0.0))
            resid_scale = np.where(r_sd > _EPS, r_sd, 1.0)

    if quantile_active and mean_shrinkage == "eb" and small_msg is not None:
        fit_warnings.append(MEAN_SHRINKAGE_OFF_MESSAGE)
        warn_user(MEAN_SHRINKAGE_OFF_MESSAGE)

    # Round 2: Local standardized Ledoit-Wolf + exact pooled global Ledoit-Wolf sufficient stats
    r2_stats: list[SiteRound2Stats] = []
    for s in ordered_sites:
        z_s = (resid_by_site[s] - resid_mean) / resid_scale
        st2 = compute_site_round2_stats(
            s, z_s, cov_shrinkage=cov_shrinkage, min_site_n=min_site_n
        )
        per_site_bytes[s] += len(st2.to_bytes())
        r2_stats.append(st2)

    bw_map = aggregate_round2_stats(
        r2_stats,
        n_iter=barycenter_iter,
        cov_shrinkage=cov_shrinkage,
        reference_site=reference_site,
        min_site_n=min_site_n,
        mean_shrinkage="none" if quantile_active else mean_shrinkage,
    )

    # Store the same fitted attributes as a pooled .fit()
    harm._reset_fitted(fcols)
    harm.site_counts_ = dict(r1_agg.site_counts)
    harm.fit_warnings_ = fit_warnings
    beta, cov_mean, cov_scale = (r1_agg.beta, r1_agg.cov_mean, r1_agg.cov_scale)
    if beta is None or cov_mean is None or cov_scale is None:
        beta, cov_mean, cov_scale = (np.zeros((0, len(fcols))), np.zeros(0), np.ones(0))
    harm.covariate_encoder_ = _finalize_encoder_scaling(template_enc, cov_mean[:n_c], cov_scale[:n_c])
    harm.beta_ = beta[:n_c] if n_c > 0 else None
    if fit_only_template is not None:
        harm.fit_only_encoder_ = _finalize_encoder_scaling(
            fit_only_template, cov_mean[n_c:], cov_scale[n_c:]
        )
        harm.fit_only_beta_ = beta[n_c:]
    harm.quantile_skew_excess_ = quantile_skew_excess
    harm.quantile_active_ = quantile_active
    harm.quantile_map_ = quantile_map
    harm.resid_mean_ = resid_mean
    harm.resid_scale_ = resid_scale
    harm.bw_map_ = bw_map
    harm.leaf_site_col_ = site_col
    harm.batch_cols_ = [site_col]
    harm.batch_order_ = [site_col]
    harm.is_fitted_ = True

    report = FederatedFitReport(
        n_sites=len(ordered_sites),
        n_samples_total=sum(r1_agg.site_counts.values()),
        n_features=len(fcols),
        n_rounds=n_rounds,
        quantile_active=quantile_active,
        min_site_n_guardrail=int(min_site_n),
        min_cell_n_guardrail=int(min_cell_n),
        total_payload_bytes=sum(per_site_bytes.values()),
        per_site_payload_bytes=per_site_bytes,
    )
    return (harm, report)
