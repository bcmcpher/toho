"""Marginal 1D Wasserstein-1 and Empirical-Bayes Shrink-Quantile barycenter maps.

Implements `QuantileBarycenterMap`, a strictly monotone, analytically invertible piecewise-linear
per-feature quantile pushforward with IQR-bounded linear tail extrapolation, Empirical-Bayes
shape shrinkage (`w_s = n_s / (n_s + shrinkage_n0)`), reference-site pinning, unseen-site knot
adaptation (`adapt_site`), and pickle-free serialization.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

_EPS = 1e-8


def _enforce_strictly_increasing(knots: np.ndarray) -> np.ndarray:
    """Add an infinitesimal strictly-increasing ramp when ties exist so piecewise inversion is exact."""
    out = np.array(knots, dtype=np.float64, copy=True)
    n_q, n_p = out.shape
    for j in range(n_p):
        col = out[:, j]
        span = max(float(col[-1] - col[0]), 1e-6)
        if np.any(np.diff(col) <= 1e-12 * span):
            out[:, j] = col + np.linspace(0.0, 1e-6 * span, n_q)
    return out


@dataclass(frozen=True)
class QuantileRule:
    """Decision on the quantile stage from the site sizes, before the skewness is known."""

    active: bool
    check_skew: bool = False
    # Sites with fewer rows skip the stage; 0 skips none
    min_site_n: int = 0
    message: str | None = None


def resolve_quantile_rule(
    quantile_pre: bool | Literal["auto"],
    site_counts: Sequence[int],
    *,
    min_n: int,
    min_skew: float,
) -> QuantileRule:
    """Decide whether the quantile stage can run. Pooled and federated fits both use this rule."""
    counts = np.asarray(site_counts, dtype=np.int64)
    smallest = int(np.min(counts)) if len(counts) > 0 else 0
    if quantile_pre == "auto":
        eligible = counts >= min_n
        n_eligible = int(np.sum(eligible))
        n_rows = int(np.sum(counts))
        row_share = float(np.sum(counts[eligible])) / float(n_rows) if n_rows > 0 else 0.0
        if n_eligible >= 2 and row_share >= 0.5:
            return QuantileRule(active=True, check_skew=min_skew > 0.0, min_site_n=min_n)
        return QuantileRule(
            active=False,
            message=(
                f"quantile_pre='auto' disabled marginal quantile pre-alignment because "
                f"min_site_n={smallest} < {min_n} (eligible_sites={n_eligible}/"
                f"{len(counts)}); using pure double-shrinkage BW-OT for small-N stability."
            ),
        )
    if not isinstance(quantile_pre, bool):
        raise ValueError(f"quantile_pre must be True, False, or 'auto'; got {quantile_pre!r}.")
    message = None
    if quantile_pre and smallest < min_n:
        message = (
            f"quantile_pre=True requested with min_site_n={smallest} < "
            f"{min_n}. Consider quantile_pre='auto' or "
            f"quantile_shrinkage_n0 >= 25.0 to avoid small-N quantile overfitting."
        )
    return QuantileRule(active=quantile_pre, message=message)


def skipped_sites_message(skipped: Sequence[str], min_site_n: int) -> str:
    """Return the fit warning for sites that `quantile_pre="auto"` leaves out of the stage."""
    return (
        f"quantile_pre='auto' skipped small sites {list(skipped)} "
        f"(n < {min_site_n}) in Stage 2; aligned via double-shrinkage BW-OT in Stage 3."
    )


def mean_abs_skewness(rows: np.ndarray) -> float:
    """Return the mean over the features of the absolute sample skewness."""
    centered = rows - np.mean(rows, axis=0, keepdims=True)
    m2 = np.mean(centered**2, axis=0)
    m3 = np.mean(centered**3, axis=0)
    valid = m2 > (_EPS**2)
    skew = np.zeros(rows.shape[1], dtype=np.float64)
    skew[valid] = np.abs(m3[valid] / (m2[valid] ** 1.5))
    return float(np.mean(skew))


def max_skew_excess(site_stats: Iterable[tuple[int, float]], *, min_site_n: int = 0) -> float:
    """Return the largest mean skewness above its Gaussian standard error `sqrt(6 / n)`.

    `site_stats` holds `(n_rows, mean_abs_skewness)` of each site. Smaller sites are left out.
    """
    excess = [
        skew - float(np.sqrt(6.0 / float(n))) for n, skew in site_stats if n >= max(4, min_site_n)
    ]
    return max(0.0, *excess) if excess else 0.0


class QuantileBarycenterMap:
    """Per-site monotone piecewise-linear quantile transport onto a barycenter or reference site.

    When `shrinkage_n0 > 0`, shrinks each site's standardized nonlinear quantile shape toward
    the target barycenter shape by `w_s = n_s / (n_s + shrinkage_n0)` while preserving knot
    location and scale `(k_mu, k_sd)`. As `n_s << shrinkage_n0` the map collapses smoothly to a
    pure affine transform; as `n_s >> shrinkage_n0` it converges to exact empirical 1D W1 transport.

    Parameters
    ----------
    n_quantiles : int, default=101
        Number of uniform probability knots spanning `[0.01, 0.99]`.
    shrinkage_n0 : float, default=0.0
        Empirical-Bayes prior sample size controlling shape shrinkage (`0.0` disables shrinkage).
    reference_site : str, optional
        Canonical training site target (left identically unchanged); `None` uses the weighted
        1D Wasserstein-1 quantile barycenter.
    """

    def __init__(
        self,
        n_quantiles: int = 101,
        shrinkage_n0: float = 0.0,
        reference_site: str | None = None,
        min_site_n: int = 0,
    ) -> None:
        self.n_quantiles = max(5, int(n_quantiles))
        self.shrinkage_n0 = float(shrinkage_n0)
        self.reference_site = reference_site
        self.min_site_n = max(0, int(min_site_n))

        self.target_knots_: np.ndarray | None = None
        self.site_knots_: dict[str, np.ndarray] = {}
        self.site_counts_: dict[str, int] = {}
        self.effective_shrinkage_weights_: dict[str, float] = {}
        self.skipped_sites_: list[str] = []
        self.is_fitted_: bool = False

    def fit(self, resid_tr: np.ndarray, sites_tr: np.ndarray) -> QuantileBarycenterMap:
        """Learn per-site quantile knots and target (barycenter or reference_site) knots on train."""
        q_grid = np.linspace(0.01, 0.99, self.n_quantiles, dtype=np.float64)
        uniq_sites = sorted(np.unique(sites_tr).tolist())
        if self.reference_site is not None and self.reference_site not in uniq_sites:
            raise ValueError(
                f"reference_site={self.reference_site!r} was not found in training sites {uniq_sites}."
            )

        site_knots: dict[str, np.ndarray] = {}
        site_counts: dict[str, int] = {}
        skipped_sites: list[str] = []

        for s in uniq_sites:
            xs = resid_tr[sites_tr == s]
            n_s = int(xs.shape[0])
            site_counts[s] = n_s
            if self.min_site_n > 0 and n_s < self.min_site_n and s != self.reference_site:
                skipped_sites.append(s)
                continue
            if n_s < 3:
                mu_s = np.mean(xs, axis=0) if n_s >= 1 else np.mean(resid_tr, axis=0)
                kn = np.quantile(resid_tr, q_grid, axis=0) - np.mean(resid_tr, axis=0)[None, :] + mu_s[None, :]
            else:
                kn = np.quantile(xs, q_grid, axis=0)
            kn = _enforce_strictly_increasing(kn)
            site_knots[s] = kn

        self.skipped_sites_ = skipped_sites
        fallback = (
            None if site_knots else _enforce_strictly_increasing(np.quantile(resid_tr, q_grid, axis=0))
        )
        return self.set_site_knots(site_knots, site_counts, fallback=fallback)

    def set_site_knots(
        self,
        site_knots: Mapping[str, np.ndarray],
        site_counts: Mapping[str, int],
        *,
        fallback: np.ndarray | None = None,
    ) -> QuantileBarycenterMap:
        """Compute the target and the shrunk knots from the raw knots of each site.

        Pooled `fit()` and `toho.federated` both use this. `site_counts` can also hold sites without
        knots. `fallback` is the target if no site has knots.
        """
        out_knots = dict(site_knots)
        if out_knots:
            w_arr = np.asarray([float(site_counts[s]) for s in out_knots], dtype=np.float64)
            w_arr /= np.sum(w_arr)
            # Convex combination of strictly-increasing site_knots is strictly increasing
            bary_knots = np.tensordot(w_arr, np.stack(list(out_knots.values()), axis=0), axes=(0, 0))
        elif fallback is not None:
            bary_knots = fallback
        else:
            raise ValueError("No site has quantile knots.")

        shrink_weights: dict[str, float] = {}
        if self.shrinkage_n0 > 0.0:
            b_mu = np.mean(bary_knots, axis=0, keepdims=True)
            b_sd = np.std(bary_knots, axis=0, keepdims=True)
            b_sd = np.where(b_sd > _EPS, b_sd, 1.0)
            b_shape = (bary_knots - b_mu) / b_sd
            for s in list(out_knots.keys()):
                n_s_f = float(site_counts[s])
                w_s = n_s_f / (n_s_f + self.shrinkage_n0)
                shrink_weights[s] = w_s
                kn = out_knots[s]
                k_mu = np.mean(kn, axis=0, keepdims=True)
                k_sd = np.std(kn, axis=0, keepdims=True)
                k_sd = np.where(k_sd > _EPS, k_sd, 1.0)
                s_shape = (kn - k_mu) / k_sd
                shrunk_shape = w_s * s_shape + (1.0 - w_s) * b_shape
                # Also shrink noisy small-N knot spread on log-scale so tiny sites cannot explode tail_slope
                eff_sd = np.exp(w_s * np.log(k_sd) + (1.0 - w_s) * np.log(b_sd))
                kn_new = k_mu + eff_sd * shrunk_shape
                out_knots[s] = _enforce_strictly_increasing(kn_new)
        else:
            for s in out_knots:
                shrink_weights[s] = 1.0

        self.site_knots_ = out_knots
        self.site_counts_ = dict(site_counts)
        self.effective_shrinkage_weights_ = shrink_weights
        self.target_knots_ = (
            out_knots[self.reference_site].copy()
            if (self.reference_site is not None and self.reference_site in out_knots)
            else bary_knots
        )
        self.is_fitted_ = True
        return self

    def adapt_site(
        self,
        resid_cal: np.ndarray,
        site_name: str,
        *,
        min_n: int = 25,
        overwrite: bool = False,
    ) -> bool:
        """Register Empirical-Bayes shrunk quantile knots for an unseen site when `n_cal >= min_n`.

        Returns True if quantile knots were registered, or False if `n_cal < min_n` (in which case
        the site safely passes through Stage 2 unchanged and relies on affine double-shrinkage BW-OT).
        """
        if not self.is_fitted_ or self.target_knots_ is None:
            raise RuntimeError("QuantileBarycenterMap must be fitted before adapt_site().")
        s_key = str(site_name)
        if s_key in self.site_knots_ and not overwrite:
            raise ValueError(
                f"Site {s_key!r} is already registered in QuantileBarycenterMap; pass overwrite=True."
            )
        arr = np.asarray(resid_cal, dtype=np.float64)
        n_s = int(arr.shape[0])
        if n_s < int(min_n):
            return False

        q_grid = np.linspace(0.01, 0.99, self.n_quantiles, dtype=np.float64)
        kn = _enforce_strictly_increasing(np.quantile(arr, q_grid, axis=0))

        if self.shrinkage_n0 > 0.0:
            t_mu = np.mean(self.target_knots_, axis=0, keepdims=True)
            t_sd = np.std(self.target_knots_, axis=0, keepdims=True)
            t_sd = np.where(t_sd > _EPS, t_sd, 1.0)
            t_shape = (self.target_knots_ - t_mu) / t_sd

            k_mu = np.mean(kn, axis=0, keepdims=True)
            k_sd = np.std(kn, axis=0, keepdims=True)
            k_sd = np.where(k_sd > _EPS, k_sd, 1.0)
            s_shape = (kn - k_mu) / k_sd

            w_s = float(n_s) / (float(n_s) + self.shrinkage_n0)
            shrunk_shape = w_s * s_shape + (1.0 - w_s) * t_shape
            kn = _enforce_strictly_increasing(k_mu + k_sd * shrunk_shape)
        else:
            w_s = 1.0

        self.site_knots_[s_key] = kn
        self.site_counts_[s_key] = n_s
        self.effective_shrinkage_weights_[s_key] = w_s
        return True

    def _iqr_indices(self) -> tuple[int, int]:
        q25 = int(round(0.25 * (self.n_quantiles - 1)))
        q75 = int(round(0.75 * (self.n_quantiles - 1)))
        return (q25, max(q75, q25 + 1))

    def transform(self, resid: np.ndarray, sites: np.ndarray) -> np.ndarray:
        """Apply monotone piecewise-linear quantile transport (unseen sites pass through unchanged)."""
        if not self.is_fitted_ or self.target_knots_ is None:
            raise RuntimeError("QuantileBarycenterMap must be fitted before transform().")

        out = np.array(resid, dtype=np.float64, copy=True)
        n_p = resid.shape[1]
        q25, q75 = self._iqr_indices()
        yk_all = self.target_knots_

        for s, src_kn in self.site_knots_.items():
            mask = sites == s
            if not np.any(mask):
                continue
            xs = resid[mask]
            mapped = np.empty_like(xs)
            for j in range(n_p):
                xk = src_kn[:, j]
                yk = yk_all[:, j]
                vals = xs[:, j]
                m_j = np.interp(vals, xk, yk)
                iqr_src = max(float(xk[q75] - xk[q25]), 1e-6)
                iqr_dst = max(float(yk[q75] - yk[q25]), 1e-6)
                tail_slope = float(np.clip(iqr_dst / iqr_src, 0.25, 4.0))
                lo_m = vals < xk[0]
                hi_m = vals > xk[-1]
                if np.any(lo_m):
                    m_j[lo_m] = yk[0] + tail_slope * (vals[lo_m] - xk[0])
                if np.any(hi_m):
                    m_j[hi_m] = yk[-1] + tail_slope * (vals[hi_m] - xk[-1])
                mapped[:, j] = m_j
            out[mask] = mapped
        return out

    def inverse_transform(self, resid_harm: np.ndarray, sites: np.ndarray) -> np.ndarray:
        """Exact analytical inverse of `transform()` for all seen sites."""
        if not self.is_fitted_ or self.target_knots_ is None:
            raise RuntimeError("QuantileBarycenterMap must be fitted before inverse_transform().")

        out = np.array(resid_harm, dtype=np.float64, copy=True)
        n_p = resid_harm.shape[1]
        q25, q75 = self._iqr_indices()
        yk_all = self.target_knots_

        for s, src_kn in self.site_knots_.items():
            mask = sites == s
            if not np.any(mask):
                continue
            ys = resid_harm[mask]
            inv_mapped = np.empty_like(ys)
            for j in range(n_p):
                xk = src_kn[:, j]
                yk = yk_all[:, j]
                vals = ys[:, j]
                inv_j = np.interp(vals, yk, xk)
                iqr_src = max(float(xk[q75] - xk[q25]), 1e-6)
                iqr_dst = max(float(yk[q75] - yk[q25]), 1e-6)
                tail_slope = float(np.clip(iqr_dst / iqr_src, 0.25, 4.0))
                lo_m = vals < yk[0]
                hi_m = vals > yk[-1]
                if np.any(lo_m):
                    inv_j[lo_m] = xk[0] + (vals[lo_m] - yk[0]) / tail_slope
                if np.any(hi_m):
                    inv_j[hi_m] = xk[-1] + (vals[hi_m] - yk[-1]) / tail_slope
                inv_mapped[:, j] = inv_j
            out[mask] = inv_mapped
        return out

    def inverse_slope(self, resid_harm: np.ndarray, sites: np.ndarray) -> np.ndarray:
        """Return the derivative of `inverse_transform()` at each value.

        The slope is that of the knot segment that holds the value. A difference quotient is wrong
        near tied quantiles, where `_enforce_strictly_increasing()` makes very short segments.
        """
        if not self.is_fitted_ or self.target_knots_ is None:
            raise RuntimeError("QuantileBarycenterMap must be fitted before inverse_slope().")
        out = np.ones_like(resid_harm, dtype=np.float64)
        q25, q75 = self._iqr_indices()
        yk_all = self.target_knots_
        for s, xk_all in self.site_knots_.items():
            rows = np.flatnonzero(sites == s)
            if len(rows) == 0:
                continue
            inner = np.diff(xk_all, axis=0) / np.diff(yk_all, axis=0)
            iqr_src = np.maximum(xk_all[q75] - xk_all[q25], 1e-6)
            iqr_dst = np.maximum(yk_all[q75] - yk_all[q25], 1e-6)
            tail = 1.0 / np.clip(iqr_dst / iqr_src, 0.25, 4.0)
            slopes = np.vstack([tail, inner, tail])
            for j in range(resid_harm.shape[1]):
                out[rows, j] = slopes[np.searchsorted(yk_all[:, j], resid_harm[rows, j]), j]
        return out

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted quantile map into JSON metadata and float64 arrays."""
        if not self.is_fitted_ or self.target_knots_ is None:
            raise RuntimeError("Cannot serialize an unfitted QuantileBarycenterMap.")
        site_names = sorted(self.site_knots_.keys())
        meta: dict[str, Any] = {
            "n_quantiles": self.n_quantiles,
            "shrinkage_n0": self.shrinkage_n0,
            "reference_site": self.reference_site,
            "min_site_n": self.min_site_n,
            "site_names": site_names,
            "site_counts": {s: self.site_counts_[s] for s in site_names},
            "effective_shrinkage_weights": {
                s: self.effective_shrinkage_weights_[s] for s in site_names
            },
            "skipped_sites": list(self.skipped_sites_),
        }
        arrays: dict[str, np.ndarray] = {
            "q_target_knots": self.target_knots_,
            "q_site_knots": (
                np.stack([self.site_knots_[s] for s in site_names], axis=0)
                if site_names
                else np.empty((0, self.target_knots_.shape[0], self.target_knots_.shape[1]), dtype=np.float64)
            ),
        }
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> QuantileBarycenterMap:
        """Reconstruct a fitted QuantileBarycenterMap from serialized state."""
        obj = cls(
            n_quantiles=int(meta["n_quantiles"]),
            shrinkage_n0=float(meta["shrinkage_n0"]),
            reference_site=meta["reference_site"],
            min_site_n=int(meta.get("min_site_n", 0)),
        )
        site_names = list(meta["site_names"])
        obj.target_knots_ = np.asarray(arrays["q_target_knots"], dtype=np.float64)
        stacked = np.asarray(arrays["q_site_knots"], dtype=np.float64)
        obj.site_knots_ = {s: stacked[i] for i, s in enumerate(site_names)}
        obj.site_counts_ = {str(k): int(v) for k, v in meta["site_counts"].items()}
        obj.effective_shrinkage_weights_ = {
            str(k): float(v) for k, v in meta["effective_shrinkage_weights"].items()
        }
        obj.skipped_sites_ = [str(s) for s in meta.get("skipped_sites", [])]
        obj.is_fitted_ = True
        return obj
