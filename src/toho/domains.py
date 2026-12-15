"""Monotonic domain-preserving link warps for constrained neuroimaging/omics feature domains.

Provides `DomainLinkTransform`: a strictly train-fitted, pickle-free per-feature monotonic link
layer mapping constrained feature spaces into unconstrained real space prior to harmonization
and back into their physical domains afterward:
- `"none"`: identity (unconstrained real-valued features).
- `"positive"`: strictly positive measurements (volumes, cortical thickness, surface area,
  diffusivity, radiomics) — uses `log(x) <-> exp(y)` when explicitly requested or when auto-detected
  on right-skewed multiplicative distributions, and smooth bijective scaled `softplus` on symmetric
  positive measurements in `"auto"` mode so linear biological trajectories are preserved while
  guaranteeing strictly positive outputs and exact invertibility.
- `"bounded"`: `logit(x) <-> expit(y)` for `(0, 1)` ratios (FA, tissue fractions) — strictly
  bounded output and exact inverse.
- `"nonnegative"`: smooth bijective scaled `softplus` (`s * inv_softplus(x / s)` <->
  `s * log1p(exp(y / s))`) for zero-inflated non-negative features (`x >= 0`, e.g., lesion loads)
  — strictly non-negative output with zero hard-clipping and exact invertibility on all positive
  entries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from scipy.special import expit
from scipy.stats import skew

FeatureDomain = Literal["none", "positive", "bounded", "nonnegative"]
DomainMode = Literal["none", "auto", "positive", "bounded", "nonnegative"] | Mapping[str, FeatureDomain]
_LinkKind = Literal["none", "log", "softplus", "logit"]

_VALID_FEATURE_DOMAINS: frozenset[str] = frozenset({"none", "positive", "bounded", "nonnegative"})
_BOUNDED_EPS = 1e-6
_BOUNDED_FLOAT_EPS = 1e-15
_EXP_CLIP = 500.0
_SOFTPLUS_LIN_THRESH = 35.0
_SOFTPLUS_U_MIN = 1e-15
_AUTO_LOG_SKEW_MIN = 1.0
_AUTO_LOG_RANGE_RATIO_MIN = 5.0


def _detect_feature_domain(col: np.ndarray) -> FeatureDomain:
    """Auto-detect physical domain of a single training feature column."""
    c_min = float(np.min(col))
    c_max = float(np.max(col))
    if c_min < 0.0 or c_max <= 0.0:
        return "none"
    if c_min > 0.0:
        # Distinguish genuine (0, 1) ratios (e.g. FA, tissue fractions) from small positive units
        if c_max < 1.0 and (c_max - c_min) > 0.15 and c_max > 0.35:
            return "bounded"
        return "positive"
    # c_min == 0.0 and c_max > 0.0
    return "nonnegative"


def _is_right_skewed_positive(col: np.ndarray) -> bool:
    """Return True when a strictly positive column has multiplicative right-skewed structure."""
    c_min = float(np.min(col))
    c_max = float(np.max(col))
    if c_min <= 0.0 or c_max <= c_min:
        return False
    if (c_max / c_min) < _AUTO_LOG_RANGE_RATIO_MIN:
        return False
    sk = float(skew(col)) if len(col) >= 8 else 0.0
    return np.isfinite(sk) and sk >= _AUTO_LOG_SKEW_MIN


def _softplus_forward(col: np.ndarray, scale: float, zero_sub: float) -> np.ndarray:
    """Compute exact inverse of `scale * log1p(exp(y / scale))`, substituting `zero_sub` only when `x <= 0`."""
    arr = np.where(col <= 0.0, zero_sub, col)
    u = np.maximum(arr / scale, _SOFTPLUS_U_MIN)
    # Numerically stable inv_softplus(u) = log(expm1(u)) for small u, and u + log(-expm1(-u)) for moderate u
    y_u = np.where(
        u > _SOFTPLUS_LIN_THRESH,
        u,
        np.where(u > 1.0, u + np.log(-np.expm1(-u)), np.log(np.expm1(u))),
    )
    return np.asarray(scale * y_u, dtype=np.float64)


def _softplus_inverse(col: np.ndarray, scale: float) -> np.ndarray:
    """Compute numerically stable `scale * log1p(exp(y / scale))` mapping `R -> (0, inf)` bijectively."""
    u = np.clip(col / scale, -_EXP_CLIP, _EXP_CLIP)
    return np.asarray(scale * (np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))), dtype=np.float64)


class DomainLinkTransform:
    """Per-feature monotonic link transformation preserving physical feature domains.

    Parameters
    ----------
    domain_mode : {"none", "auto", "positive", "bounded", "nonnegative"} or Mapping[str, FeatureDomain]
        - `"none"`: identity transform on all features.
        - `"auto"`: infers per-feature domain (`"none"`, `"positive"`, `"bounded"`, `"nonnegative"`)
          strictly from training feature ranges; selects `log` for right-skewed multiplicative
          positive features and smooth bijective `softplus` for symmetric positive or zero-containing
          non-negative features.
        - `"positive"`, `"bounded"`, `"nonnegative"`: applies that link to all features.
        - `Mapping[str, FeatureDomain]`: explicit per-feature domain assignment (unspecified
          features default to `"none"`).
    """

    def __init__(self, domain_mode: DomainMode = "none") -> None:
        if isinstance(domain_mode, str):
            if domain_mode not in ("none", "auto", "positive", "bounded", "nonnegative"):
                raise ValueError(
                    f"domain_mode must be 'none', 'auto', 'positive', 'bounded', 'nonnegative', "
                    f"or a mapping; got {domain_mode!r}."
                )
        elif isinstance(domain_mode, Mapping):
            bad = {str(k): v for k, v in domain_mode.items() if str(v) not in _VALID_FEATURE_DOMAINS}
            if bad:
                raise ValueError(
                    f"Invalid feature domain(s) in domain_mode mapping: {bad}. "
                    f"Expected one of {sorted(_VALID_FEATURE_DOMAINS)}."
                )
        else:
            raise TypeError(f"domain_mode must be a str or Mapping; got {type(domain_mode)!r}.")
        self.domain_mode: DomainMode = (
            {str(k): v for k, v in domain_mode.items()}
            if isinstance(domain_mode, Mapping)
            else domain_mode
        )

        self.feature_domains_: list[FeatureDomain] = []
        self.link_kinds_: list[_LinkKind] = []
        self.floors_: np.ndarray | None = None
        self.shifts_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.active_: bool = False
        self.is_fitted_: bool = False

    def fit(
        self,
        x_tr: np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> DomainLinkTransform:
        """Fit per-feature link types and positive/nonnegative scale parameters on training data."""
        arr = np.asarray(x_tr, dtype=np.float64)
        n_p = arr.shape[1]
        names = (
            [str(c) for c in feature_names]
            if feature_names is not None
            else [f"feat_{j}" for j in range(n_p)]
        )
        if len(names) != n_p:
            raise ValueError(
                f"Length of feature_names ({len(names)}) does not match X columns ({n_p})."
            )

        domains: list[FeatureDomain] = []
        link_kinds: list[_LinkKind] = []
        floors = np.full(n_p, 1e-12, dtype=np.float64)
        shifts = np.zeros(n_p, dtype=np.float64)
        scales = np.ones(n_p, dtype=np.float64)

        for j in range(n_p):
            col = arr[:, j]
            if isinstance(self.domain_mode, Mapping):
                dom: FeatureDomain = self.domain_mode.get(names[j], "none")
            elif self.domain_mode == "auto":
                dom = _detect_feature_domain(col)
            else:
                dom = self.domain_mode

            link: _LinkKind = "none"
            if dom == "positive":
                min_pos = float(np.min(col))
                if min_pos <= 0.0:
                    raise ValueError(
                        f"Feature {names[j]!r} has non-positive values (min={min_pos:.4g}) "
                        f"incompatible with domain='positive'; use 'nonnegative' or 'none'."
                    )
                med_pos = float(np.median(col))
                if self.domain_mode == "auto" and not _is_right_skewed_positive(col):
                    link = "softplus"
                    scales[j] = max(1e-6, 0.25 * med_pos)
                    floors[j] = max(1e-12, min(1e-4 * med_pos, 0.5 * min_pos))
                else:
                    link = "log"
                    # Used only when a test-time non-positive value (e.g. failed QC 0.0) arrives
                    floors[j] = max(1e-12, min(1e-3 * min_pos, 1e-3 * med_pos))
            elif dom == "bounded":
                c_min = float(np.min(col))
                c_max = float(np.max(col))
                if c_min < 0.0 or c_max > 1.0:
                    raise ValueError(
                        f"Feature {names[j]!r} has values outside [0, 1] "
                        f"([{c_min:.4g}, {c_max:.4g}]) incompatible with domain='bounded'."
                    )
                link = "logit"
            elif dom == "nonnegative":
                if float(np.min(col)) < 0.0:
                    raise ValueError(
                        f"Feature {names[j]!r} has negative values (min={float(np.min(col)):.4g}) "
                        f"incompatible with domain='nonnegative'."
                    )
                link = "softplus"
                pos = col[col > 0.0]
                med_pos = float(np.median(pos)) if len(pos) > 0 else 1.0
                min_pos = float(np.min(pos)) if len(pos) > 0 else 1.0
                scales[j] = max(1e-6, 0.25 * med_pos)
                floors[j] = max(1e-12, min(1e-4 * med_pos, 0.5 * min_pos))
                shifts[j] = 0.0

            domains.append(dom)
            link_kinds.append(link)

        self.feature_domains_ = domains
        self.link_kinds_ = link_kinds
        self.floors_ = floors
        self.shifts_ = shifts
        self.scales_ = scales
        self.active_ = any(d != "none" for d in domains)
        self.is_fitted_ = True
        return self

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Map constrained feature values into unconstrained real space."""
        if (
            not self.is_fitted_
            or self.floors_ is None
            or self.shifts_ is None
            or self.scales_ is None
        ):
            raise RuntimeError("DomainLinkTransform must be fitted before forward().")
        arr = np.asarray(x, dtype=np.float64)
        if not self.active_ or arr.shape[0] == 0:
            return np.array(arr, dtype=np.float64, copy=True)
        out = np.array(arr, dtype=np.float64, copy=True)
        for j, link in enumerate(self.link_kinds_):
            if link == "log":
                # Preserve exact invertibility for every positive value; only substitute floor when x <= 0
                safe_pos = np.where(arr[:, j] <= 0.0, self.floors_[j], np.maximum(arr[:, j], 1e-300))
                out[:, j] = np.log(safe_pos)
            elif link == "softplus":
                out[:, j] = _softplus_forward(arr[:, j], float(self.scales_[j]), float(self.floors_[j]))
            elif link == "logit":
                col = arr[:, j]
                p_safe = np.where(
                    col <= 0.0,
                    _BOUNDED_EPS,
                    np.where(
                        col >= 1.0,
                        1.0 - _BOUNDED_EPS,
                        np.clip(col, _BOUNDED_FLOAT_EPS, 1.0 - _BOUNDED_FLOAT_EPS),
                    ),
                )
                out[:, j] = np.log(p_safe / (1.0 - p_safe))
        return out

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Map unconstrained real-space values back onto their physical domains."""
        if (
            not self.is_fitted_
            or self.floors_ is None
            or self.shifts_ is None
            or self.scales_ is None
        ):
            raise RuntimeError("DomainLinkTransform must be fitted before inverse().")
        arr = np.asarray(y, dtype=np.float64)
        if not self.active_ or arr.shape[0] == 0:
            return np.array(arr, dtype=np.float64, copy=True)
        out = np.array(arr, dtype=np.float64, copy=True)
        for j, link in enumerate(self.link_kinds_):
            if link == "log":
                out[:, j] = np.exp(np.clip(arr[:, j], -_EXP_CLIP, _EXP_CLIP))
            elif link == "softplus":
                out[:, j] = _softplus_inverse(arr[:, j], float(self.scales_[j]))
            elif link == "logit":
                out[:, j] = expit(arr[:, j])
        return out

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted domain link transform into JSON metadata and float64 arrays."""
        if (
            not self.is_fitted_
            or self.floors_ is None
            or self.shifts_ is None
            or self.scales_ is None
        ):
            raise RuntimeError("Cannot serialize an unfitted DomainLinkTransform.")
        meta: dict[str, Any] = {
            "domain_mode": self.domain_mode,
            "feature_domains": list(self.feature_domains_),
            "link_kinds": list(self.link_kinds_),
            "active": self.active_,
        }
        arrays: dict[str, np.ndarray] = {
            "dom_floors": self.floors_,
            "dom_shifts": self.shifts_,
            "dom_scales": self.scales_,
        }
        return (meta, arrays)

    @classmethod
    def from_state(
        cls,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> DomainLinkTransform:
        """Reconstruct a fitted `DomainLinkTransform` from serialized state."""
        obj = cls(domain_mode=meta["domain_mode"])
        obj.feature_domains_ = list(meta["feature_domains"])
        if "link_kinds" in meta:
            obj.link_kinds_ = list(meta["link_kinds"])
        else:
            # Backward compatibility for models saved before softplus link_kinds were added
            dom_to_link: dict[FeatureDomain, _LinkKind] = {
                "none": "none",
                "positive": "log",
                "bounded": "logit",
                "nonnegative": "softplus",
            }
            obj.link_kinds_ = [dom_to_link[d] for d in obj.feature_domains_]
        obj.floors_ = np.asarray(arrays["dom_floors"], dtype=np.float64)
        obj.shifts_ = np.asarray(arrays["dom_shifts"], dtype=np.float64)
        if "dom_scales" in arrays:
            obj.scales_ = np.asarray(arrays["dom_scales"], dtype=np.float64)
        else:
            obj.scales_ = np.ones_like(obj.floors_, dtype=np.float64)
        obj.active_ = bool(meta["active"])
        obj.is_fitted_ = True
        return obj
