"""Monotonic domain-preserving link warps for constrained neuroimaging/omics feature domains.

Provides `DomainLinkTransform`: a strictly train-fitted, pickle-free per-feature monotonic link
layer mapping constrained feature spaces into unconstrained real space prior to harmonization
and back into their physical domains afterward:
- `"none"`: identity (unconstrained real-valued features).
- `"positive"`: `log(x)` <-> `exp(y)` for strictly positive measurements (volumes, cortical
  thickness, surface area, diffusivity, radiomics) — strictly positive output and exact inverse.
- `"bounded"`: `logit(x)` <-> `expit(y)` for `(0, 1)` ratios (FA, tissue fractions) — strictly
  bounded output and exact inverse.
- `"nonnegative"`: `log(x + shift)` <-> `max(0, exp(y) - shift)` for zero-inflated non-negative
  features (`x >= 0`, e.g., lesion loads) — strictly non-negative output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from scipy.special import expit

FeatureDomain = Literal["none", "positive", "bounded", "nonnegative"]
DomainMode = Literal["none", "auto", "positive", "bounded", "nonnegative"] | Mapping[str, FeatureDomain]

_VALID_FEATURE_DOMAINS: frozenset[str] = frozenset({"none", "positive", "bounded", "nonnegative"})
_BOUNDED_EPS = 1e-6
_EXP_CLIP = 500.0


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


class DomainLinkTransform:
    """Per-feature monotonic link transformation preserving physical feature domains.

    Parameters
    ----------
    domain_mode : {"none", "auto", "positive", "bounded", "nonnegative"} or Mapping[str, FeatureDomain]
        - `"none"`: identity transform on all features.
        - `"auto"`: infers per-feature domain (`"none"`, `"positive"`, `"bounded"`, `"nonnegative"`)
          strictly from training feature ranges.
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
        self.floors_: np.ndarray | None = None
        self.shifts_: np.ndarray | None = None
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
        floors = np.full(n_p, 1e-12, dtype=np.float64)
        shifts = np.zeros(n_p, dtype=np.float64)

        for j in range(n_p):
            col = arr[:, j]
            if isinstance(self.domain_mode, Mapping):
                dom: FeatureDomain = self.domain_mode.get(names[j], "none")
            elif self.domain_mode == "auto":
                dom = _detect_feature_domain(col)
            else:
                dom = self.domain_mode

            if dom == "positive":
                if float(np.min(col)) <= 0.0:
                    raise ValueError(
                        f"Feature {names[j]!r} has non-positive values (min={float(np.min(col)):.4g}) "
                        f"incompatible with domain='positive'; use 'nonnegative' or 'none'."
                    )
                min_pos = float(np.min(col))
                floors[j] = max(1e-12, 1e-6 * min_pos)
            elif dom == "bounded":
                c_min = float(np.min(col))
                c_max = float(np.max(col))
                if c_min < 0.0 or c_max > 1.0:
                    raise ValueError(
                        f"Feature {names[j]!r} has values outside [0, 1] "
                        f"([{c_min:.4g}, {c_max:.4g}]) incompatible with domain='bounded'."
                    )
            elif dom == "nonnegative":
                if float(np.min(col)) < 0.0:
                    raise ValueError(
                        f"Feature {names[j]!r} has negative values (min={float(np.min(col)):.4g}) "
                        f"incompatible with domain='nonnegative'."
                    )
                pos = col[col > 0.0]
                scale_pos = float(np.median(pos)) if len(pos) > 0 else 1.0
                shifts[j] = max(1e-6, 0.05 * scale_pos)
                floors[j] = 1e-12

            domains.append(dom)

        self.feature_domains_ = domains
        self.floors_ = floors
        self.shifts_ = shifts
        self.active_ = any(d != "none" for d in domains)
        self.is_fitted_ = True
        return self

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Map constrained feature values into unconstrained real space."""
        if not self.is_fitted_ or self.floors_ is None or self.shifts_ is None:
            raise RuntimeError("DomainLinkTransform must be fitted before forward().")
        arr = np.asarray(x, dtype=np.float64)
        if not self.active_ or arr.shape[0] == 0:
            return np.array(arr, dtype=np.float64, copy=True)
        out = np.array(arr, dtype=np.float64, copy=True)
        for j, dom in enumerate(self.feature_domains_):
            if dom == "positive":
                out[:, j] = np.log(np.maximum(arr[:, j], self.floors_[j]))
            elif dom == "bounded":
                p_clip = np.clip(arr[:, j], _BOUNDED_EPS, 1.0 - _BOUNDED_EPS)
                out[:, j] = np.log(p_clip / (1.0 - p_clip))
            elif dom == "nonnegative":
                out[:, j] = np.log(np.maximum(arr[:, j], 0.0) + self.shifts_[j])
        return out

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Map unconstrained real-space values back onto their physical domains."""
        if not self.is_fitted_ or self.floors_ is None or self.shifts_ is None:
            raise RuntimeError("DomainLinkTransform must be fitted before inverse().")
        arr = np.asarray(y, dtype=np.float64)
        if not self.active_ or arr.shape[0] == 0:
            return np.array(arr, dtype=np.float64, copy=True)
        out = np.array(arr, dtype=np.float64, copy=True)
        for j, dom in enumerate(self.feature_domains_):
            if dom == "positive":
                out[:, j] = np.exp(np.clip(arr[:, j], -_EXP_CLIP, _EXP_CLIP))
            elif dom == "bounded":
                out[:, j] = expit(arr[:, j])
            elif dom == "nonnegative":
                out[:, j] = np.maximum(
                    0.0, np.exp(np.clip(arr[:, j], -_EXP_CLIP, _EXP_CLIP)) - self.shifts_[j]
                )
        return out

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize fitted domain link transform into JSON metadata and float64 arrays."""
        if not self.is_fitted_ or self.floors_ is None or self.shifts_ is None:
            raise RuntimeError("Cannot serialize an unfitted DomainLinkTransform.")
        meta: dict[str, Any] = {
            "domain_mode": self.domain_mode,
            "feature_domains": list(self.feature_domains_),
            "active": self.active_,
        }
        arrays: dict[str, np.ndarray] = {
            "dom_floors": self.floors_,
            "dom_shifts": self.shifts_,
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
        obj.floors_ = np.asarray(arrays["dom_floors"], dtype=np.float64)
        obj.shifts_ = np.asarray(arrays["dom_shifts"], dtype=np.float64)
        obj.active_ = bool(meta["active"])
        obj.is_fitted_ = True
        return obj
