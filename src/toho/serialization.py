"""The `.toho` file format of `TohoHarmonizer`: parameters, fitted values and schema versions.

A file is a pickle-free `.npz` archive. It holds arrays and one block of JSON metadata.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from toho.covariates import CovariateDesignEncoder
from toho.domains import DomainLinkTransform
from toho.longitudinal import LongitudinalLMEEffects
from toho.nuisance import ContinuousNuisanceModel, NuisanceAlphaMode
from toho.quantile import QuantileBarycenterMap
from toho.transport import BuresWassersteinMap

if TYPE_CHECKING:
    from toho.estimator import TohoHarmonizer

_SCHEMA_VERSION = "0.5.0"
_SUPPORTED_SCHEMA_MAJOR = 0
_MAX_SUPPORTED_SCHEMA_MINOR = 5
_META_KEY = "__toho_meta_json__"


def _check_schema_version(raw_version: Any) -> tuple[int, int, int]:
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


REQUIRED: Any = object()


@dataclass(frozen=True)
class ParamSpec:
    """How a `.toho` file stores one constructor parameter."""

    write: Callable[[Any], Any] = _same
    read: Callable[[Any], Any] = _same
    # The value for a file that an earlier version wrote without this parameter. It reproduces the
    # behavior of that version, so it can differ from the constructor default.
    if_missing: Any = REQUIRED


# One entry per constructor parameter, in file order. Add a new parameter here with `if_missing` set.
PARAM_SPECS: dict[str, ParamSpec] = {
    "feature_cols": ParamSpec(write=_names),
    "site_col": ParamSpec(write=_write_site_col),
    "covar_cols": ParamSpec(write=_names),
    "spline_cols": ParamSpec(write=_names),
    "nuisance_cols": ParamSpec(write=_names, if_missing=None),
    "nuisance_spline_cols": ParamSpec(write=_names, if_missing=None),
    "nuisance_ridge_alpha": ParamSpec(read=_read_ridge_alpha, if_missing="gcv"),
    "orthogonalize_nuisance": ParamSpec(read=bool, if_missing=True),
    "nuisance_clip_quantiles": ParamSpec(write=_names, read=_read_quantile_pair, if_missing=None),
    "nuisance_cv_groups": ParamSpec(if_missing=None),
    "batch_order": ParamSpec(if_missing="auto"),
    "batch_min_eta2": ParamSpec(read=float, if_missing=0.005),
    "multibatch_strategy": ParamSpec(if_missing="auto"),
    "batch_min_cov_relevance": ParamSpec(read=float, if_missing=0.15),
    "subject_col": ParamSpec(),
    "random_slope_col": ParamSpec(if_missing=None),
    "lme_solver": ParamSpec(if_missing="ridge_blup"),
    "quantile_pre": ParamSpec(),
    "quantile_auto_min_n": ParamSpec(read=int),
    "quantile_auto_min_skew": ParamSpec(read=float, if_missing=0.0),
    "n_quantiles": ParamSpec(read=int),
    "quantile_shrinkage_n0": ParamSpec(read=float),
    "cov_shrinkage": ParamSpec(),
    "mean_shrinkage": ParamSpec(if_missing="none"),
    "reference_site": ParamSpec(write=_write_str_or_mapping),
    "n_knots": ParamSpec(read=int),
    "ridge_alpha": ParamSpec(read=float),
    "barycenter_iter": ParamSpec(read=int),
    "heteroscedastic": ParamSpec(read=bool, if_missing=False),
    "scale_ridge_alpha": ParamSpec(read=float, if_missing=1.0),
    "scale_log_clip": ParamSpec(read=float, if_missing=2.0),
    "robust": ParamSpec(if_missing=False),
    "robust_huber_k": ParamSpec(read=float, if_missing=1.5),
    "domain_mode": ParamSpec(write=_write_str_or_mapping, if_missing="none"),
    "return_features_only": ParamSpec(read=bool),
    "on_confounded": ParamSpec(if_missing="error"),
    "fit_only_covar_cols": ParamSpec(write=_names, if_missing=None),
}


def read_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return constructor arguments from the `params` metadata of a `.toho` file."""
    return {
        name: spec.read(params[name] if spec.if_missing is REQUIRED else params.get(name, spec.if_missing))
        for name, spec in PARAM_SPECS.items()
    }


def model_to_state(
    model: TohoHarmonizer, prefix: str = ""
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Serialize a fitted `TohoHarmonizer` (single-stage or multi-batch) into metadata + arrays."""
    params_meta: dict[str, Any] = {
        name: spec.write(getattr(model, name)) for name, spec in PARAM_SPECS.items()
    }
    fitted_meta: dict[str, Any] = {
        "feature_cols_": model.feature_cols_,
        "n_features_in_": model.n_features_in_,
        "site_counts_": model.site_counts_,
        "quantile_active_": model.quantile_active_,
        "quantile_skew_excess_": model.quantile_skew_excess_,
        "use_longitudinal_": model.use_longitudinal_,
        "heteroscedastic_active_": model.heteroscedastic_active_,
        "nuisance_active_": model.nuisance_active_,
        "robust_active_": model.robust_active_,
        "robust_outlier_frac_": model.robust_outlier_frac_,
        "robust_max_z_": model.robust_max_z_,
        "domain_active_": model.domain_active_,
        "feature_domains_": list(model.feature_domains_),
        "has_site_": model.has_site_,
        "is_multibatch_": model.is_multibatch_,
        "multibatch_topology_": model.multibatch_topology_,
        "parent_cols_": model.parent_cols_,
        "leaf_site_col_": model.leaf_site_col_,
        "parent_cov_weights_": model.parent_cov_weights_,
        "batch_cov_relevances_": model.batch_cov_relevances_,
        "joint_batch_mean_cols_": model.joint_batch_mean_cols_,
        "batch_cols_": model.batch_cols_,
        "batch_order_": model.batch_order_,
        "batch_skipped_": model.batch_skipped_,
        "batch_skipped_levels_": model.batch_skipped_levels_,
        "batch_stage_cols_": model.batch_stage_cols_,
        "batch_stage_parent_cols_": model.batch_stage_parent_cols_,
        "batch_variance_history_": model.batch_variance_history_,
        "fit_warnings_": model.fit_warnings_,
        "has_beta": model.beta_ is not None,
    }

    dom_meta, dom_arrays = model.domain_link_.to_state()
    arrays: dict[str, np.ndarray] = {f"{prefix}{k}": v for k, v in dom_arrays.items()}
    if model.is_multibatch_ and model.multibatch_topology_ != "nested_hierarchical":
        stage_metas: list[dict[str, Any]] = []
        for idx, st in enumerate(model.batch_stages_):
            st_prefix = f"{prefix}stage_{idx}__"
            st_meta, st_arrays = model_to_state(st, prefix=st_prefix)
            stage_metas.append(st_meta)
            arrays.update(st_arrays)

        cov_meta_mb, cov_arrays_mb = model.covariate_encoder_.to_state()
        arrays.update({f"{prefix}mb_cov__{k}": v for k, v in cov_arrays_mb.items()})

        jbm_meta: dict[str, Any] | None = None
        if model.joint_batch_mean_model_ is not None:
            jbm_meta, jbm_arrays = model.joint_batch_mean_model_.to_state(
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

    cov_meta, cov_arrays = model.covariate_encoder_.to_state()
    bw_meta: dict[str, Any] | None = None
    bw_arrays: dict[str, np.ndarray] = {}
    if model.bw_map_ is not None:
        bw_meta, bw_arrays = model.bw_map_.to_state()

    raw_arrays: dict[str, np.ndarray] = {
        "resid_mean": model.resid_mean_,
        "resid_scale": model.resid_scale_,
    }
    raw_arrays.update(cov_arrays)
    raw_arrays.update(bw_arrays)

    if model.beta_ is not None:
        raw_arrays["beta"] = model.beta_

    fit_only_meta: dict[str, Any] | None = None
    if model.fit_only_encoder_ is not None and model.fit_only_beta_ is not None:
        fit_only_meta, fit_only_arrays = model.fit_only_encoder_.to_state()
        raw_arrays.update({f"fit_only__{k}": v for k, v in fit_only_arrays.items()})
        raw_arrays["fit_only__beta"] = model.fit_only_beta_

    nuis_meta: dict[str, Any] | None = None
    if model.nuisance_active_ and model.nuisance_model_ is not None:
        nuis_meta, nuis_arrays = model.nuisance_model_.to_state(prefix="nuis_")
        raw_arrays.update(nuis_arrays)

    q_meta: dict[str, Any] | None = None
    if model.quantile_active_ and model.quantile_map_ is not None:
        q_meta, q_arrays = model.quantile_map_.to_state()
        raw_arrays.update(q_arrays)

    lme_meta: dict[str, Any] | None = None
    if model.use_longitudinal_ and model.lme_ is not None:
        assert model.long_mu_ is not None and model.long_sd_ is not None
        lme_meta, lme_arrays = model.lme_.to_state()
        raw_arrays.update(lme_arrays)
        raw_arrays["long_mu"] = model.long_mu_
        raw_arrays["long_sd"] = model.long_sd_

    scale_meta: dict[str, Any] | None = None
    if (
        model.heteroscedastic_active_
        and model.scale_beta_ is not None
        and model.scale_target_intercept_ is not None
    ):
        scale_sites = sorted(model.scale_site_offsets_.keys())
        scale_meta = {"site_names": scale_sites}
        raw_arrays["scale_beta"] = model.scale_beta_
        raw_arrays["scale_target_intercept"] = model.scale_target_intercept_
        raw_arrays["scale_site_offsets"] = np.stack(
            [model.scale_site_offsets_[s] for s in scale_sites], axis=0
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


def model_from_state(
    cls: type[TohoHarmonizer],
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
    prefix: str = "",
) -> TohoHarmonizer:
    """Reconstruct a fitted `TohoHarmonizer` from deserialized metadata + arrays."""
    obj = cls(**read_params(meta["params"]))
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
            model_from_state(cls, st_meta, arrays, prefix=f"{prefix}stage_{idx}__")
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


def write_model(model: TohoHarmonizer, path: Path) -> None:
    """Write a fitted model to a compressed archive."""
    meta, arrays = model_to_state(model)
    arrays[_META_KEY] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    # Write via binary handle so numpy does not auto-append `.npz` to `.toho` filenames
    with path.open("wb") as fh:
        np.savez_compressed(fh, **arrays)  # type: ignore[arg-type]


def read_model(cls: type[TohoHarmonizer], path: Path) -> TohoHarmonizer:
    """Read a model from an archive that `write_model()` wrote, also in an earlier version."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}
    if _META_KEY not in arrays:
        raise ValueError(f"Invalid or corrupted toho model archive {path}: missing metadata.")
    meta = json.loads(bytes(arrays[_META_KEY].tolist()).decode("utf-8"))
    _check_schema_version(meta.get("schema_version"))
    return model_from_state(cls, meta, arrays)
