"""Functional API: harmonize one table in one call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, overload

import pandas as pd

from toho.covariates import ConfoundedMode
from toho.diagnostics import HarmonizationAudit, audit_harmonization
from toho.domains import DomainMode
from toho.estimator import BatchOrderMode, MultibatchStrategy, RobustMode, TohoHarmonizer
from toho.longitudinal import LMESolverMode
from toho.nuisance import NuisanceAlphaMode
from toho.transport import CovShrinkageMode, MeanShrinkageMode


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
