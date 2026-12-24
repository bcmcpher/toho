"""Harmonization diagnostics: site variance (`eta^2`), covariate-adjusted `eta^2`, covariance Frobenius distance, cross-validated site AUC, and biological preservation.

Provides `HarmonizationAudit` (structured report with `.to_dict()` and `.summary()`) and
`audit_harmonization()` for auditing raw vs. harmonized tabular features with cross-validated
site classifiers and biological covariate recovery checks (numeric Ridge `R^2`, binary LR ROC-AUC,
and multi-class macro-OVR ROC-AUC). Only the classifiers are cross-validated, not the harmonizer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from toho._scoring import (
    Fold,
    Split,
    class_probabilities,
    class_splits,
    macro_auc,
    make_folds,
    numeric_splits,
    ridge_predictions,
)
from toho.covariates import CovariateDesignEncoder, fit_covariate_effects

_EPS = 1e-8
_MAX_MULTICLASS_CATEGORIES = 20
_MIN_COVARIATE_N = 10  # rows, and subjects for a numeric covariate with grouped folds
MIN_SUBJECTS_PER_CLASS = 3

# Which rows the harmonizer was fitted on, relative to the audited rows.
FitScope = Literal["unspecified", "same_rows", "out_of_fold"]

_SCOPE_NOTES: dict[str, str] = {
    "unspecified": (
        "The harmonizer is not refitted in the folds. If it was fitted on these rows, "
        "the scores do not show how it performs on new data."
    ),
    "same_rows": (
        "The harmonizer was fitted on these same rows, so the scores do not show how it "
        "performs on new data."
    ),
    "out_of_fold": (
        "The harmonizer was refitted without the rows of each test fold. Eta^2 and covariance "
        "distance are means over the held-out folds. The site AUC (CV) is trained on harmonized "
        "training rows, so it does not show an offset that the maps leave in new rows. The AUC "
        "within held-out rows does."
    ),
}


def _mean_site_eta2(x: np.ndarray, sites: np.ndarray) -> float:
    """Compute mean one-way ANOVA eta^2 (fraction of variance explained by site) across features."""
    n = x.shape[0]
    if n < 2:
        return 0.0
    grand_mean = np.mean(x, axis=0)
    ss_tot = np.sum((x - grand_mean) ** 2, axis=0)
    ss_bet = np.zeros(x.shape[1], dtype=np.float64)
    for s in np.unique(sites):
        m = sites == s
        n_s = int(np.sum(m))
        if n_s > 0:
            mu_s = np.mean(x[m], axis=0)
            ss_bet += float(n_s) * (mu_s - grand_mean) ** 2
    valid = ss_tot > _EPS
    if not np.any(valid):
        return 0.0
    return float(np.mean(ss_bet[valid] / ss_tot[valid]))


def _mean_pairwise_cov_frob(x: np.ndarray, sites: np.ndarray) -> float:
    """Mean pairwise Frobenius distance between per-site sample covariances (pooled within-site SD scale).

    Scaling by the pooled within-site standard deviation prevents large raw between-site mean
    shifts from inflating the denominator and artificially shrinking raw covariance distances.
    """
    uniq_sites = sorted(np.unique(sites).tolist())
    centered_parts: list[np.ndarray] = []
    for s in uniq_sites:
        xs = x[sites == s]
        if xs.shape[0] >= 2:
            centered_parts.append(xs - np.mean(xs, axis=0, keepdims=True))
    if len(centered_parts) < 2:
        return 0.0

    pooled_centered = np.vstack(centered_parts)
    sd_within = np.std(pooled_centered, axis=0)
    sd_within = np.where(sd_within > _EPS, sd_within, 1.0)
    z = x / sd_within

    covs: list[np.ndarray] = []
    for s in uniq_sites:
        xs = z[sites == s]
        if xs.shape[0] >= 3:
            covs.append(np.atleast_2d(np.cov(xs, rowvar=False)))
    if len(covs) < 2:
        return 0.0
    dists: list[float] = []
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            dists.append(float(np.linalg.norm(covs[i] - covs[j], ord="fro")))
    return float(np.mean(dists)) if dists else 0.0


def _site_codes(sites: np.ndarray) -> np.ndarray:
    return np.asarray(np.unique(sites, return_inverse=True)[1], dtype=np.int64)


def _site_auc(folds: Sequence[Fold], y: np.ndarray, *, random_state: int) -> tuple[float, float]:
    """Out-of-fold ROC-AUC for predicting site, for logistic regression and random forest."""
    lr = class_probabilities(
        folds,
        y,
        lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state)
        ),
    )
    rf = class_probabilities(
        folds,
        y,
        lambda: make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state, n_jobs=1),
        ),
    )
    return (macro_auc(y, lr), macro_auc(y, rf))


def _covariate_target(series: pd.Series) -> tuple[str, np.ndarray, np.ndarray] | None:
    """Return the metric name, the mask of usable rows and their target, or None if not scorable."""
    valid = series.notna().to_numpy()
    if int(np.sum(valid)) < _MIN_COVARIATE_N:
        return None
    s_v = series.loc[valid]
    if pd.api.types.is_numeric_dtype(s_v.dtype) and s_v.nunique() > 2:
        return ("r2", valid, s_v.to_numpy(dtype=np.float64))
    levels, codes = np.unique(s_v.astype(str).to_numpy(dtype=object), return_inverse=True)
    if not 2 <= len(levels) <= _MAX_MULTICLASS_CATEGORIES:
        return None
    return ("auc" if len(levels) == 2 else "ovr_auc", valid, np.asarray(codes, dtype=np.int64))


def _covariate_score(metric: str, folds: Sequence[Fold], y: np.ndarray, *, random_state: int) -> float:
    """Out-of-fold ridge `R^2` for a numeric target, or logistic regression AUC for a categorical one."""
    if metric == "r2":
        return float(r2_score(y, ridge_predictions(folds, y)))
    probs = class_probabilities(
        folds,
        y,
        lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state)
        ),
    )
    return macro_auc(y, probs)


# For a metric, a mask of usable rows and their target: the folds with raw and harmonized features.
FoldChooser = Callable[[str, np.ndarray, np.ndarray], tuple[list[Fold], list[Fold]] | None]


def _score_covariates(
    df: pd.DataFrame,
    cols: Sequence[str],
    choose_folds: FoldChooser,
    *,
    random_state: int,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Score how well raw and harmonized features predict each column. Also list columns without folds."""
    scores: dict[str, dict[str, Any]] = {}
    unscored: list[str] = []
    for col in cols:
        target = _covariate_target(df[col]) if col in df.columns else None
        if target is None:
            continue
        metric, valid, y = target
        folds = choose_folds(metric, valid, y)
        raw: float | None = None
        harm: float | None = None
        if folds is None:
            unscored.append(col)
        else:
            raw = _covariate_score(metric, folds[0], y, random_state=random_state)
            harm = _covariate_score(metric, folds[1], y, random_state=random_state)
        scores[col] = {"metric": metric, "raw": raw, "harmonized": harm}
    return scores, unscored


def _unscored_message(col: str, metric: str, unit: str) -> str:
    needed = (
        f"{_MIN_COVARIATE_N} {unit}s"
        if metric == "r2"
        else f"{min_per_class(unit)} {unit}s in each category, and every category in each training fold"
    )
    return f"No score for {col!r}: folds that keep each {unit} together need at least {needed}."


def min_per_class(unit: str) -> int:
    """Smallest number of rows or subjects in each site or category for a cross-validated score."""
    return MIN_SUBJECTS_PER_CLASS if unit == "subject" else 2


def _resolve_batch_cols(df: pd.DataFrame, site_col: str | Sequence[str] | None) -> list[str]:
    """Return the batch columns in order. Raise if one is missing or has missing values."""
    if site_col is None:
        return []
    batch_cols = (
        [site_col] if isinstance(site_col, str) else list(dict.fromkeys(str(c) for c in site_col))
    )
    for bcol in batch_cols:
        if bcol not in df.columns:
            raise ValueError(f"site_col={bcol!r} not found in raw_df.")
        if bool(df[bcol].isna().any()):
            raise ValueError(f"site_col={bcol!r} in raw_df contains missing (NaN/None) values.")
    return batch_cols


def _resolve_groups(df: pd.DataFrame, subject_col: str | None) -> np.ndarray | None:
    """Return the subject of each row, or None. Raise if the column or a value is missing."""
    if subject_col is None:
        return None
    if subject_col not in df.columns:
        raise ValueError(f"subject_col={subject_col!r} not found in raw_df.")
    if bool(df[subject_col].isna().any()):
        raise ValueError(f"subject_col={subject_col!r} in raw_df contains missing (NaN/None) values.")
    return np.asarray(df[subject_col].astype(str).to_numpy())


def _adjustment_design(
    df: pd.DataFrame, covar_cols: Sequence[str] | None, spline_cols: Sequence[str] | None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Encode the covariates for adjusted `eta^2`. Return the design of complete rows and their mask."""
    present_covs = [c for c in (covar_cols or []) if c in df.columns]
    present_splines = [c for c in (spline_cols or []) if c in df.columns]
    adj_cols = list(dict.fromkeys(present_covs + present_splines))
    if not adj_cols:
        return (None, None)
    complete_mask = df[adj_cols].notna().all(axis=1).to_numpy()
    if int(np.sum(complete_mask)) < 3:
        return (None, complete_mask)
    sub_df = df.loc[complete_mask].reset_index(drop=True)
    encoder = CovariateDesignEncoder(covar_cols=present_covs, spline_cols=present_splines)
    return (encoder.fit_transform(sub_df), complete_mask)


@dataclass
class HarmonizationAudit:
    """Structured diagnostic report comparing raw vs. harmonized tabular features."""

    n_samples: int
    n_features: int
    n_sites: int
    min_site_n: int
    median_site_n: float
    site_counts: dict[str, int]
    mean_site_eta2_raw: float | None  # None only if a refit audit has no fold that can be scored
    mean_site_eta2_harmonized: float | None
    cov_frob_raw: float | None
    cov_frob_harmonized: float | None
    oos_site_lr_auc_raw: float | None = None
    oos_site_lr_auc_harmonized: float | None = None
    oos_site_rf_auc_raw: float | None = None
    oos_site_rf_auc_harmonized: float | None = None
    covar_preservation: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    mean_site_eta2_adjusted_raw: float | None = None
    mean_site_eta2_adjusted_harmonized: float | None = None
    batch_audits: dict[str, dict[str, Any]] = field(default_factory=dict)
    nuisance_attenuation: dict[str, dict[str, Any]] = field(default_factory=dict)
    cv_unit: Literal["row", "subject"] = "row"
    fit_scope: FitScope = "unspecified"
    # Refit audit only: classifiers that are trained and scored within the held-out rows of a fold.
    held_out_site_lr_auc_raw: float | None = None
    held_out_site_lr_auc_harmonized: float | None = None
    held_out_site_rf_auc_raw: float | None = None
    held_out_site_rf_auc_harmonized: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of all audit metrics."""
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_sites": self.n_sites,
            "min_site_n": self.min_site_n,
            "median_site_n": self.median_site_n,
            "site_counts": self.site_counts,
            "mean_site_eta2_raw": self.mean_site_eta2_raw,
            "mean_site_eta2_harmonized": self.mean_site_eta2_harmonized,
            "mean_site_eta2_adjusted_raw": self.mean_site_eta2_adjusted_raw,
            "mean_site_eta2_adjusted_harmonized": self.mean_site_eta2_adjusted_harmonized,
            "cov_frob_raw": self.cov_frob_raw,
            "cov_frob_harmonized": self.cov_frob_harmonized,
            "oos_site_lr_auc_raw": self.oos_site_lr_auc_raw,
            "oos_site_lr_auc_harmonized": self.oos_site_lr_auc_harmonized,
            "oos_site_rf_auc_raw": self.oos_site_rf_auc_raw,
            "oos_site_rf_auc_harmonized": self.oos_site_rf_auc_harmonized,
            "covar_preservation": self.covar_preservation,
            "batch_audits": self.batch_audits,
            "nuisance_attenuation": self.nuisance_attenuation,
            "cv_unit": self.cv_unit,
            "fit_scope": self.fit_scope,
            "held_out_site_lr_auc_raw": self.held_out_site_lr_auc_raw,
            "held_out_site_lr_auc_harmonized": self.held_out_site_lr_auc_harmonized,
            "held_out_site_rf_auc_raw": self.held_out_site_rf_auc_raw,
            "held_out_site_rf_auc_harmonized": self.held_out_site_rf_auc_harmonized,
            "warnings": self.warnings,
        }

    def summary(self) -> str:
        """Format a concise human-readable audit summary."""
        lines = [
            f"toho Harmonization Audit (N={self.n_samples}, P={self.n_features}, sites={self.n_sites}, "
            f"min_n={self.min_site_n}, median_n={self.median_site_n:.1f})",
        ]
        if self.n_sites > 0:
            if (
                self.mean_site_eta2_adjusted_raw is not None
                and self.mean_site_eta2_adjusted_harmonized is not None
            ):
                lines.append(
                    f"  Adj Site eta^2  : {self.mean_site_eta2_adjusted_raw:.4f} -> "
                    f"{self.mean_site_eta2_adjusted_harmonized:.4f}"
                )
            lines.append(
                f"  Mean Site eta^2 : {_fmt(self.mean_site_eta2_raw)} -> {_fmt(self.mean_site_eta2_harmonized)}"
            )
            lines.append(
                f"  Cov Frobenius   : {_fmt(self.cov_frob_raw)} -> {_fmt(self.cov_frob_harmonized)}"
            )
            if self.oos_site_lr_auc_raw is not None and self.oos_site_lr_auc_harmonized is not None:
                lines.append(
                    f"  Site LR AUC (CV): {self.oos_site_lr_auc_raw:.4f} -> {self.oos_site_lr_auc_harmonized:.4f}"
                )
            if self.oos_site_rf_auc_raw is not None and self.oos_site_rf_auc_harmonized is not None:
                lines.append(
                    f"  Site RF AUC (CV): {self.oos_site_rf_auc_raw:.4f} -> {self.oos_site_rf_auc_harmonized:.4f}"
                )
            for name, raw_auc, harm_auc in (
                ("LR", self.held_out_site_lr_auc_raw, self.held_out_site_lr_auc_harmonized),
                ("RF", self.held_out_site_rf_auc_raw, self.held_out_site_rf_auc_harmonized),
            ):
                if raw_auc is not None and harm_auc is not None:
                    lines.append(f"  Site {name} AUC within held-out rows: {raw_auc:.4f} -> {harm_auc:.4f}")
        for bcol, binfo in self.batch_audits.items():
            adj_str = ""
            if binfo.get("eta2_adjusted_raw") is not None and binfo.get("eta2_adjusted_harmonized") is not None:
                adj_str = (
                    f"adj_eta2={binfo['eta2_adjusted_raw']:.4f}->{binfo['eta2_adjusted_harmonized']:.4f}, "
                )
            lines.append(
                f"  Batch {bcol} (k={binfo['n_levels']}) : "
                f"{adj_str}eta2={_fmt(binfo['eta2_raw'])}->{_fmt(binfo['eta2_harmonized'])}, "
                f"covFrob={_fmt(binfo['cov_frob_raw'])}->{_fmt(binfo['cov_frob_harmonized'])}"
            )
        for col, info in self.nuisance_attenuation.items():
            raw_v = info.get("raw")
            harm_v = info.get("harmonized")
            if raw_v is not None and harm_v is not None:
                lines.append(
                    f"  Nuisance {col} ({info['metric']}) : {raw_v:.4f} -> {harm_v:.4f}"
                )
        for col, info in self.covar_preservation.items():
            raw_v = info.get("raw")
            harm_v = info.get("harmonized")
            if raw_v is not None and harm_v is not None:
                lines.append(
                    f"  Covariate {col} ({info['metric']}) : {raw_v:.4f} -> {harm_v:.4f}"
                )
        lines.append(f"  Scores (CV) keep each {self.cv_unit} in one fold. {_SCOPE_NOTES[self.fit_scope]}")
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "not computed" if value is None else f"{value:.4f}"


def _small_site_warnings(min_site_n: int) -> list[str]:
    messages: list[str] = []
    if min_site_n < 25:
        messages.append(
            f"Small-N site detected (min_site_n={min_site_n} < 25): pure double-shrinkage BW-OT "
            "(quantile_pre=False or 'auto') is recommended over unshrunk quantile pre-alignment."
        )
    if min_site_n < 5:
        messages.append(
            f"Ultra-small site detected (min_site_n={min_site_n} < 5): site covariance falls back "
            "completely to pooled global Ledoit-Wolf covariance (location-only alignment)."
        )
    return messages


def _audit_single_batch_level(
    x_raw: np.ndarray,
    x_harm: np.ndarray,
    sites: np.ndarray,
    c_mat: np.ndarray | None,
    complete_mask: np.ndarray | None,
) -> dict[str, Any]:
    uniq_sites, counts_arr = np.unique(sites, return_counts=True)
    eta2_raw = _mean_site_eta2(x_raw, sites)
    eta2_harm = _mean_site_eta2(x_harm, sites)
    cov_raw = _mean_pairwise_cov_frob(x_raw, sites)
    cov_harm = _mean_pairwise_cov_frob(x_harm, sites)

    eta2_adj_raw: float | None = None
    eta2_adj_harm: float | None = None
    if c_mat is not None and c_mat.shape[1] > 0 and complete_mask is not None:
        r_raw, _ = fit_covariate_effects(x_raw[complete_mask], sites[complete_mask], c_mat)
        r_harm, _ = fit_covariate_effects(x_harm[complete_mask], sites[complete_mask], c_mat)
        eta2_adj_raw = _mean_site_eta2(r_raw, sites[complete_mask])
        eta2_adj_harm = _mean_site_eta2(r_harm, sites[complete_mask])

    return {
        "n_levels": int(len(uniq_sites)),
        "min_n": int(np.min(counts_arr)) if len(counts_arr) > 0 else 0,
        "median_n": float(np.median(counts_arr)) if len(counts_arr) > 0 else 0.0,
        "counts": {str(s): int(c) for s, c in zip(uniq_sites, counts_arr, strict=True)},
        "eta2_raw": eta2_raw,
        "eta2_harmonized": eta2_harm,
        "eta2_adjusted_raw": eta2_adj_raw,
        "eta2_adjusted_harmonized": eta2_adj_harm,
        "cov_frob_raw": cov_raw,
        "cov_frob_harmonized": cov_harm,
    }


def audit_harmonization(
    raw_df: pd.DataFrame,
    harmonized_df: pd.DataFrame,
    feature_cols: Sequence[str],
    site_col: str | Sequence[str] | None = "site_id",
    covar_cols: Sequence[str] | None = None,
    *,
    spline_cols: Sequence[str] | None = None,
    nuisance_cols: Sequence[str] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    run_classifiers: bool = True,
    extra_warnings: Sequence[str] | None = None,
    subject_col: str | None = None,
    fit_scope: FitScope = "unspecified",
) -> HarmonizationAudit:
    """Audit site-effect removal, covariance alignment, nuisance attenuation, and biological preservation.

    Supports single-site (`str`), sequential multi-batch (`Sequence[str]`, populating per-level
    `batch_audits`), and site-ID-free continuous nuisance (`site_col=None`, `nuisance_cols=[...]`)
    tables.

    Set `subject_col` when a subject has more than one row. All rows of a subject then stay in one
    cross-validation fold. Otherwise the classifiers recognize subjects, and this appears as site
    signal. If there are too few subjects for a score, the score is None and a warning is added.

    `fit_scope="same_rows"` states in the report that the harmonizer was fitted on these rows.
    """
    if len(raw_df) != len(harmonized_df):
        raise ValueError(
            f"raw_df ({len(raw_df)} rows) and harmonized_df ({len(harmonized_df)} rows) must have the same length."
        )

    fcols = list(feature_cols)
    x_raw = raw_df[fcols].to_numpy(dtype=np.float64)
    x_harm = harmonized_df[fcols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x_raw)):
        raise ValueError("raw_df feature columns contain NaN or Inf values.")
    if not np.all(np.isfinite(x_harm)):
        raise ValueError("harmonized_df feature columns contain NaN or Inf values.")

    batch_cols = _resolve_batch_cols(raw_df, site_col)
    groups = _resolve_groups(raw_df, subject_col)
    cv_unit: Literal["row", "subject"] = "row" if groups is None else "subject"
    c_mat, complete_mask = _adjustment_design(raw_df, covar_cols, spline_cols)

    batch_audits: dict[str, dict[str, Any]] = {}
    audit_warnings = list(extra_warnings or [])

    if not batch_cols:
        n_sites = 0
        min_site_n = 0
        median_site_n = 0.0
        site_counts: dict[str, int] = {}
        eta2_raw = 0.0
        eta2_harm = 0.0
        eta2_adj_raw: float | None = None
        eta2_adj_harm: float | None = None
        cov_raw = 0.0
        cov_harm = 0.0
        lr_raw: float | None = None
        lr_harm: float | None = None
        rf_raw: float | None = None
        rf_harm: float | None = None
    else:
        per_col_info: dict[str, dict[str, Any]] = {}
        for bcol in batch_cols:
            s_arr = raw_df[bcol].astype(str).to_numpy()
            per_col_info[bcol] = _audit_single_batch_level(
                x_raw, x_harm, s_arr, c_mat, complete_mask
            )
        if len(batch_cols) > 1:
            batch_audits = {
                bcol: {k: v for k, v in info.items() if k != "counts"}
                for bcol, info in per_col_info.items()
            }
            # Pick finest-grained batch level (most unique levels) as primary summary column
            primary_col = max(batch_cols, key=lambda c: int(per_col_info[c]["n_levels"]))
        else:
            primary_col = batch_cols[0]

        pinfo = per_col_info[primary_col]
        sites = raw_df[primary_col].astype(str).to_numpy()
        n_sites = int(pinfo["n_levels"])
        min_site_n = int(pinfo["min_n"])
        median_site_n = float(pinfo["median_n"])
        site_counts = dict(pinfo["counts"])
        eta2_raw = float(pinfo["eta2_raw"])
        eta2_harm = float(pinfo["eta2_harmonized"])
        eta2_adj_raw = pinfo["eta2_adjusted_raw"]
        eta2_adj_harm = pinfo["eta2_adjusted_harmonized"]
        cov_raw = float(pinfo["cov_frob_raw"])
        cov_harm = float(pinfo["cov_frob_harmonized"])

        lr_raw = None
        lr_harm = None
        rf_raw = None
        rf_harm = None
        if run_classifiers:
            y_site = _site_codes(sites)
            splits = class_splits(
                y_site,
                groups=groups,
                min_count=min_per_class(cv_unit),
                n_splits=n_splits,
                random_state=random_state,
            )
            if splits is not None:
                lr_raw, rf_raw = _site_auc(make_folds(x_raw, splits), y_site, random_state=random_state)
                lr_harm, rf_harm = _site_auc(make_folds(x_harm, splits), y_site, random_state=random_state)
            elif groups is not None and n_sites >= 2:
                audit_warnings.append(
                    f"No site AUC for {primary_col!r}: subject-grouped folds need at least "
                    f"{MIN_SUBJECTS_PER_CLASS} subjects in each site, and every site in each training fold."
                )

        audit_warnings.extend(_small_site_warnings(min_site_n))

    def choose_folds(
        metric: str, valid: np.ndarray, y: np.ndarray
    ) -> tuple[list[Fold], list[Fold]] | None:
        g_v = None if groups is None else groups[valid]
        cv_splits: list[Split] | None
        if metric != "r2":
            cv_splits = class_splits(
                y,
                groups=g_v,
                min_count=min_per_class(cv_unit),
                n_splits=n_splits,
                random_state=random_state,
            )
        elif g_v is not None and len(np.unique(g_v)) < _MIN_COVARIATE_N:
            cv_splits = None
        else:
            cv_splits = numeric_splits(len(y), groups=g_v, n_splits=n_splits, random_state=random_state)
        if cv_splits is None:
            return None
        return (make_folds(x_raw[valid], cv_splits), make_folds(x_harm[valid], cv_splits))

    covar_pres, covar_none = _score_covariates(
        raw_df, covar_cols or [], choose_folds, random_state=random_state
    )
    nuis_atten, nuis_none = _score_covariates(
        raw_df, nuisance_cols or [], choose_folds, random_state=random_state
    )
    if groups is not None:
        metrics = {c: i["metric"] for c, i in [*covar_pres.items(), *nuis_atten.items()]}
        audit_warnings.extend(
            _unscored_message(c, metrics[c], cv_unit) for c in dict.fromkeys(covar_none + nuis_none)
        )

    return HarmonizationAudit(
        n_samples=int(x_raw.shape[0]),
        n_features=int(x_raw.shape[1]),
        n_sites=n_sites,
        min_site_n=min_site_n,
        median_site_n=median_site_n,
        site_counts=site_counts,
        mean_site_eta2_raw=eta2_raw,
        mean_site_eta2_harmonized=eta2_harm,
        cov_frob_raw=cov_raw,
        cov_frob_harmonized=cov_harm,
        oos_site_lr_auc_raw=lr_raw,
        oos_site_lr_auc_harmonized=lr_harm,
        oos_site_rf_auc_raw=rf_raw,
        oos_site_rf_auc_harmonized=rf_harm,
        covar_preservation=covar_pres,
        warnings=audit_warnings,
        mean_site_eta2_adjusted_raw=eta2_adj_raw,
        mean_site_eta2_adjusted_harmonized=eta2_adj_harm,
        batch_audits=batch_audits,
        nuisance_attenuation=nuis_atten,
        cv_unit=cv_unit,
        fit_scope=fit_scope,
    )
