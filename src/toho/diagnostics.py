"""Harmonization diagnostics: site variance (`eta^2`), covariate-adjusted `eta^2`, covariance Frobenius distance, OOS site AUC, and biological preservation.

Provides `HarmonizationAudit` (structured report with `.to_dict()` and `.summary()`) and
`audit_harmonization()` for auditing raw vs. harmonized tabular features with strict
out-of-sample site classifiers and biological covariate recovery checks (numeric Ridge `R^2`,
binary LR ROC-AUC, and multi-class macro-OVR ROC-AUC).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from toho.covariates import CovariateDesignEncoder, fit_covariate_effects

_EPS = 1e-8
_MAX_MULTICLASS_CATEGORIES = 20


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


def _oos_site_auc(
    x: np.ndarray,
    sites: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[float | None, float | None]:
    """Compute stratified K-fold OOS macro-OVR ROC-AUC for predicting site via LR and RF."""
    uniq, counts = np.unique(sites, return_counts=True)
    if len(uniq) < 2:
        return (None, None)
    eff_splits = min(int(n_splits), int(np.min(counts)))
    if eff_splits < 2:
        return (None, None)

    label_map = {s: i for i, s in enumerate(uniq)}
    y = np.array([label_map[s] for s in sites], dtype=np.int64)
    n_classes = len(uniq)

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
    probs_lr = np.zeros((len(y), n_classes), dtype=np.float64)
    probs_rf = np.zeros((len(y), n_classes), dtype=np.float64)

    for tr_idx, te_idx in skf.split(x, y):
        sc = StandardScaler()
        x_tr = sc.fit_transform(x[tr_idx])
        x_te = sc.transform(x[te_idx])

        lr = LogisticRegression(max_iter=1000, random_state=random_state)
        lr.fit(x_tr, y[tr_idx])
        probs_lr[te_idx] = lr.predict_proba(x_te)

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=random_state,
            n_jobs=1,
        )
        rf.fit(x_tr, y[tr_idx])
        probs_rf[te_idx] = rf.predict_proba(x_te)

    if n_classes == 2:
        auc_lr = float(roc_auc_score(y, probs_lr[:, 1]))
        auc_rf = float(roc_auc_score(y, probs_rf[:, 1]))
    else:
        auc_lr = float(roc_auc_score(y, probs_lr, multi_class="ovr", average="macro"))
        auc_rf = float(roc_auc_score(y, probs_rf, multi_class="ovr", average="macro"))
    return (auc_lr, auc_rf)


def _oos_covariate_score(
    x: np.ndarray,
    series: pd.Series,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[str, float | None]:
    """Evaluate OOS biological signal preservation (Ridge R^2 for numeric, LR AUC for binary)."""
    valid_mask = series.notna().to_numpy()
    if int(np.sum(valid_mask)) < 10:
        return ("skipped", None)
    x_v = x[valid_mask]
    s_v = series.loc[valid_mask]

    if pd.api.types.is_numeric_dtype(s_v.dtype) and s_v.nunique() > 2:
        y = s_v.to_numpy(dtype=np.float64)
        # Deterministic K-fold via modulo after seeded shuffle
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(len(y))
        folds = np.array_split(perm, min(n_splits, len(y) // 2))
        preds = np.empty_like(y)
        for fold in folds:
            tr_mask = np.ones(len(y), dtype=bool)
            tr_mask[fold] = False
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_v[tr_mask])
            x_te = sc.transform(x_v[fold])
            reg = Ridge(alpha=10.0)
            reg.fit(x_tr, y[tr_mask])
            preds[fold] = reg.predict(x_te)
        return ("r2", float(r2_score(y, preds)))

    uniq = sorted(s_v.astype(str).unique().tolist())
    n_classes = len(uniq)
    if n_classes == 2:
        y_bin = (s_v.astype(str).to_numpy() == uniq[1]).astype(np.int64)
        min_c = int(min(np.sum(y_bin == 0), np.sum(y_bin == 1)))
        eff_splits = min(n_splits, min_c)
        if eff_splits < 2:
            return ("auc", None)
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
        probs = np.zeros(len(y_bin), dtype=np.float64)
        for tr_idx, te_idx in skf.split(x_v, y_bin):
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_v[tr_idx])
            x_te = sc.transform(x_v[te_idx])
            clf = LogisticRegression(max_iter=1000, random_state=random_state)
            clf.fit(x_tr, y_bin[tr_idx])
            probs[te_idx] = clf.predict_proba(x_te)[:, 1]
        return ("auc", float(roc_auc_score(y_bin, probs)))

    if 2 < n_classes <= _MAX_MULTICLASS_CATEGORIES:
        label_map = {val: idx for idx, val in enumerate(uniq)}
        y_cat = np.array([label_map[v] for v in s_v.astype(str).to_numpy()], dtype=np.int64)
        _, counts = np.unique(y_cat, return_counts=True)
        eff_splits = min(n_splits, int(np.min(counts)))
        if eff_splits < 2:
            return ("ovr_auc", None)
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
        probs_mc = np.zeros((len(y_cat), n_classes), dtype=np.float64)
        for tr_idx, te_idx in skf.split(x_v, y_cat):
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_v[tr_idx])
            x_te = sc.transform(x_v[te_idx])
            clf = LogisticRegression(max_iter=1000, random_state=random_state)
            clf.fit(x_tr, y_cat[tr_idx])
            probs_mc[te_idx] = clf.predict_proba(x_te)
        return (
            "ovr_auc",
            float(roc_auc_score(y_cat, probs_mc, multi_class="ovr", average="macro")),
        )

    return ("skipped", None)


@dataclass
class HarmonizationAudit:
    """Structured diagnostic report comparing raw vs. harmonized tabular features."""

    n_samples: int
    n_features: int
    n_sites: int
    min_site_n: int
    median_site_n: float
    site_counts: dict[str, int]
    mean_site_eta2_raw: float
    mean_site_eta2_harmonized: float
    cov_frob_raw: float
    cov_frob_harmonized: float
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
            "warnings": self.warnings,
        }

    def summary(self) -> str:
        """Format a concise human-readable audit summary."""
        lines = [
            f"toho Harmonization Audit (N={self.n_samples}, P={self.n_features}, sites={self.n_sites}, "
            f"min_n={self.min_site_n}, median_n={self.median_site_n:.1f})",
        ]
        if self.n_sites > 0:
            lines.append(
                f"  Mean Site eta^2 : {self.mean_site_eta2_raw:.4f} -> {self.mean_site_eta2_harmonized:.4f}"
            )
            if (
                self.mean_site_eta2_adjusted_raw is not None
                and self.mean_site_eta2_adjusted_harmonized is not None
            ):
                lines.append(
                    f"  Adj Site eta^2  : {self.mean_site_eta2_adjusted_raw:.4f} -> "
                    f"{self.mean_site_eta2_adjusted_harmonized:.4f}"
                )
            lines.append(
                f"  Cov Frobenius   : {self.cov_frob_raw:.4f} -> {self.cov_frob_harmonized:.4f}"
            )
            if self.oos_site_lr_auc_raw is not None and self.oos_site_lr_auc_harmonized is not None:
                lines.append(
                    f"  OOS Site LR AUC : {self.oos_site_lr_auc_raw:.4f} -> {self.oos_site_lr_auc_harmonized:.4f}"
                )
            if self.oos_site_rf_auc_raw is not None and self.oos_site_rf_auc_harmonized is not None:
                lines.append(
                    f"  OOS Site RF AUC : {self.oos_site_rf_auc_raw:.4f} -> {self.oos_site_rf_auc_harmonized:.4f}"
                )
        for bcol, binfo in self.batch_audits.items():
            adj_str = ""
            if binfo.get("eta2_adjusted_raw") is not None and binfo.get("eta2_adjusted_harmonized") is not None:
                adj_str = (
                    f", adj_eta2={binfo['eta2_adjusted_raw']:.4f}->{binfo['eta2_adjusted_harmonized']:.4f}"
                )
            lines.append(
                f"  Batch {bcol} (k={binfo['n_levels']}) : "
                f"eta2={binfo['eta2_raw']:.4f}->{binfo['eta2_harmonized']:.4f}"
                f"{adj_str}, covFrob={binfo['cov_frob_raw']:.4f}->{binfo['cov_frob_harmonized']:.4f}"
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
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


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
) -> HarmonizationAudit:
    """Audit site-effect removal, covariance alignment, nuisance attenuation, and biological preservation.

    Supports single-site (`str`), sequential multi-batch (`Sequence[str]`, populating per-level
    `batch_audits`), and site-ID-free continuous nuisance (`site_col=None`, `nuisance_cols=[...]`)
    tables.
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

    # Resolve site_col into ordered batch column list
    batch_cols: list[str]
    if site_col is None:
        batch_cols = []
    elif isinstance(site_col, str):
        batch_cols = [site_col]
    else:
        batch_cols = list(dict.fromkeys(str(c) for c in site_col))

    for bcol in batch_cols:
        if bcol not in raw_df.columns:
            raise ValueError(f"site_col={bcol!r} not found in raw_df.")
        if bool(raw_df[bcol].isna().any()):
            raise ValueError(f"site_col={bcol!r} in raw_df contains missing (NaN/None) values.")

    # Encode biological covariates once for adjusted eta^2
    present_covs = [c for c in (covar_cols or []) if c in raw_df.columns]
    present_splines = [c for c in (spline_cols or []) if c in raw_df.columns]
    adj_cols = list(dict.fromkeys(present_covs + present_splines))
    c_mat: np.ndarray | None = None
    complete_mask: np.ndarray | None = None
    if adj_cols:
        complete_mask = raw_df[adj_cols].notna().all(axis=1).to_numpy()
        if int(np.sum(complete_mask)) >= 3:
            sub_df = raw_df.loc[complete_mask].reset_index(drop=True)
            c_mat = CovariateDesignEncoder(
                covar_cols=present_covs,
                spline_cols=present_splines,
            ).fit_transform(sub_df)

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
            lr_raw, rf_raw = _oos_site_auc(x_raw, sites, n_splits=n_splits, random_state=random_state)
            lr_harm, rf_harm = _oos_site_auc(x_harm, sites, n_splits=n_splits, random_state=random_state)

        if min_site_n < 25:
            audit_warnings.append(
                f"Small-N site detected (min_site_n={min_site_n} < 25): pure double-shrinkage BW-OT "
                "(quantile_pre=False or 'auto') is recommended over unshrunk quantile pre-alignment."
            )
        if min_site_n < 5:
            audit_warnings.append(
                f"Ultra-small site detected (min_site_n={min_site_n} < 5): site covariance falls back "
                "completely to pooled global Ledoit-Wolf covariance (location-only alignment)."
            )

    covar_pres: dict[str, dict[str, Any]] = {}
    for col in covar_cols or []:
        if col not in raw_df.columns:
            continue
        metric_r, score_r = _oos_covariate_score(
            x_raw, raw_df[col], n_splits=n_splits, random_state=random_state
        )
        _, score_h = _oos_covariate_score(
            x_harm, raw_df[col], n_splits=n_splits, random_state=random_state
        )
        if metric_r != "skipped":
            covar_pres[col] = {"metric": metric_r, "raw": score_r, "harmonized": score_h}

    nuis_atten: dict[str, dict[str, Any]] = {}
    for col in nuisance_cols or []:
        if col not in raw_df.columns:
            continue
        metric_r, score_r = _oos_covariate_score(
            x_raw, raw_df[col], n_splits=n_splits, random_state=random_state
        )
        _, score_h = _oos_covariate_score(
            x_harm, raw_df[col], n_splits=n_splits, random_state=random_state
        )
        if metric_r != "skipped":
            nuis_atten[col] = {"metric": metric_r, "raw": score_r, "harmonized": score_h}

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
    )
