"""Comprehensive `toho`-only stress triage across all 21 simulation presets and real datasets on disk.

Usage:
    .venv/bin/python -m benchmarks.triage_toho --part sim
    .venv/bin/python -m benchmarks.triage_toho --part real
    .venv/bin/python -m benchmarks.triage_toho --part all --out benchmarks/triage_results.json

Real datasets are read from the directory in the `TOHO_BENCH_DATA` environment variable.
The default is `../data`, next to the repository root.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks.metrics import centered_truth_r2
from toho import TohoHarmonizer, TohoRegimeWarning
from toho.simulation import SimulatedCohort, list_simulation_presets, simulate_cohort

_DEFAULT_DATA_ROOT = pathlib.Path(__file__).resolve().parents[2] / "data"
DATA_ROOT = pathlib.Path(os.environ.get("TOHO_BENCH_DATA") or _DEFAULT_DATA_ROOT)


# ---------------------------------------------------------------------------
# Shared metric helpers
# ---------------------------------------------------------------------------


def _check_run_paths(out: str | None, *, needs_data: bool) -> pathlib.Path | None:
    """Fail before any long computation if the data root is missing, and create the output folder."""
    if needs_data and not DATA_ROOT.is_dir():
        raise SystemExit(f"Real datasets not found at {DATA_ROOT}; set TOHO_BENCH_DATA.")
    if out is None:
        return None
    out_path = pathlib.Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def _write_json(out_path: pathlib.Path | None, payload: dict[str, Any]) -> None:
    if out_path is not None:
        out_path.write_text(json.dumps(payload, indent=2, default=str))


def _true_r2(x_pred: np.ndarray, x_true: np.ndarray) -> float:
    """Pooled, uncentered R^2. Use only when the truth fixes the absolute offset and units are comparable."""
    ss_res = float(np.sum((x_pred - x_true) ** 2))
    ss_tot = float(np.sum((x_true - np.mean(x_true, axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _anchored_truth_r2(x_pred: np.ndarray, x_true: np.ndarray, offset: np.ndarray) -> float:
    """Mean per-feature R^2 after removing a global offset estimated on other (seen-site) rows.

    Centering unseen sites on themselves would hide a uniform failure to harmonize them.
    """
    ss_res = np.sum((x_pred - offset - x_true) ** 2, axis=0)
    ss_tot = np.sum((x_true - np.mean(x_true, axis=0)) ** 2, axis=0)
    valid = ss_tot > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(1.0 - ss_res[valid] / ss_tot[valid]))


def _oos_class_probs(
    x: np.ndarray,
    y: np.ndarray,
    make_clf: Callable[[], Any],
    *,
    groups: np.ndarray | None,
    min_count: int,
    seed: int,
) -> np.ndarray | None:
    """Out-of-fold class probabilities; `groups` keeps all rows of one subject in the same fold.

    `y` holds codes 0..K-1. Returns None if a class has fewer than `min_count` rows (or groups).
    """
    n_classes = int(np.max(y)) + 1
    if groups is None:
        smallest = int(np.min(np.bincount(y)))
    else:
        smallest = min(len(np.unique(groups[y == k])) for k in range(n_classes))
    if n_classes < 2 or smallest < min_count:
        return None
    n_splits = min(5, smallest)
    if groups is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x, y)
    else:
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x, y, groups)
    probs = np.zeros((len(y), n_classes), dtype=np.float64)
    for tr, te in splits:
        clf = make_clf()
        clf.fit(x[tr], y[tr])
        # A grouped training fold can lack a class, so align columns by label.
        probs[np.ix_(te, clf.classes_)] = clf.predict_proba(x[te])
    return probs


def _macro_auc(y: np.ndarray, probs: np.ndarray | None) -> float:
    if probs is None:
        return float("nan")
    if probs.shape[1] == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    return float(np.mean([roc_auc_score(y == k, probs[:, k]) for k in range(probs.shape[1])]))


def _site_eta2(x: np.ndarray, sites: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    grand = np.mean(x_arr, axis=0)
    ss_tot = np.sum((x_arr - grand) ** 2, axis=0)
    ss_bet = np.zeros(x_arr.shape[1], dtype=np.float64)
    for s in np.unique(sites):
        mask = sites == s
        if np.sum(mask) > 0:
            diff = np.mean(x_arr[mask], axis=0) - grand
            ss_bet += float(np.sum(mask)) * (diff**2)
    valid = ss_tot > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(ss_bet[valid] / ss_tot[valid]))


def _site_rf_auc(
    x: np.ndarray, sites: np.ndarray, *, groups: np.ndarray | None = None, seed: int = 42
) -> float:
    y = np.asarray(pd.Categorical(sites).codes, dtype=np.int64)
    probs = _oos_class_probs(
        x,
        y,
        lambda: RandomForestClassifier(n_estimators=80, max_depth=6, random_state=seed, n_jobs=-1),
        groups=groups,
        min_count=3,
        seed=seed,
    )
    return _macro_auc(y, probs)


def _site_cov_dispersion(x: np.ndarray, sites: np.ndarray) -> float:
    """Weighted Frobenius dispersion of per-site correlation/standardized covariances."""
    x_std = (x - np.mean(x, axis=0)) / np.maximum(np.std(x, axis=0), 1e-8)
    covs: list[np.ndarray] = []
    weights: list[float] = []
    for s in np.unique(sites):
        xs = x_std[sites == s]
        if len(xs) >= 5:
            covs.append(np.cov(xs, rowvar=False))
            weights.append(float(len(xs)))
    if len(covs) < 2:
        return float("nan")
    w = np.asarray(weights) / np.sum(weights)
    mean_cov = sum(wi * ci for wi, ci in zip(w, covs, strict=True))
    return float(
        np.sqrt(sum(wi * float(np.sum((ci - mean_cov) ** 2)) for wi, ci in zip(w, covs, strict=True)))
    )


def _cov_frob_vs_true(x_harm: np.ndarray, x_true: np.ndarray, sites: np.ndarray) -> float:
    """Mean Frobenius error between per-site harmonized covariance and per-site true covariance."""
    errs: list[float] = []
    for s in np.unique(sites):
        m = sites == s
        if np.sum(m) >= 5:
            ch = np.cov(x_harm[m], rowvar=False)
            ct = np.cov(x_true[m], rowvar=False)
            errs.append(float(np.linalg.norm(ch - ct, ord="fro")))
    return float(np.mean(errs)) if errs else float("nan")


def _oos_ridge_r2(x: np.ndarray, y: np.ndarray, *, groups: np.ndarray | None = None, seed: int = 42) -> float:
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(y_arr)
    x_v, y_v = x[mask], y_arr[mask]
    if len(y_v) < 15:
        return float("nan")
    preds = np.zeros_like(y_v)
    if groups is not None:
        g_v = groups[mask]
        n_splits = min(5, len(np.unique(g_v)))
        cv = GroupKFold(n_splits=n_splits)
        splits = list(cv.split(x_v, y_v, g_v))
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y_v))
        folds = np.array_split(idx, 5)
        splits = [(np.concatenate([folds[j] for j in range(5) if j != i]), folds[i]) for i in range(5)]
    for tr, te in splits:
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(x_v[tr], y_v[tr])
        preds[te] = model.predict(x_v[te])
    return float(r2_score(y_v, preds))


def _oos_logreg_auc(
    x: np.ndarray, y_raw: np.ndarray, *, groups: np.ndarray | None = None, seed: int = 42
) -> float:
    valid = np.asarray(pd.notna(y_raw))
    y = np.asarray(pd.Categorical(y_raw[valid]).codes, dtype=np.int64)
    probs = _oos_class_probs(
        x[valid],
        y,
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        groups=None if groups is None else groups[valid],
        min_count=5,
        seed=seed,
    )
    return _macro_auc(y, probs)


def _fit_eval_toho(
    harm: TohoHarmonizer,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, float, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        t0 = time.perf_counter()
        harm.fit(train_df)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        harm_te = harm.transform(test_df)
        inv_te = harm.inverse_transform(harm_te)
    assert isinstance(harm_te, pd.DataFrame)
    assert isinstance(inv_te, pd.DataFrame)
    inv_err = float(
        np.max(
            np.abs(
                inv_te[feature_cols].to_numpy(dtype=np.float64)
                - test_df[feature_cols].to_numpy(dtype=np.float64)
            )
        )
    )
    return (harm_te[feature_cols].to_numpy(dtype=np.float64), fit_ms, inv_err)


# ---------------------------------------------------------------------------
# Part A: 21-preset simulation sweep
# ---------------------------------------------------------------------------


def _eval_sim_model(
    cohort: SimulatedCohort,
    label: str,
    x_harm_te: np.ndarray,
    *,
    fit_ms: float = 0.0,
    inv_err: float = 0.0,
    x_harm_unseen: np.ndarray | None = None,
) -> dict[str, Any]:
    sites_te = cohort.test_df["site_id"].to_numpy()
    xt_te = cohort.x_true_test
    groups = cohort.test_df[cohort.subject_col].to_numpy() if cohort.subject_col is not None else None
    row: dict[str, Any] = {
        "preset": cohort.name,
        "model": label,
        "true_R2": centered_truth_r2(x_harm_te, xt_te),
        "site_eta2": _site_eta2(x_harm_te, sites_te),
        "site_rf_auc": _site_rf_auc(x_harm_te, sites_te, groups=groups),
        "cov_frob": _cov_frob_vs_true(x_harm_te, xt_te, sites_te),
        "fit_ms": fit_ms,
        "inv_err": inv_err,
    }
    if "age" in cohort.test_df.columns:
        row["age_R2"] = _oos_ridge_r2(x_harm_te, cohort.test_df["age"].to_numpy(), groups=groups)
    if "sex" in cohort.test_df.columns:
        row["sex_AUC"] = _oos_logreg_auc(x_harm_te, cohort.test_df["sex"].to_numpy(), groups=groups)
    if "dx_group" in cohort.test_df.columns:
        row["dx_AUC"] = _oos_logreg_auc(x_harm_te, cohort.test_df["dx_group"].to_numpy(), groups=groups)
    elif "dx" in cohort.test_df.columns:
        row["dx_AUC"] = _oos_logreg_auc(x_harm_te, cohort.test_df["dx"].to_numpy(), groups=groups)

    # Preset-specific diagnostics
    meta = cohort.metadata
    if meta.get("domain") == "mixed_constrained":
        pos_idx = meta["pos_indices"]
        bnd_idx = meta["bnd_indices"]
        zi_idx = meta["zi_indices"]
        viol_pos = float(np.mean(x_harm_te[:, pos_idx] <= 0.0))
        viol_bnd = float(np.mean((x_harm_te[:, bnd_idx] < 0.0) | (x_harm_te[:, bnd_idx] > 1.0)))
        viol_zi = float(np.mean(x_harm_te[:, zi_idx] < 0.0))
        row["domain_viol"] = (viol_pos + viol_bnd + viol_zi) / 3.0
    if "clean_feature_cols" in meta:
        clean_idx = [cohort.feature_cols.index(c) for c in meta["clean_feature_cols"]]
        aff_idx = [cohort.feature_cols.index(c) for c in meta["affected_feature_cols"]]
        x_raw_te = cohort.test_df[cohort.feature_cols].to_numpy(dtype=np.float64)
        sd_true = np.maximum(np.std(xt_te[:, clean_idx], axis=0), 1e-8)
        row["clean_drift_rmse"] = float(
            np.sqrt(np.mean(((x_harm_te[:, clean_idx] - x_raw_te[:, clean_idx]) / sd_true) ** 2))
        )
        row["aff_R2"] = centered_truth_r2(x_harm_te[:, aff_idx], xt_te[:, aff_idx])
    if "qc_outlier_mask_test" in meta:
        qc_mask = np.asarray(meta["qc_outlier_mask_test"], dtype=bool)
        clean_rows = ~np.any(qc_mask, axis=1) if qc_mask.ndim > 1 else ~qc_mask
        if np.sum(clean_rows) > 10:
            row["clean_rows_R2"] = centered_truth_r2(x_harm_te[clean_rows], xt_te[clean_rows])
    if "subtype_test" in meta:
        row["subtype_AUC"] = _oos_logreg_auc(x_harm_te, meta["subtype_test"], groups=groups)
    if cohort.unseen_df is not None and cohort.x_true_unseen is not None and x_harm_unseen is not None:
        offset = np.mean(x_harm_te - xt_te, axis=0)
        row["unseen_R2"] = _anchored_truth_r2(x_harm_unseen, cohort.x_true_unseen, offset)
    if cohort.spec.design == "longitudinal_crossed" and cohort.subject_col is not None:
        # 1-NN cross-scanner subject fingerprinting
        subjs = cohort.test_df[cohort.subject_col].to_numpy()
        x_n = x_harm_te / np.maximum(np.linalg.norm(x_harm_te, axis=1, keepdims=True), 1e-8)
        sim = x_n @ x_n.T
        hits = 0
        total = 0
        for i in range(len(subjs)):
            mask = sites_te != sites_te[i]
            if np.any(mask):
                cand = np.where(mask)[0]
                best = cand[int(np.argmax(sim[i, cand]))]
                hits += int(subjs[best] == subjs[i])
                total += 1
        row["fingerprint_1nn"] = hits / max(1, total)
    if (
        cohort.spec.design in ("longitudinal_nested", "longitudinal_upgrades")
        and cohort.subject_col is not None
    ):
        # Subject-level slope correlation vs ground truth
        subjs = cohort.test_df[cohort.subject_col].to_numpy()
        times = cohort.test_df["time"].to_numpy(dtype=np.float64)
        slp_h, slp_t = [], []
        for s_id in np.unique(subjs):
            m = subjs == s_id
            if np.sum(m) >= 2:
                t_s = times[m] - np.mean(times[m])
                denom = float(np.sum(t_s**2))
                if denom > 1e-8:
                    slp_h.append((t_s @ (x_harm_te[m] - np.mean(x_harm_te[m], axis=0))) / denom)
                    slp_t.append((t_s @ (xt_te[m] - np.mean(xt_te[m], axis=0))) / denom)
        if slp_h:
            a, b = np.asarray(slp_h).ravel(), np.asarray(slp_t).ravel()
            row["slope_corr"] = float(np.corrcoef(a, b)[0, 1])
    return row


def run_simulation_triage(seeds: list[int]) -> list[dict[str, Any]]:
    presets = list_simulation_presets()
    all_rows: list[dict[str, Any]] = []

    for preset in presets:
        per_model_runs: dict[str, list[dict[str, Any]]] = {}
        for seed in seeds:
            cohort = simulate_cohort(preset, seed=seed)
            fcols = cohort.feature_cols
            x_raw_te = cohort.test_df[fcols].to_numpy(dtype=np.float64)
            x_raw_unseen = (
                cohort.unseen_df[fcols].to_numpy(dtype=np.float64) if cohort.unseen_df is not None else None
            )

            # Ground truth reference + Raw
            per_model_runs.setdefault("true_oracle", []).append(
                _eval_sim_model(
                    cohort,
                    "true_oracle",
                    cohort.x_true_test,
                    x_harm_unseen=cohort.x_true_unseen,
                )
            )
            per_model_runs.setdefault("raw", []).append(
                _eval_sim_model(
                    cohort,
                    "raw",
                    x_raw_te,
                    x_harm_unseen=x_raw_unseen,
                )
            )

            base_kwargs: dict[str, Any] = {
                "site_col": "site_id",
                "feature_cols": fcols,
                "covar_cols": list(cohort.covar_cols),
                "spline_cols": list(cohort.spline_cols),
            }

            configs: list[tuple[str, dict[str, Any]]] = [
                ("bw_ot_auto", dict(base_kwargs)),
                ("bw_ot_pure", {**base_kwargs, "quantile_pre": False}),
                ("bw_ot_sq", {**base_kwargs, "quantile_pre": True}),
                ("bw_ot_ls", {**base_kwargs, "heteroscedastic": True}),
            ]
            if cohort.name == "constrained_domains":
                configs.append(("bw_ot_domain", {**base_kwargs, "domain_mode": "auto"}))
            if cohort.name == "dirty_qc":
                configs.append(("bw_ot_nonrob", {**base_kwargs, "robust": False}))

            if cohort.subject_col is not None:
                long_kw = {
                    **base_kwargs,
                    "subject_col": cohort.subject_col,
                    "random_slope_col": cohort.random_slope_col,
                }
                configs.append(("bw_ot_long", long_kw))

            if cohort.nuisance_cols:
                configs.append(
                    (
                        "p31_iqm_only",
                        {
                            "site_col": None,
                            "feature_cols": fcols,
                            "covar_cols": list(cohort.covar_cols),
                            "spline_cols": list(cohort.spline_cols),
                            "nuisance_cols": list(cohort.nuisance_cols),
                            "nuisance_spline_cols": list(cohort.nuisance_cols),
                        },
                    )
                )
                configs.append(
                    (
                        "p31_hybrid",
                        {
                            **base_kwargs,
                            "nuisance_cols": list(cohort.nuisance_cols),
                            "nuisance_spline_cols": list(cohort.nuisance_cols),
                        },
                    )
                )

            if "vendor_col" in cohort.metadata and "coil_col" not in cohort.metadata:
                configs.append(
                    (
                        "p32_hier",
                        {
                            **base_kwargs,
                            "site_col": [cohort.metadata["vendor_col"], "site_id"],
                        },
                    )
                )

            if "coil_col" in cohort.metadata:
                configs.append(
                    (
                        "p32_crossed",
                        {
                            **base_kwargs,
                            "site_col": [
                                "site_id",
                                cohort.metadata["vendor_col"],
                                cohort.metadata["coil_col"],
                            ],
                        },
                    )
                )
                configs.append(
                    (
                        "p32_seq",
                        {
                            **base_kwargs,
                            "site_col": [
                                "site_id",
                                cohort.metadata["vendor_col"],
                                cohort.metadata["coil_col"],
                            ],
                            "multibatch_strategy": "sequential",
                        },
                    )
                )

            for m_name, kw in configs:
                harm = TohoHarmonizer(**kw)
                xh_te, fit_ms, inv_err = _fit_eval_toho(harm, cohort.train_df, cohort.test_df, fcols)
                xh_unseen: np.ndarray | None = None
                if cohort.unseen_df is not None:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", TohoRegimeWarning)
                            df_u = harm.transform(cohort.unseen_df)
                        assert isinstance(df_u, pd.DataFrame)
                        xh_unseen = df_u[fcols].to_numpy(dtype=np.float64)
                    except ValueError:
                        xh_unseen = None
                per_model_runs.setdefault(m_name, []).append(
                    _eval_sim_model(
                        cohort,
                        m_name,
                        xh_te,
                        fit_ms=fit_ms,
                        inv_err=inv_err,
                        x_harm_unseen=xh_unseen,
                    )
                )

        # Average across seeds
        for m_name, runs in per_model_runs.items():
            agg: dict[str, Any] = {"preset": preset, "model": m_name}
            keys = [k for k in runs[0] if k not in ("preset", "model")]
            for k in keys:
                vals = [r[k] for r in runs if k in r and r[k] is not None and np.isfinite(r[k])]
                agg[k] = float(np.mean(vals)) if vals else None
            all_rows.append(agg)

    return all_rows


# ---------------------------------------------------------------------------
# Part B: Real aggregated neuroimaging datasets on disk
# ---------------------------------------------------------------------------


def _load_abide_freesurfer(modality: str = "thickness") -> tuple[pd.DataFrame, list[str], list[str]]:
    """Join ABIDE-I FreeSurfer 6 morphometry + phenotypic + MRIQC IQMs + scanner vendor."""
    pheno = pd.read_csv(DATA_ROOT / "external_cohorts/abide1/abide_phenotypic.csv")
    mriqc = pd.read_csv(DATA_ROOT / "external_cohorts/abide1/abide_mriqc_ratings.tsv", sep="\t")
    scan = pd.read_csv(DATA_ROOT / "external_cohorts/abide1/abide_scan_parameters.tsv", sep="\t")

    # Parse vendor mapping from scan_parameters table
    vendor_row = scan.loc[scan.iloc[:, 0] == "Vendor"].iloc[0]
    site_to_vendor: dict[str, str] = {}
    for col in scan.columns[1:]:
        v = str(vendor_row[col]).strip()
        if not v or v == "nan":
            continue
        col_norm = col.upper().strip()
        if col_norm == "CALTEC":
            col_norm = "CALTECH"
        vendor = v.split()[0].upper()
        vendor = {"PHILLIPS": "PHILIPS"}.get(vendor, vendor)
        if vendor not in {"GE", "PHILIPS", "SIEMENS"}:
            raise ValueError(f"Unknown scanner vendor {v!r} for ABIDE site {col!r}")
        site_to_vendor[col_norm] = vendor

    if modality == "thickness":
        lh = pd.read_csv(
            DATA_ROOT / "external_cohorts/abide1_freesurfer6/lh.aparc_table_thickness.tsv", sep="\t"
        )
        rh = pd.read_csv(
            DATA_ROOT / "external_cohorts/abide1_freesurfer6/rh.aparc_table_thickness.tsv", sep="\t"
        )
        lh = lh.rename(columns={lh.columns[0]: "FILE_ID"})
        rh = rh.rename(columns={rh.columns[0]: "FILE_ID"})
        f_lh = [
            c
            for c in lh.columns
            if c.startswith("lh_") and c.endswith("_thickness") and "MeanThickness" not in c
        ]
        f_rh = [
            c
            for c in rh.columns
            if c.startswith("rh_") and c.endswith("_thickness") and "MeanThickness" not in c
        ]
        morph = lh[["FILE_ID", *f_lh]].merge(rh[["FILE_ID", *f_rh]], on="FILE_ID", how="inner")
        fcols = f_lh + f_rh
    elif modality == "volume":
        lh = pd.read_csv(
            DATA_ROOT / "external_cohorts/abide1_freesurfer6/lh.aparc_table_volume.tsv", sep="\t"
        )
        rh = pd.read_csv(
            DATA_ROOT / "external_cohorts/abide1_freesurfer6/rh.aparc_table_volume.tsv", sep="\t"
        )
        lh = lh.rename(columns={lh.columns[0]: "FILE_ID"})
        rh = rh.rename(columns={rh.columns[0]: "FILE_ID"})
        f_lh = [c for c in lh.columns if c.startswith("lh_") and c.endswith("_volume")]
        f_rh = [c for c in rh.columns if c.startswith("rh_") and c.endswith("_volume")]
        morph = lh[["FILE_ID", *f_lh]].merge(rh[["FILE_ID", *f_rh]], on="FILE_ID", how="inner")
        fcols = f_lh + f_rh
    elif modality == "aseg":
        aseg = pd.read_csv(DATA_ROOT / "external_cohorts/abide1_freesurfer6/aseg_table.tsv", sep="\t")
        aseg = aseg.rename(columns={aseg.columns[0]: "FILE_ID"})
        cand = [c for c in aseg.columns[1:] if pd.api.types.is_numeric_dtype(aseg[c])]
        # Keep non-constant, non-zero-dominated volumetric ROIs
        fcols = [c for c in cand if float(aseg[c].std()) > 1e-6 and float((aseg[c] > 0).mean()) > 0.95]
        morph = aseg[["FILE_ID", *fcols]].copy()
    else:
        raise ValueError(f"Unknown ABIDE modality: {modality}")

    pheno_clean = pheno[["SUB_ID", "FILE_ID", "SITE_ID", "AGE_AT_SCAN", "SEX", "DX_GROUP"]].copy()
    pheno_clean["AGE_AT_SCAN"] = pd.to_numeric(pheno_clean["AGE_AT_SCAN"], errors="coerce")
    pheno_clean = pheno_clean.dropna(subset=["FILE_ID", "SITE_ID", "AGE_AT_SCAN", "SEX", "DX_GROUP"])
    pheno_clean = pheno_clean[pheno_clean["FILE_ID"] != "no_filename"]

    df = morph.merge(pheno_clean, on="FILE_ID", how="inner")

    # Pure acquisition MRIQC IQMs (excluding tissue volume fractions icvs_* which leak anatomy)
    iqm_candidates = [
        "cjv",
        "cnr",
        "efc",
        "fber",
        "fwhm_avg",
        "qi_1",
        "qi_2",
        "snr_csf",
        "snr_gm",
        "snr_wm",
        "snr_total",
        "inu_med",
        "inu_range",
        "wm2max",
    ]
    iqm_cols = [c for c in iqm_candidates if c in mriqc.columns]
    mriqc_sub = mriqc[["subject_id", "rater_1", "rater_2", "rater_3", *iqm_cols]].drop_duplicates(
        subset=["subject_id"]
    )
    df = df.merge(mriqc_sub, left_on="SUB_ID", right_on="subject_id", how="inner")

    # Compute consensus QC fail flag (any rater == -1)
    r_cols = ["rater_1", "rater_2", "rater_3"]
    df["qc_fail"] = (df[r_cols].min(axis=1) < 0).astype(int)
    df["site_id"] = df["SITE_ID"].astype(str)
    df["vendor"] = df["site_id"].map(lambda s: site_to_vendor.get(s.upper(), "OTHER"))
    df["age"] = df["AGE_AT_SCAN"].astype(float)
    df["sex"] = df["SEX"].map({1: "M", 2: "F"}).astype(str)
    df["dx"] = df["DX_GROUP"].map({1: "ASD", 2: "HC"}).astype(str)

    # Drop any rows with non-finite feature or IQM values
    df = df.dropna(subset=[*fcols, *iqm_cols, "age", "sex", "dx", "site_id"]).reset_index(drop=True)
    return (df, fcols, iqm_cols)


def _load_ixi_synthseg() -> tuple[pd.DataFrame, list[str], list[str]]:
    v1 = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/ixi/vol.csv")
    q1 = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/ixi/qc.csv")
    v2 = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/ixi_add144/vol.csv")
    q2 = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/ixi_add144/qc.csv")
    vol = pd.concat([v1, v2], ignore_index=True).drop_duplicates(subset=["subject"])
    qc = pd.concat([q1, q2], ignore_index=True).drop_duplicates(subset=["subject"])
    pheno = pd.read_csv(DATA_ROOT / "external_cohorts/ixi/IXI.csv").drop_duplicates(subset=["IXI_ID"])

    fcols = [c for c in vol.columns if c != "subject" and float(vol[c].std()) > 1e-6]
    qc_cols = [c for c in qc.columns if c != "subject"]
    qc_renamed = qc.rename(columns={c: f"qc_{c}" for c in qc_cols})
    qc_cols_ren = [f"qc_{c}" for c in qc_cols]

    df = vol.merge(qc_renamed, on="subject", how="inner")
    # Parse IXI017-Guys-0698-T1 -> IXI_ID=17, site_id=Guys
    parsed = df["subject"].str.extract(r"^IXI(\d+)-([A-Za-z]+)-")
    df["IXI_ID"] = pd.to_numeric(parsed[0], errors="coerce")
    df["site_id"] = parsed[1].astype(str)
    df = df.merge(pheno[["IXI_ID", "AGE", "SEX_ID (1=m, 2=f)"]], on="IXI_ID", how="inner")
    df["age"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["sex"] = df["SEX_ID (1=m, 2=f)"].map({1: "M", 2: "F"})
    df = df.dropna(subset=[*fcols, *qc_cols_ren, "age", "sex", "site_id"]).reset_index(drop=True)
    return (df, fcols, qc_cols_ren)


def _load_mrart_synthseg() -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    vol = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/mrart/vol.csv")
    qc = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/mrart/qc.csv")
    mriqc = pd.read_csv(DATA_ROOT / "mrart/derivatives/mriqc/group_T1w.tsv", sep="\t")
    scores = pd.read_csv(DATA_ROOT / "mrart/derivatives/scores.tsv", sep="\t")
    part = pd.read_csv(DATA_ROOT / "mrart/bids/participants.tsv", sep="\t")

    fcols = [c for c in vol.columns if c != "subject" and float(vol[c].std()) > 1e-6]
    qc_cols = [c for c in qc.columns if c != "subject"]
    qc_ren = qc.rename(columns={c: f"qc_{c}" for c in qc_cols})
    qc_cols_ren = [f"qc_{c}" for c in qc_cols]

    iqm_candidates = ["cjv", "cnr", "efc", "fber", "fwhm_avg", "qi_1", "snr_total", "inu_med"]
    iqm_cols = [c for c in iqm_candidates if c in mriqc.columns]

    df = vol.merge(qc_ren, on="subject", how="inner")
    df = df.merge(mriqc[["bids_name", *iqm_cols]], left_on="subject", right_on="bids_name", how="inner")
    df = df.merge(scores, left_on="subject", right_on="bids_name", how="inner", suffixes=("", "_sc"))
    parsed = df["subject"].str.extract(r"^(sub-\d+)_acq-([a-z0-9]+)_T1w$")
    df["participant_id"] = parsed[0]
    df["acq"] = parsed[1]
    df = df.merge(part, on="participant_id", how="inner")
    df = df.dropna(subset=[*fcols, *iqm_cols, *qc_cols_ren, "age", "sex", "acq"]).reset_index(drop=True)
    return (df, fcols, iqm_cols, qc_cols_ren)


def _load_oasis2_synthseg() -> tuple[pd.DataFrame, list[str], list[str]]:
    vol = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/oasis2/vol.csv")
    qc = pd.read_csv(DATA_ROOT / "external_derivatives/synthseg/oasis2/qc.csv")
    demo = pd.read_csv(DATA_ROOT / "external_cohorts/oasis2/oasis_longitudinal_demographics.csv")

    fcols = [c for c in vol.columns if c != "subject" and float(vol[c].std()) > 1e-6]
    qc_cols = [c for c in qc.columns if c != "subject"]
    qc_ren = qc.rename(columns={c: f"qc_{c}" for c in qc_cols})
    qc_cols_ren = [f"qc_{c}" for c in qc_cols]

    df = vol.merge(qc_ren, on="subject", how="inner")
    df = df.merge(demo, left_on="subject", right_on="MRI ID", how="inner")
    df["subject_id"] = df["Subject ID"].astype(str)
    df["age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["sex"] = df["M/F"].astype(str)
    df["dx"] = df["Group"].astype(str)
    df = df.dropna(subset=[*fcols, *qc_cols_ren, "age", "sex", "dx"]).reset_index(drop=True)
    return (df, fcols, qc_cols_ren)


def _eval_real_cv(
    df: pd.DataFrame,
    fcols: list[str],
    site_col: str,
    configs: list[tuple[str, dict[str, Any]]],
    *,
    bio_targets: dict[str, str],  # col -> "reg" | "clf"
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """5-fold stratified OOS harmonization evaluation on real multi-site data."""
    y_site = pd.Categorical(df[site_col]).codes
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(cv.split(df, y_site))

    results: list[dict[str, Any]] = []
    # Raw baseline
    x_raw = df[fcols].to_numpy(dtype=np.float64)
    raw_row: dict[str, Any] = {
        "model": "raw",
        "site_eta2": _site_eta2(x_raw, df[site_col].to_numpy()),
        "site_rf_auc": _site_rf_auc(x_raw, df[site_col].to_numpy(), seed=seed),
        "site_cov_disp": _site_cov_dispersion(x_raw, df[site_col].to_numpy()),
        "neg_viol_frac": float(np.mean(x_raw < 0.0)),
        "fit_ms": 0.0,
        "inv_err": 0.0,
    }
    for col, kind in bio_targets.items():
        if kind == "reg":
            raw_row[f"{col}_R2"] = _oos_ridge_r2(x_raw, df[col].to_numpy(), seed=seed)
        else:
            raw_row[f"{col}_AUC"] = _oos_logreg_auc(x_raw, df[col].to_numpy(), seed=seed)
    results.append(raw_row)

    for m_name, kw in configs:
        x_oos = np.zeros_like(x_raw)
        fit_times: list[float] = []
        inv_errs: list[float] = []
        for tr_idx, te_idx in splits:
            tr_df = df.iloc[tr_idx].reset_index(drop=True)
            te_df = df.iloc[te_idx].reset_index(drop=True)
            harm = TohoHarmonizer(**kw)
            xh, fms, ierr = _fit_eval_toho(harm, tr_df, te_df, fcols)
            x_oos[te_idx] = xh
            fit_times.append(fms)
            inv_errs.append(ierr)

        row: dict[str, Any] = {
            "model": m_name,
            "site_eta2": _site_eta2(x_oos, df[site_col].to_numpy()),
            "site_rf_auc": _site_rf_auc(x_oos, df[site_col].to_numpy(), seed=seed),
            "site_cov_disp": _site_cov_dispersion(x_oos, df[site_col].to_numpy()),
            "neg_viol_frac": float(np.mean(x_oos < 0.0)),
            "fit_ms": float(np.mean(fit_times)),
            "inv_err": float(np.max(inv_errs)),
        }
        for col, kind in bio_targets.items():
            if kind == "reg":
                row[f"{col}_R2"] = _oos_ridge_r2(x_oos, df[col].to_numpy(), seed=seed)
            else:
                row[f"{col}_AUC"] = _oos_logreg_auc(x_oos, df[col].to_numpy(), seed=seed)
        results.append(row)

    return results


def _eval_qc_training_impact(
    df: pd.DataFrame,
    fcols: list[str],
    configs: list[tuple[str, dict[str, Any]]],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on all scans vs QC-passing scans only, and score both on the same QC-passing test scans."""
    n_clean = df.loc[df["qc_fail"] == 0, "site_id"].value_counts()
    df = df.loc[df["site_id"].isin(n_clean[n_clean >= 10].index)].reset_index(drop=True)
    clean = np.flatnonzero(df["qc_fail"].to_numpy() == 0)
    failed = np.flatnonzero(df["qc_fail"].to_numpy() != 0)
    df_clean = df.iloc[clean].reset_index(drop=True)
    sites = df_clean["site_id"].to_numpy()

    def _score(label: str, trained_on: str, x: np.ndarray) -> dict[str, Any]:
        return {
            "model": label,
            "trained_on": trained_on,
            "site_eta2": _site_eta2(x, sites),
            "site_rf_auc": _site_rf_auc(x, sites, seed=seed),
            "site_cov_disp": _site_cov_dispersion(x, sites),
            "age_R2": _oos_ridge_r2(x, df_clean["age"].to_numpy(), seed=seed),
            "sex_AUC": _oos_logreg_auc(x, df_clean["sex"].to_numpy(), seed=seed),
            "dx_AUC": _oos_logreg_auc(x, df_clean["dx"].to_numpy(), seed=seed),
        }

    clean_splits = list(
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df_clean, sites)
    )
    # Split failed scans too, so each training fold keeps the QC-fail rate of the full data.
    failed_splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(failed))
    rows = [_score("raw", "none", df_clean[fcols].to_numpy(dtype=np.float64))]
    for m_name, kw in configs:
        for trained_on in ("all", "clean_only"):
            x_oos = np.zeros((len(df_clean), len(fcols)), dtype=np.float64)
            for (tr, te), (f_tr, _) in zip(clean_splits, failed_splits, strict=True):
                tr_idx = clean[tr]
                if trained_on == "all":
                    tr_idx = np.sort(np.concatenate([tr_idx, failed[f_tr]]))
                x_oos[te], _, _ = _fit_eval_toho(
                    TohoHarmonizer(**kw),
                    df.iloc[tr_idx].reset_index(drop=True),
                    df_clean.iloc[te].reset_index(drop=True),
                    fcols,
                )
            rows.append(_score(m_name, trained_on, x_oos))
    return {
        "n_clean_rows": len(clean),
        "n_failed_rows": len(failed),
        "n_sites": int(df_clean["site_id"].nunique()),
        "cv_results": rows,
    }


def _eval_abide_unseen_sites(df: pd.DataFrame, fcols: list[str], iqm_cols: list[str]) -> list[dict[str, Any]]:
    """Leave-sites-out zero-shot evaluation on ABIDE-I (held-out sites from known vendors)."""
    # Hold out 4 sites whose vendors appear in the training set (Siemens, Philips, GE)
    v_counts = df.groupby("vendor")["site_id"].nunique()
    eligible_vendors = set(v_counts[v_counts >= 3].index) - {"OTHER"}
    held_out_sites: list[str] = []
    for v in sorted(eligible_vendors):
        sites_v = sorted(df.loc[df["vendor"] == v, "site_id"].unique())
        held_out_sites.append(sites_v[-1])
        if len(sites_v) >= 5:
            held_out_sites.append(sites_v[-2])
    held_out = set(held_out_sites)
    tr_df = df.loc[~df["site_id"].isin(held_out)].reset_index(drop=True)
    te_df = df.loc[df["site_id"].isin(held_out)].reset_index(drop=True)
    x_raw_te = te_df[fcols].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = [
        {
            "model": "raw_unseen",
            "n_unseen_sites": len(held_out),
            "n_unseen_rows": len(te_df),
            "site_eta2": _site_eta2(x_raw_te, te_df["site_id"].to_numpy()),
            "site_rf_auc": _site_rf_auc(x_raw_te, te_df["site_id"].to_numpy()),
            "site_cov_disp": _site_cov_dispersion(x_raw_te, te_df["site_id"].to_numpy()),
            "age_R2": _oos_ridge_r2(x_raw_te, te_df["age"].to_numpy()),
            "sex_AUC": _oos_logreg_auc(x_raw_te, te_df["sex"].to_numpy()),
            "dx_AUC": _oos_logreg_auc(x_raw_te, te_df["dx"].to_numpy()),
        }
    ]
    configs: list[tuple[str, dict[str, Any]]] = [
        (
            "p32_hier_zeroshot",
            {
                "site_col": ["vendor", "site_id"],
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
            },
        ),
        (
            "p31_iqm_zeroshot",
            {
                "site_col": None,
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "nuisance_cols": iqm_cols,
                "nuisance_spline_cols": iqm_cols[:6],
            },
        ),
        (
            "p31_p32_hier_iqm_zeroshot",
            {
                "site_col": ["vendor", "site_id"],
                "feature_cols": fcols,
                "covar_cols": ["age", "sex", "dx"],
                "spline_cols": ["age"],
                "nuisance_cols": iqm_cols,
                "nuisance_spline_cols": iqm_cols[:6],
            },
        ),
    ]
    for m_name, kw in configs:
        harm = TohoHarmonizer(**kw)
        xh, fms, _ = _fit_eval_toho(harm, tr_df, te_df, fcols)
        rows.append(
            {
                "model": m_name,
                "n_unseen_sites": len(held_out),
                "n_unseen_rows": len(te_df),
                "site_eta2": _site_eta2(xh, te_df["site_id"].to_numpy()),
                "site_rf_auc": _site_rf_auc(xh, te_df["site_id"].to_numpy()),
                "site_cov_disp": _site_cov_dispersion(xh, te_df["site_id"].to_numpy()),
                "age_R2": _oos_ridge_r2(xh, te_df["age"].to_numpy()),
                "sex_AUC": _oos_logreg_auc(xh, te_df["sex"].to_numpy()),
                "dx_AUC": _oos_logreg_auc(xh, te_df["dx"].to_numpy()),
                "fit_ms": fms,
            }
        )
    return rows


def _eval_mrart_motion(
    df: pd.DataFrame, fcols: list[str], iqm_cols: list[str], qc_cols: list[str]
) -> list[dict[str, Any]]:
    """Leave-subjects-out evaluation of motion artifact removal against paired motion-free `standard` scans."""
    # Ground truth per subject = their `standard` scan
    std_map = df.loc[df["acq"] == "standard"].set_index("participant_id")[fcols]
    # Keep subjects with all 3 scans
    counts = df.groupby("participant_id")["acq"].nunique()
    valid_subs = sorted(counts[counts == 3].index)
    df_v = df.loc[df["participant_id"].isin(valid_subs)].reset_index(drop=True)
    x_raw = df_v[fcols].to_numpy(dtype=np.float64)
    x_std_gt = std_map.loc[df_v["participant_id"]].to_numpy(dtype=np.float64)
    is_motion = (df_v["acq"] != "standard").to_numpy()
    is_std = ~is_motion

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_v, groups=df_v["participant_id"]))

    def _score_mrart(label: str, x_pred: np.ndarray, fit_ms: float = 0.0) -> dict[str, Any]:
        # Standardize features by standard-scan SD so all ROIs contribute equally regardless of volume scale
        sd_ref = np.maximum(np.std(x_std_gt[is_std], axis=0), 1e-6)
        motion_z_rmse = float(np.sqrt(np.mean(((x_pred[is_motion] - x_std_gt[is_motion]) / sd_ref) ** 2)))
        std_drift_z = float(np.sqrt(np.mean(((x_pred[is_std] - x_std_gt[is_std]) / sd_ref) ** 2)))
        # Cross-motion 1-NN subject fingerprinting: match each motion scan to standard scans
        z_pred = (x_pred - np.mean(x_pred[is_std], axis=0)) / np.maximum(np.std(x_pred[is_std], axis=0), 1e-6)
        z_std = z_pred[is_std]
        sub_std = df_v.loc[is_std, "participant_id"].to_numpy()
        z_mot = z_pred[is_motion]
        sub_mot = df_v.loc[is_motion, "participant_id"].to_numpy()
        z_std_n = z_std / np.maximum(np.linalg.norm(z_std, axis=1, keepdims=True), 1e-8)
        z_mot_n = z_mot / np.maximum(np.linalg.norm(z_mot, axis=1, keepdims=True), 1e-8)
        sim = z_mot_n @ z_std_n.T
        hits = int(np.sum(sub_std[np.argmax(sim, axis=1)] == sub_mot))
        return {
            "model": label,
            "motion_z_rmse": motion_z_rmse,
            "std_drift_z": std_drift_z,
            "motion_R2": _true_r2(x_pred[is_motion] / sd_ref, x_std_gt[is_motion] / sd_ref),
            "acq_eta2": _site_eta2(x_pred / sd_ref, df_v["acq"].to_numpy()),
            "fingerprint_1nn": hits / len(sub_mot),
            "fit_ms": fit_ms,
        }

    rows = [_score_mrart("raw", x_raw)]
    configs: list[tuple[str, dict[str, Any]]] = [
        (
            "bw_ot_acq_batch",
            {
                "site_col": "acq",
                "feature_cols": fcols,
                "covar_cols": ["age", "sex"],
                "reference_site": "standard",
            },
        ),
        (
            "bw_ot_long_acq",
            {
                "site_col": "acq",
                "feature_cols": fcols,
                "covar_cols": ["age", "sex"],
                "subject_col": "participant_id",
                "reference_site": "standard",
            },
        ),
        (
            "p31_mriqc_subj",
            {
                "site_col": None,
                "feature_cols": fcols,
                "covar_cols": ["age", "sex"],
                "subject_col": "participant_id",
                "nuisance_cols": iqm_cols,
            },
        ),
        (
            "p31_mriqc_only",
            {
                "site_col": None,
                "feature_cols": fcols,
                "covar_cols": ["age", "sex"],
                "nuisance_cols": iqm_cols,
            },
        ),
        (
            "p31_synthseg_qc_only",
            {
                "site_col": None,
                "feature_cols": fcols,
                "covar_cols": ["age", "sex"],
                "nuisance_cols": qc_cols,
            },
        ),
        (
            "p31_mriqc_plus_qc",
            {
                "site_col": None,
                "feature_cols": fcols,
                "covar_cols": ["age", "sex"],
                "nuisance_cols": [*iqm_cols, *qc_cols],
            },
        ),
    ]
    for m_name, kw in configs:
        x_oos = np.zeros_like(x_raw)
        fms_list: list[float] = []
        for tr_idx, te_idx in splits:
            harm = TohoHarmonizer(**kw)
            xh, fms, _ = _fit_eval_toho(
                harm,
                df_v.iloc[tr_idx].reset_index(drop=True),
                df_v.iloc[te_idx].reset_index(drop=True),
                fcols,
            )
            x_oos[te_idx] = xh
            fms_list.append(fms)
        rows.append(_score_mrart(m_name, x_oos, float(np.mean(fms_list))))
    return rows


def run_real_triage() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. ABIDE-I FreeSurfer 6 (Thickness, Cortical Volume, Subcortical aseg)
    for mod in ("thickness", "aseg", "volume"):
        df_ab, fcols_ab, iqm_ab = _load_abide_freesurfer(mod)
        # Keep sites with >= 10 subjects for clean 5-fold stratified CV
        vc = df_ab["site_id"].value_counts()
        keep_sites = vc[vc >= 10].index
        df_ab = df_ab.loc[df_ab["site_id"].isin(keep_sites)].reset_index(drop=True)
        ab_configs: list[tuple[str, dict[str, Any]]] = [
            (
                "bw_ot_auto",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                },
            ),
            (
                "bw_ot_domain",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                    "domain_mode": "auto",
                },
            ),
            (
                "bw_ot_nonrob",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                    "robust": False,
                },
            ),
            (
                "bw_ot_sq",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                    "quantile_pre": True,
                },
            ),
            (
                "bw_ot_ls",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                    "heteroscedastic": True,
                },
            ),
            (
                "p32_hier_vendor",
                {
                    "site_col": ["vendor", "site_id"],
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                },
            ),
            (
                "p31_iqm_only",
                {
                    "site_col": None,
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                    "nuisance_cols": iqm_ab,
                    "nuisance_spline_cols": iqm_ab[:6],
                },
            ),
            (
                "p31_hybrid",
                {
                    "site_col": "site_id",
                    "feature_cols": fcols_ab,
                    "covar_cols": ["age", "sex", "dx"],
                    "spline_cols": ["age"],
                    "nuisance_cols": iqm_ab,
                    "nuisance_spline_cols": iqm_ab[:6],
                },
            ),
        ]
        out[f"abide1_{mod}"] = {
            "n_rows": len(df_ab),
            "n_features": len(fcols_ab),
            "n_sites": int(df_ab["site_id"].nunique()),
            "n_vendors": int(df_ab["vendor"].nunique()),
            "qc_fail_frac": float(df_ab["qc_fail"].mean()),
            "cv_results": _eval_real_cv(
                df_ab,
                fcols_ab,
                "site_id",
                ab_configs,
                bio_targets={"age": "reg", "sex": "clf", "dx": "clf"},
            ),
        }
        if mod == "thickness":
            out["abide1_thickness_unseen_sites"] = _eval_abide_unseen_sites(df_ab, fcols_ab, iqm_ab)
            out["abide1_thickness_qc_training_impact"] = _eval_qc_training_impact(
                df_ab, fcols_ab, ab_configs[:3]
            )

    # 2. IXI SynthSeg (3 real hospital scanners, 101 brain volumes)
    df_ixi, fcols_ixi, qc_ixi = _load_ixi_synthseg()
    ixi_configs: list[tuple[str, dict[str, Any]]] = [
        (
            "bw_ot_auto",
            {
                "site_col": "site_id",
                "feature_cols": fcols_ixi,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
            },
        ),
        (
            "bw_ot_domain",
            {
                "site_col": "site_id",
                "feature_cols": fcols_ixi,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "domain_mode": "auto",
            },
        ),
        (
            "bw_ot_sq",
            {
                "site_col": "site_id",
                "feature_cols": fcols_ixi,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "quantile_pre": True,
            },
        ),
        (
            "bw_ot_ls",
            {
                "site_col": "site_id",
                "feature_cols": fcols_ixi,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "heteroscedastic": True,
            },
        ),
        (
            "p31_qc_only",
            {
                "site_col": None,
                "feature_cols": fcols_ixi,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "nuisance_cols": qc_ixi,
            },
        ),
        (
            "p31_hybrid",
            {
                "site_col": "site_id",
                "feature_cols": fcols_ixi,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "nuisance_cols": qc_ixi,
            },
        ),
    ]
    out["ixi_synthseg"] = {
        "n_rows": len(df_ixi),
        "n_features": len(fcols_ixi),
        "site_counts": df_ixi["site_id"].value_counts().to_dict(),
        "cv_results": _eval_real_cv(
            df_ixi, fcols_ixi, "site_id", ixi_configs, bio_targets={"age": "reg", "sex": "clf"}
        ),
    }

    # 3. MR-ART Paired Motion SynthSeg + MRIQC
    df_mr, fcols_mr, iqm_mr, qc_mr = _load_mrart_synthseg()
    out["mrart_paired_motion"] = {
        "n_rows": len(df_mr),
        "n_subjects": int(df_mr["participant_id"].nunique()),
        "n_features": len(fcols_mr),
        "results": _eval_mrart_motion(df_mr, fcols_mr, iqm_mr, qc_mr),
    }

    # 4. Pooled Cross-Cohort SynthSeg (IXI [3 hospitals] + MR-ART [standard] + OASIS-2 [baseline visit])
    df_oa, fcols_oa, qc_oa = _load_oasis2_synthseg()
    common_f = sorted(set(fcols_ixi) & set(fcols_mr) & set(fcols_oa))
    common_q = sorted(set(qc_ixi) & set(qc_mr) & set(qc_oa))
    p_ixi = df_ixi[[*common_f, *common_q, "age", "sex", "site_id"]].copy()
    p_ixi["site_id"] = "IXI_" + p_ixi["site_id"]
    p_mr = df_mr.loc[df_mr["acq"] == "standard", [*common_f, *common_q, "age", "sex"]].copy()
    p_mr["site_id"] = "MRART"
    p_oa = df_oa.loc[df_oa["Visit"] == 1, [*common_f, *common_q, "age", "sex"]].copy()
    p_oa["site_id"] = "OASIS2"
    df_pool = pd.concat([p_ixi, p_mr, p_oa], ignore_index=True)
    pool_configs: list[tuple[str, dict[str, Any]]] = [
        (
            "bw_ot_auto",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
            },
        ),
        (
            "bw_ot_domain",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "domain_mode": "auto",
            },
        ),
        (
            "bw_ot_sq",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "quantile_pre": True,
            },
        ),
        (
            "bw_ot_ls",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "heteroscedastic": True,
            },
        ),
        (
            "p31_hybrid",
            {
                "site_col": "site_id",
                "feature_cols": common_f,
                "covar_cols": ["age", "sex"],
                "spline_cols": ["age"],
                "nuisance_cols": common_q,
            },
        ),
    ]
    out["pooled_cross_cohort_synthseg"] = {
        "n_rows": len(df_pool),
        "n_features": len(common_f),
        "site_counts": df_pool["site_id"].value_counts().to_dict(),
        "site_age_means": df_pool.groupby("site_id")["age"].mean().round(1).to_dict(),
        "cv_results": _eval_real_cv(
            df_pool, common_f, "site_id", pool_configs, bio_targets={"age": "reg", "sex": "clf"}
        ),
    }

    return out


def _print_sim_summary(rows: list[dict[str, Any]]) -> None:
    df = pd.DataFrame(rows)
    print("\n=== PART A: 21-PRESET SIMULATION TRIAGE (mean over seeds) ===")
    for preset in list_simulation_presets():
        sub = df.loc[df["preset"] == preset]
        cols = ["model", "true_R2", "site_eta2", "site_rf_auc", "cov_frob", "fit_ms"]
        for extra in (
            "age_R2",
            "sex_AUC",
            "dx_AUC",
            "subtype_AUC",
            "domain_viol",
            "clean_drift_rmse",
            "aff_R2",
            "clean_rows_R2",
            "unseen_R2",
            "fingerprint_1nn",
            "slope_corr",
        ):
            if extra in sub.columns and sub[extra].notna().any():
                cols.append(extra)
        print(f"\n--- {preset} ---")
        print(sub[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def _print_real_summary(real_out: dict[str, Any]) -> None:
    print("\n=== PART B: REAL AGGREGATED NEUROIMAGING DATASETS ===")
    for key, val in real_out.items():
        print(f"\n--- {key} ---")
        if isinstance(val, list):
            print(pd.DataFrame(val).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        else:
            meta = {k: v for k, v in val.items() if k not in ("cv_results", "results")}
            print("meta:", meta)
            tbl = val.get("cv_results", val.get("results", []))
            print(pd.DataFrame(tbl).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["sim", "real", "all"], default="all")
    parser.add_argument("--seeds", default="42,101,202")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_path = _check_run_paths(args.out, needs_data=args.part in ("real", "all"))

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    payload: dict[str, Any] = {}

    if args.part in ("sim", "all"):
        sim_rows = run_simulation_triage(seeds)
        payload["simulation"] = sim_rows
        _write_json(out_path, payload)
        _print_sim_summary(sim_rows)

    if args.part in ("real", "all"):
        real_out = run_real_triage()
        payload["real"] = real_out
        _write_json(out_path, payload)
        _print_real_summary(real_out)

    if out_path is not None:
        print(f"\nSaved full triage JSON to {out_path}")


if __name__ == "__main__":
    main()
