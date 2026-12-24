"""CLI runner for the `toho` synthetic benchmark suite (B1, B2, B3, B4, B8).

Usage:
    python -m benchmarks.run_benchmarks --suite all
    python -m benchmarks.run_benchmarks --suite b1,b3,b8 --quick --out benchmarks/baseline_v01.json
    python -m benchmarks.run_benchmarks --suite b1,b3,b8 --quick --compare benchmarks/baseline_v01.json

A comparison needs the same `--quick` setting as the baseline.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
import tracemalloc
import warnings
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmarks.datasets import (
    make_confounded_cohort,
    make_heteroscedastic_cohort,
    make_longitudinal_crossed_cohort,
    make_longitudinal_nested_cohort,
    make_nongaussian_sweep_cohort,
)
from benchmarks.metrics import (
    cross_scanner_fingerprinting_1nn,
    evaluate_cov_drift_preservation,
    evaluate_cross_sectional_oos,
    evaluate_domain_bounds,
    evaluate_heteroscedastic_fidelity,
    evaluate_longitudinal_nested,
    evaluate_normative_calibration,
    grouped_oos_site_rf_auc,
)
from benchmarks.pcn_generative import PCNHBRConfig, generate_pcn_hbr_cohort
from benchmarks.stress_generative import (
    generate_bart_iqm_cohort,
    generate_cov_drift_cohort,
    generate_irregular_longitudinal_cohort,
    generate_nonnegative_domain_cohort,
)
from toho import TohoHarmonizer, TohoRegimeWarning, __version__, simulate_cohort
from toho.diagnostics import audit_harmonization


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if abs(val) < 1e-4 and val != 0.0:
            return f"{val:.2e}"
        return f"{val:.4f}"
    return str(val)


def _format_markdown_table(rows: list[dict[str, Any]], columns: Sequence[tuple[str, str]]) -> str:
    """Format a list of metric dicts into a readable aligned Markdown table."""
    headers = [label for _, label in columns]
    grid = [[_fmt(row.get(key)) for key, _ in columns] for row in rows]
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in grid)) if grid else len(headers[c])
        for c in range(len(columns))
    ]
    lines = [
        "| " + " | ".join(headers[c].ljust(widths[c]) for c in range(len(columns))) + " |",
        "| " + " | ".join("-" * widths[c] for c in range(len(columns))) + " |",
    ]
    for r in grid:
        lines.append("| " + " | ".join(r[c].ljust(widths[c]) for c in range(len(columns))) + " |")
    return "\n".join(lines)


def _fit_transform_timed(
    harm: TohoHarmonizer,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, float, float, float]:
    """Fit on train, transform train & test, and measure timing + inverse round-trip error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        t0 = time.perf_counter()
        harm.fit(train_df)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        harm_test = harm.transform(test_df)
        tr_ms = (time.perf_counter() - t1) * 1000.0

        harm_train = harm.transform(train_df)
        inv_test = harm.inverse_transform(harm_test)

    assert isinstance(harm_train, pd.DataFrame)
    assert isinstance(harm_test, pd.DataFrame)
    assert isinstance(inv_test, pd.DataFrame)
    inv_err = float(np.max(np.abs(inv_test[feature_cols].to_numpy() - test_df[feature_cols].to_numpy())))
    return (harm_train, harm_test, fit_ms, tr_ms, inv_err)


def run_b1_nongaussian_sweep(*, quick: bool = False) -> list[dict[str, Any]]:
    """B1: Small-N vs. Large-N non-Gaussian sweep comparing quantile_pre regimes."""
    n_grid = [8, 25, 80] if quick else [8, 15, 25, 60, 150]
    rows: list[dict[str, Any]] = []

    for n_per_site in n_grid:
        cohort = make_nongaussian_sweep_cohort(n_train_per_site=n_per_site, seed=42 + n_per_site)
        # Raw baseline
        raw_m = evaluate_cross_sectional_oos(
            cohort.test_df,
            cohort.test_df,
            cohort.x_true_test,
            cohort.feature_cols,
            site_col=cohort.site_col,
            covar_cols=cohort.covar_cols,
            spline_cols=cohort.spline_cols,
        )
        rows.append({"n_site": n_per_site, "method": "Raw", "fit_ms": 0.0, **raw_m})

        variants: list[tuple[str, dict[str, Any]]] = [
            ("BW-OT (affine)", {"quantile_pre": False}),
            ("Quantile+BW-OT (n0=0)", {"quantile_pre": True, "quantile_shrinkage_n0": 0.0}),
            ("ShrinkQ+BW-OT (n0=25)", {"quantile_pre": True, "quantile_shrinkage_n0": 25.0}),
            ("Auto (default)", {"quantile_pre": "auto", "quantile_shrinkage_n0": 25.0}),
        ]
        for label, kwargs in variants:
            harm = TohoHarmonizer(
                feature_cols=cohort.feature_cols,
                site_col=cohort.site_col,
                covar_cols=cohort.covar_cols,
                spline_cols=cohort.spline_cols,
                **kwargs,
            )
            _, harm_te, fit_ms, _, inv_err = _fit_transform_timed(
                harm, cohort.train_df, cohort.test_df, cohort.feature_cols
            )
            m = evaluate_cross_sectional_oos(
                cohort.test_df,
                harm_te,
                cohort.x_true_test,
                cohort.feature_cols,
                site_col=cohort.site_col,
                covar_cols=cohort.covar_cols,
                spline_cols=cohort.spline_cols,
            )
            rows.append(
                {
                    "n_site": n_per_site,
                    "method": label,
                    "q_on": harm.quantile_active_,
                    "fit_ms": fit_ms,
                    "inv_err": inv_err,
                    **m,
                }
            )
    return rows


def run_b2_confounded_and_reference(*, quick: bool = False) -> list[dict[str, Any]]:
    """B2: Demographic confounding (linear vs. spline covariates) & reference-site pinning."""
    cohort = make_confounded_cohort(n_train_per_site=50 if quick else 80)
    ref_site = str(cohort.metadata["reference_site"])
    rows: list[dict[str, Any]] = []

    raw_m = evaluate_cross_sectional_oos(
        cohort.test_df,
        cohort.test_df,
        cohort.x_true_test,
        cohort.feature_cols,
        site_col=cohort.site_col,
        covar_cols=cohort.covar_cols,
        spline_cols=cohort.spline_cols,
    )
    rows.append({"method": "Raw", "ref_shift": 0.0, **raw_m})

    configs: list[tuple[str, dict[str, Any]]] = [
        ("BW-OT (no covars)", {"covar_cols": None, "spline_cols": None}),
        ("BW-OT (linear covars)", {"covar_cols": cohort.covar_cols, "spline_cols": None}),
        ("BW-OT (spline age)", {"covar_cols": cohort.covar_cols, "spline_cols": cohort.spline_cols}),
        (
            f"BW-OT (ref={ref_site})",
            {
                "covar_cols": cohort.covar_cols,
                "spline_cols": cohort.spline_cols,
                "reference_site": ref_site,
            },
        ),
    ]
    ref_mask = cohort.test_df[cohort.site_col].astype(str).to_numpy() == ref_site
    ref_raw = cohort.test_df.loc[ref_mask, cohort.feature_cols].to_numpy(dtype=np.float64)

    for label, kwargs in configs:
        harm = TohoHarmonizer(
            feature_cols=cohort.feature_cols,
            site_col=cohort.site_col,
            quantile_pre="auto",
            **kwargs,
        )
        _, harm_te, fit_ms, _, inv_err = _fit_transform_timed(
            harm, cohort.train_df, cohort.test_df, cohort.feature_cols
        )
        ref_harm = harm_te.loc[ref_mask, cohort.feature_cols].to_numpy(dtype=np.float64)
        ref_shift = float(np.max(np.abs(ref_harm - ref_raw)))
        m = evaluate_cross_sectional_oos(
            cohort.test_df,
            harm_te,
            cohort.x_true_test,
            cohort.feature_cols,
            site_col=cohort.site_col,
            covar_cols=cohort.covar_cols,
            spline_cols=cohort.spline_cols,
        )
        rows.append(
            {
                "method": label,
                "ref_shift": ref_shift,
                "fit_ms": fit_ms,
                "inv_err": inv_err,
                **m,
            }
        )
    return rows


def run_b3_heteroscedastic_baseline(*, quick: bool = False) -> list[dict[str, Any]]:
    """B3: Biological heteroscedasticity baseline (pre-P2.1 BW-OT-LS gate)."""
    cohort = make_heteroscedastic_cohort(
        n_train_per_site=60 if quick else 120,
        n_test_per_site=40 if quick else 80,
    )
    rows: list[dict[str, Any]] = []

    raw_oos = evaluate_cross_sectional_oos(
        cohort.test_df,
        cohort.test_df,
        cohort.x_true_test,
        cohort.feature_cols,
        site_col=cohort.site_col,
        covar_cols=cohort.covar_cols,
        spline_cols=cohort.spline_cols,
    )
    raw_het = evaluate_heteroscedastic_fidelity(
        cohort.test_df, cohort.test_df, cohort.x_true_test, cohort.feature_cols
    )
    rows.append({"method": "Raw", **raw_oos, **raw_het})

    for label, q_pre, het in [
        ("BW-OT (affine)", False, False),
        ("ShrinkQ+BW-OT (auto)", "auto", False),
        ("BW-OT-LS (affine)", False, True),
        ("ShrinkQ+BW-OT-LS (auto)", "auto", True),
    ]:
        harm = TohoHarmonizer(
            feature_cols=cohort.feature_cols,
            site_col=cohort.site_col,
            covar_cols=cohort.covar_cols,
            spline_cols=cohort.spline_cols,
            quantile_pre=q_pre,  # type: ignore[arg-type]
            heteroscedastic=het,
        )
        _, harm_te, fit_ms, _, _ = _fit_transform_timed(
            harm, cohort.train_df, cohort.test_df, cohort.feature_cols
        )
        oos_m = evaluate_cross_sectional_oos(
            cohort.test_df,
            harm_te,
            cohort.x_true_test,
            cohort.feature_cols,
            site_col=cohort.site_col,
            covar_cols=cohort.covar_cols,
            spline_cols=cohort.spline_cols,
        )
        het_m = evaluate_heteroscedastic_fidelity(
            cohort.test_df, harm_te, cohort.x_true_test, cohort.feature_cols
        )
        rows.append({"method": label, "fit_ms": fit_ms, **oos_m, **het_m})
    return rows


def run_b4_longitudinal_baselines(*, quick: bool = False) -> dict[str, list[dict[str, Any]]]:
    """B4: Crossed traveling-subjects & nested longitudinal baselines (pre-P2.2 REML gate)."""
    # B4a: Crossed (unseen test subjects)
    crossed = make_longitudinal_crossed_cohort(n_subjects=40 if quick else 60)
    crossed_rows: list[dict[str, Any]] = []

    raw_audit = audit_harmonization(
        crossed.test_df,
        crossed.test_df,
        feature_cols=crossed.feature_cols,
        site_col=crossed.site_col,
        covar_cols=crossed.covar_cols,
        run_classifiers=False,
    )
    crossed_rows.append(
        {
            "method": "Raw",
            "site_eta2": raw_audit.mean_site_eta2_harmonized,
            "cov_frob": raw_audit.cov_frob_harmonized,
            "site_rf_auc": grouped_oos_site_rf_auc(
                crossed.test_df,
                crossed.feature_cols,
                site_col=crossed.site_col,
                group_col=str(crossed.subject_col),
            ),
            "fingerprint_1nn": cross_scanner_fingerprinting_1nn(crossed.test_df, crossed.feature_cols),
            "fit_ms": 0.0,
        }
    )

    crossed_configs: list[tuple[str, dict[str, Any]]] = [
        ("Cross-sectional BW-OT", {"subject_col": None, "quantile_pre": False}),
        (
            "Longitudinal BW-OT (ridge)",
            {"subject_col": crossed.subject_col, "lme_solver": "ridge_blup", "quantile_pre": False},
        ),
        (
            "Longitudinal BW-OT (REML)",
            {"subject_col": crossed.subject_col, "lme_solver": "reml", "quantile_pre": False},
        ),
        (
            "Longitudinal ShrinkQ+BW-OT",
            {"subject_col": crossed.subject_col, "lme_solver": "reml", "quantile_pre": "auto"},
        ),
    ]
    for label, kwargs in crossed_configs:
        harm = TohoHarmonizer(
            feature_cols=crossed.feature_cols,
            site_col=crossed.site_col,
            covar_cols=crossed.covar_cols,
            **kwargs,
        )
        _, harm_te, fit_ms, _, inv_err = _fit_transform_timed(
            harm, crossed.train_df, crossed.test_df, crossed.feature_cols
        )
        aud = audit_harmonization(
            crossed.test_df,
            harm_te,
            feature_cols=crossed.feature_cols,
            site_col=crossed.site_col,
            covar_cols=crossed.covar_cols,
            run_classifiers=False,
        )
        crossed_rows.append(
            {
                "method": label,
                "site_eta2": aud.mean_site_eta2_harmonized,
                "cov_frob": aud.cov_frob_harmonized,
                "site_rf_auc": grouped_oos_site_rf_auc(
                    harm_te,
                    crossed.feature_cols,
                    site_col=crossed.site_col,
                    group_col=str(crossed.subject_col),
                ),
                "fingerprint_1nn": cross_scanner_fingerprinting_1nn(harm_te, crossed.feature_cols),
                "fit_ms": fit_ms,
                "inv_err": inv_err,
            }
        )

    # B4b: Nested (subject ⊂ site) — pooled cohort evaluation matching OASIS-2 / longCombat protocol
    nested = make_longitudinal_nested_cohort(n_subjects=80 if quick else 140)
    full_df = pd.concat([nested.train_df, nested.test_df], ignore_index=True)
    full_true = np.vstack([nested.x_true_train, nested.x_true_test])
    nested_rows: list[dict[str, Any]] = []

    raw_nested = evaluate_longitudinal_nested(full_df, full_df, full_true, nested.feature_cols)
    nested_rows.append({"method": "Raw", "fit_ms": 0.0, **raw_nested})

    nested_configs: list[tuple[str, dict[str, Any]]] = [
        ("Cross-sectional BW-OT", {"subject_col": None, "quantile_pre": False}),
        (
            "Longitudinal BW-OT (ridge)",
            {"subject_col": nested.subject_col, "lme_solver": "ridge_blup", "quantile_pre": False},
        ),
        (
            "Longitudinal BW-OT (REML)",
            {"subject_col": nested.subject_col, "lme_solver": "reml", "quantile_pre": False},
        ),
        (
            "Longitudinal REML+Slope",
            {
                "subject_col": nested.subject_col,
                "random_slope_col": "time",
                "lme_solver": "reml",
                "quantile_pre": False,
            },
        ),
        (
            "Longitudinal REML+Slope+Auto",
            {
                "subject_col": nested.subject_col,
                "random_slope_col": "time",
                "lme_solver": "reml",
                "quantile_pre": "auto",
            },
        ),
    ]
    for label, kwargs in nested_configs:
        harm = TohoHarmonizer(
            feature_cols=nested.feature_cols,
            site_col=nested.site_col,
            covar_cols=nested.covar_cols,
            **kwargs,
        )
        t0 = time.perf_counter()
        harm_full = harm.fit_transform(full_df)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        assert isinstance(harm_full, pd.DataFrame)
        nm = evaluate_longitudinal_nested(full_df, harm_full, full_true, nested.feature_cols)
        nested_rows.append({"method": label, "fit_ms": fit_ms, **nm})

    return {"crossed": crossed_rows, "nested": nested_rows}


def run_b5_unseen_site_calibration(*, quick: bool = False) -> list[dict[str, Any]]:
    """B5: Unseen-site small-N calibration sweep (P2.3 adapt_unseen_site gate)."""
    n_cal_grid = [0, 5, 12, 30] if quick else [0, 3, 5, 8, 12, 20, 30, 50]
    max_cal = max(n_cal_grid)
    coh = generate_pcn_hbr_cohort(
        PCNHBRConfig(
            name="B5_unseen_site_cal",
            n_sites=11,
            n_features=16,
            n_train_per_site=60,
            n_test_per_site=max_cal + 40,
            tau_mu=1.5,
            tau_log_sigma=0.30,
            tau_cov_rot=0.45,
            tau_eps=0.35,
            tau_log_delta=0.15,
            age_overlap="partial",
            seed=505,
        )
    )
    seen_sites = {f"Site_{i}" for i in range(8)}
    unseen_sites = sorted([f"Site_{i}" for i in range(8, 11)])

    seen_tr = coh.train_df[coh.train_df["site_id"].isin(seen_sites)].reset_index(drop=True)
    # Build held-out unseen evaluation pool (last 40 per unseen site) and calibration pool (first max_cal)
    cal_pools: dict[str, pd.DataFrame] = {}
    eval_frames: list[pd.DataFrame] = []
    eval_true_parts: list[np.ndarray] = []
    for s in unseen_sites:
        m = coh.test_df["site_id"].to_numpy() == s
        df_s = coh.test_df.loc[m].reset_index(drop=True)
        xt_s = coh.x_true_test[m]
        cal_pools[s] = df_s.iloc[:max_cal].reset_index(drop=True)
        eval_frames.append(df_s.iloc[max_cal:].reset_index(drop=True))
        eval_true_parts.append(xt_s[max_cal:])

    eval_df = pd.concat(eval_frames, ignore_index=True)
    eval_true = np.vstack(eval_true_parts)

    base = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col=coh.site_col,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre="auto",
        heteroscedastic=True,
    ).fit(seen_tr)

    rows: list[dict[str, Any]] = []
    for n_cal in n_cal_grid:
        if n_cal == 0:
            model = base
            adapt_ms = 0.0
        else:
            cal_batch = pd.concat([cal_pools[s].iloc[:n_cal] for s in unseen_sites], ignore_index=True)
            t0 = time.perf_counter()
            model = base.adapt_unseen_site(cal_batch)
            adapt_ms = (time.perf_counter() - t0) * 1000.0

        harm_eval = model.transform(eval_df)
        assert isinstance(harm_eval, pd.DataFrame)
        m = evaluate_cross_sectional_oos(
            eval_df,
            harm_eval,
            eval_true,
            coh.feature_cols,
            site_col=coh.site_col,
            covar_cols=coh.covar_cols,
            spline_cols=coh.spline_cols,
        )
        rows.append({"n_cal": n_cal, "adapt_ms": adapt_ms, **m})
    return rows


def run_b6_federated_equivalence(*, quick: bool = False) -> list[dict[str, Any]]:
    """B6: Exact federated vs. pooled BW-OT equivalence and communication payload audit (P2.4)."""
    configs: list[tuple[str, dict[str, Any], bool]] = (
        [
            (
                "3-site balanced (P=12, affine)",
                {"n_sites": 3, "n_features": 12, "n_train_per_site": 50},
                False,
            ),
            (
                "7-site imbalanced (P=20, affine)",
                {"n_train_per_site": [120, 70, 40, 25, 15, 9, 6], "n_features": 20},
                False,
            ),
            (
                "5-site SHASH (P=20, ShrinkQ)",
                {"n_sites": 5, "n_features": 20, "n_train_per_site": 50, "site_shash_eps_sd": 0.45},
                True,
            ),
        ]
        if quick
        else [
            (
                "3-site balanced (P=16, affine)",
                {"n_sites": 3, "n_features": 16, "n_train_per_site": 60},
                False,
            ),
            (
                "10-site imbalanced (P=30, affine)",
                {"n_train_per_site": [150, 110, 80, 60, 45, 32, 24, 18, 12, 8], "n_features": 30},
                False,
            ),
            (
                "17-site ABIDE-scale (P=50, affine)",
                {"n_sites": 17, "n_features": 50, "n_train_per_site": 55, "site_size_imbalance": 0.8},
                False,
            ),
            (
                "8-site SHASH (P=30, ShrinkQ)",
                {"n_sites": 8, "n_features": 30, "n_train_per_site": 60, "site_shash_eps_sd": 0.45},
                True,
            ),
        ]
    )
    rows: list[dict[str, Any]] = []
    for idx, (label, sim_kwargs, q_pre) in enumerate(configs):
        coh = simulate_cohort(n_test_per_site=20, seed=600 + idx, **sim_kwargs)
        site_dfs = {
            str(s): g.reset_index(drop=True) for s, g in coh.train_df.groupby(coh.site_col, sort=True)
        }

        t0 = time.perf_counter()
        pooled = TohoHarmonizer(
            feature_cols=coh.feature_cols,
            site_col=coh.site_col,
            covar_cols=coh.covar_cols,
            spline_cols=coh.spline_cols,
            quantile_pre=q_pre,
            robust=False,
        ).fit(coh.train_df)
        pooled_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        fed, rep = TohoHarmonizer.fit_federated(
            site_dfs,
            feature_cols=coh.feature_cols,
            site_col=coh.site_col,
            covar_cols=coh.covar_cols,
            spline_cols=coh.spline_cols,
            quantile_pre=q_pre,
            # Equivalence needs the limits off and the bounds of the pooled data
            min_site_n=3,
            min_cell_n=0,
            spline_bounds={c: (coh.train_df[c].min(), coh.train_df[c].max()) for c in coh.spline_cols},
        )
        fed_ms = (time.perf_counter() - t1) * 1000.0

        out_p = pooled.transform(coh.test_df)
        out_f = fed.transform(coh.test_df)
        assert isinstance(out_p, pd.DataFrame) and isinstance(out_f, pd.DataFrame)
        max_diff = float(
            np.max(np.abs(out_p[coh.feature_cols].to_numpy() - out_f[coh.feature_cols].to_numpy()))
        )
        rows.append(
            {
                "scenario": label,
                "n_sites": rep.n_sites,
                "n_rounds": rep.n_rounds,
                "max_abs_diff": max_diff,
                "payload_kb": rep.total_payload_bytes / 1024.0,
                "pooled_ms": pooled_ms,
                "fed_ms": fed_ms,
            }
        )
    return rows


def _profile_fit_transform(
    harm_kwargs: dict[str, Any], x: np.ndarray, keys: dict[str, np.ndarray], *, n_transform: int = 1000
) -> dict[str, float]:
    """Time fit/transform untraced, then repeat under tracemalloc (which slows allocation) for peak memory."""
    x_te = x[:n_transform]
    keys_te = {k: v[:n_transform] for k, v in keys.items()}

    t0 = time.perf_counter()
    harm = TohoHarmonizer(**harm_kwargs).fit(x, **keys)
    t1 = time.perf_counter()
    harm.transform(x_te, **keys_te)
    t2 = time.perf_counter()

    tracemalloc.start()
    TohoHarmonizer(**harm_kwargs).fit(x, **keys).transform(x_te, **keys_te)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "fit_ms": (t1 - t0) * 1000.0,
        "transform_ms": (t2 - t1) * 1000.0,
        "peak_mb": peak_bytes / (1024.0 * 1024.0),
    }


def run_b8_scaling_profile(*, quick: bool = False) -> list[dict[str, Any]]:
    """B8: Cross-sectional and longitudinal fit/transform latency & peak Python memory profile."""
    rng = np.random.default_rng(88)
    rows: list[dict[str, Any]] = []

    cs_specs = (
        [(500, 30, 5), (2000, 100, 10)]
        if quick
        else [(500, 30, 5), (2000, 100, 10), (5000, 200, 15), (10000, 200, 20)]
    )
    for n_rows, n_feat, n_sites in cs_specs:
        x = rng.normal(size=(n_rows, n_feat))
        sites = np.array([f"S{i % n_sites}" for i in range(n_rows)])
        covs = rng.normal(size=(n_rows, 4))

        prof = _profile_fit_transform({"quantile_pre": "auto"}, x, {"sites": sites, "covars": covs})

        rows.append(
            {
                "mode": "cross-sectional",
                "shape": f"N={n_rows}, P={n_feat}, S={n_sites}",
                **prof,
            }
        )

    long_specs = (
        [(300, 3, 30, 5), (1000, 3, 100, 10)]
        if quick
        else [(300, 3, 30, 5), (1000, 3, 100, 10), (2000, 3, 150, 12)]
    )
    for n_subj, visits, n_feat, n_sites in long_specs:
        n_rows = n_subj * visits
        x = rng.normal(size=(n_rows, n_feat))
        sites = np.array([f"S{i % n_sites}" for i in range(n_rows)])
        subjs = np.repeat([f"U{i:04d}" for i in range(n_subj)], visits)
        covs = rng.normal(size=(n_rows, 3))

        prof = _profile_fit_transform(
            {"quantile_pre": False}, x, {"sites": sites, "covars": covs, "subjects": subjs}
        )

        rows.append(
            {
                "mode": "longitudinal",
                "shape": f"Subj={n_subj}x{visits}, P={n_feat}, S={n_sites}",
                **prof,
            }
        )
    return rows


def run_pcn_stress_tests(*, quick: bool = False) -> dict[str, list[dict[str, Any]]]:
    """PCNtoolkit HBR-SHASH assumption stress tests (P>>N, site x age slopes, tail outliers, disjoint age)."""
    out: dict[str, list[dict[str, Any]]] = {}

    # P1: High-dimensional P >> N HBR-SHASH regime
    p1_cfg = PCNHBRConfig(
        name="PCN_P1_high_dim",
        n_sites=5 if quick else 6,
        n_features=60 if quick else 120,
        n_train_per_site=15,
        n_test_per_site=35 if quick else 45,
        n_blocks=6,
        within_block_corr=0.45,
        tau_cov_rot=0.45,
        tau_eps=0.35,
        tau_log_delta=0.15,
        age_overlap="partial",
        seed=301,
    )
    p1_coh = generate_pcn_hbr_cohort(p1_cfg)
    p1_rows: list[dict[str, Any]] = []

    raw_oos = evaluate_cross_sectional_oos(
        p1_coh.test_df,
        p1_coh.test_df,
        p1_coh.x_true_test,
        p1_coh.feature_cols,
        site_col=p1_coh.site_col,
        covar_cols=p1_coh.covar_cols,
        spline_cols=p1_coh.spline_cols,
    )
    raw_norm = evaluate_normative_calibration(
        p1_coh.train_df,
        p1_coh.test_df,
        p1_coh.z_latent_test,
        p1_coh.outlier_mask_test,
        p1_coh.mahalanobis_true_test,
        p1_coh.feature_cols,
        covar_cols=p1_coh.covar_cols,
        spline_cols=p1_coh.spline_cols,
    )
    p1_rows.append({"method": "Raw", "fit_ms": 0.0, **raw_oos, **raw_norm})

    p1_variants: list[tuple[str, dict[str, Any]]] = [
        ("BW-OT (cov=none)", {"cov_shrinkage": "none", "quantile_pre": False}),
        ("BW-OT (cov=lw)", {"cov_shrinkage": "lw", "quantile_pre": False}),
        ("BW-OT (cov=double)", {"cov_shrinkage": "double", "quantile_pre": False}),
        ("Auto (cov=double)", {"cov_shrinkage": "double", "quantile_pre": "auto"}),
    ]
    for label, kwargs in p1_variants:
        harm = TohoHarmonizer(
            feature_cols=p1_coh.feature_cols,
            site_col=p1_coh.site_col,
            covar_cols=p1_coh.covar_cols,
            spline_cols=p1_coh.spline_cols,
            **kwargs,
        )
        harm_tr, harm_te, fit_ms, _, _ = _fit_transform_timed(
            harm, p1_coh.train_df, p1_coh.test_df, p1_coh.feature_cols
        )
        oos_m = evaluate_cross_sectional_oos(
            p1_coh.test_df,
            harm_te,
            p1_coh.x_true_test,
            p1_coh.feature_cols,
            site_col=p1_coh.site_col,
            covar_cols=p1_coh.covar_cols,
            spline_cols=p1_coh.spline_cols,
        )
        norm_m = evaluate_normative_calibration(
            harm_tr,
            harm_te,
            p1_coh.z_latent_test,
            p1_coh.outlier_mask_test,
            p1_coh.mahalanobis_true_test,
            p1_coh.feature_cols,
            covar_cols=p1_coh.covar_cols,
            spline_cols=p1_coh.spline_cols,
        )
        p1_rows.append({"method": label, "fit_ms": fit_ms, **oos_m, **norm_m})
    out["p1_high_dim"] = p1_rows

    # P2: Site x Age random-slope violation sweep (challenges shared-slope assumption)
    slope_grid = [0.0, 0.35, 0.75] if quick else [0.0, 0.25, 0.50, 0.80]
    p2_rows: list[dict[str, Any]] = []
    for tau_slope in slope_grid:
        p2_coh = generate_pcn_hbr_cohort(
            PCNHBRConfig(
                name=f"PCN_P2_slope_{tau_slope}",
                n_sites=5,
                n_features=16,
                n_train_per_site=50 if quick else 70,
                n_test_per_site=40 if quick else 50,
                tau_slope=tau_slope,
                tau_eps=0.30,
                tau_log_delta=0.12,
                age_overlap="partial",
                seed=310,
            )
        )
        for label, is_raw in [("Raw", True), ("ShrinkQ+BW-OT (auto)", False)]:
            if is_raw:
                h_tr, h_te = p2_coh.train_df, p2_coh.test_df
            else:
                harm = TohoHarmonizer(
                    feature_cols=p2_coh.feature_cols,
                    site_col=p2_coh.site_col,
                    covar_cols=p2_coh.covar_cols,
                    spline_cols=p2_coh.spline_cols,
                    quantile_pre="auto",
                )
                h_tr, h_te, _, _, _ = _fit_transform_timed(
                    harm, p2_coh.train_df, p2_coh.test_df, p2_coh.feature_cols
                )
            oos_m = evaluate_cross_sectional_oos(
                p2_coh.test_df,
                h_te,
                p2_coh.x_true_test,
                p2_coh.feature_cols,
                site_col=p2_coh.site_col,
                covar_cols=p2_coh.covar_cols,
                spline_cols=p2_coh.spline_cols,
            )
            norm_m = evaluate_normative_calibration(
                h_tr,
                h_te,
                p2_coh.z_latent_test,
                p2_coh.outlier_mask_test,
                p2_coh.mahalanobis_true_test,
                p2_coh.feature_cols,
                covar_cols=p2_coh.covar_cols,
                spline_cols=p2_coh.spline_cols,
            )
            p2_rows.append({"tau_slope": tau_slope, "method": label, **oos_m, **norm_m})
    out["p2_site_age_slope"] = p2_rows

    # P3: Normative extreme-tail outlier & multivariate Mahalanobis preservation (heavy SHASH)
    p3_coh = generate_pcn_hbr_cohort(
        PCNHBRConfig(
            name="PCN_P3_normative_outliers",
            n_sites=5,
            n_features=20,
            n_train_per_site=60 if quick else 90,
            n_test_per_site=60 if quick else 80,
            bio_eps_scale=0.35,
            bio_delta_base=0.80,
            tau_eps=0.50,
            tau_log_delta=0.22,
            tau_cov_rot=0.50,
            patient_frac=0.20,
            outlier_feature_frac=0.20,
            outlier_z_shift=-3.0,
            age_overlap="partial",
            seed=320,
        )
    )
    p3_rows: list[dict[str, Any]] = []
    raw_oos_3 = evaluate_cross_sectional_oos(
        p3_coh.test_df,
        p3_coh.test_df,
        p3_coh.x_true_test,
        p3_coh.feature_cols,
        site_col=p3_coh.site_col,
        covar_cols=p3_coh.covar_cols,
        spline_cols=p3_coh.spline_cols,
    )
    raw_norm_3 = evaluate_normative_calibration(
        p3_coh.train_df,
        p3_coh.test_df,
        p3_coh.z_latent_test,
        p3_coh.outlier_mask_test,
        p3_coh.mahalanobis_true_test,
        p3_coh.feature_cols,
        covar_cols=p3_coh.covar_cols,
        spline_cols=p3_coh.spline_cols,
    )
    p3_rows.append({"method": "Raw", **raw_oos_3, **raw_norm_3})

    p3_variants: list[tuple[str, dict[str, Any]]] = [
        ("BW-OT (affine)", {"quantile_pre": False}),
        ("Quantile+BW-OT (n0=0)", {"quantile_pre": True, "quantile_shrinkage_n0": 0.0}),
        ("ShrinkQ+BW-OT (n0=25)", {"quantile_pre": True, "quantile_shrinkage_n0": 25.0}),
        (
            "ShrinkQ+BW-OT-LS (n0=25)",
            {"quantile_pre": True, "quantile_shrinkage_n0": 25.0, "heteroscedastic": True},
        ),
    ]
    for label, kwargs in p3_variants:
        harm = TohoHarmonizer(
            feature_cols=p3_coh.feature_cols,
            site_col=p3_coh.site_col,
            covar_cols=p3_coh.covar_cols,
            spline_cols=p3_coh.spline_cols,
            **kwargs,
        )
        harm_tr, harm_te, _, _, _ = _fit_transform_timed(
            harm, p3_coh.train_df, p3_coh.test_df, p3_coh.feature_cols
        )
        oos_m = evaluate_cross_sectional_oos(
            p3_coh.test_df,
            harm_te,
            p3_coh.x_true_test,
            p3_coh.feature_cols,
            site_col=p3_coh.site_col,
            covar_cols=p3_coh.covar_cols,
            spline_cols=p3_coh.spline_cols,
        )
        norm_m = evaluate_normative_calibration(
            harm_tr,
            harm_te,
            p3_coh.z_latent_test,
            p3_coh.outlier_mask_test,
            p3_coh.mahalanobis_true_test,
            p3_coh.feature_cols,
            covar_cols=p3_coh.covar_cols,
            spline_cols=p3_coh.spline_cols,
        )
        p3_rows.append({"method": label, **oos_m, **norm_m})
    out["p3_normative_outliers"] = p3_rows

    # P4: Disjoint age overlap across sites (zero overlap pediatric -> senior extrapolation)
    p4_coh = generate_pcn_hbr_cohort(
        PCNHBRConfig(
            name="PCN_P4_disjoint_age",
            n_sites=4,
            n_features=16,
            n_train_per_site=60 if quick else 80,
            n_test_per_site=40 if quick else 50,
            tau_mu=1.4,
            tau_eps=0.25,
            tau_log_delta=0.10,
            age_overlap="disjoint",
            seed=330,
        )
    )
    p4_rows: list[dict[str, Any]] = []
    raw_oos_4 = evaluate_cross_sectional_oos(
        p4_coh.test_df,
        p4_coh.test_df,
        p4_coh.x_true_test,
        p4_coh.feature_cols,
        site_col=p4_coh.site_col,
        covar_cols=p4_coh.covar_cols,
        spline_cols=p4_coh.spline_cols,
        run_classifiers=False,
    )
    raw_norm_4 = evaluate_normative_calibration(
        p4_coh.train_df,
        p4_coh.test_df,
        p4_coh.z_latent_test,
        p4_coh.outlier_mask_test,
        p4_coh.mahalanobis_true_test,
        p4_coh.feature_cols,
        covar_cols=p4_coh.covar_cols,
        spline_cols=p4_coh.spline_cols,
    )
    p4_rows.append({"method": "Raw", **raw_oos_4, **raw_norm_4})

    p4_variants: list[tuple[str, dict[str, Any]]] = [
        ("BW-OT (linear age)", {"spline_cols": None, "ridge_alpha": 1e-2}),
        ("BW-OT (spline, ridge=1e-2)", {"spline_cols": ["age"], "ridge_alpha": 1e-2}),
        ("BW-OT (spline, ridge=1.0)", {"spline_cols": ["age"], "ridge_alpha": 1.0}),
        ("BW-OT (spline, ridge=10.0)", {"spline_cols": ["age"], "ridge_alpha": 10.0}),
    ]
    for label, kwargs in p4_variants:
        harm = TohoHarmonizer(
            feature_cols=p4_coh.feature_cols,
            site_col=p4_coh.site_col,
            covar_cols=p4_coh.covar_cols,
            quantile_pre="auto",
            **kwargs,
        )
        harm_tr, harm_te, _, _, _ = _fit_transform_timed(
            harm, p4_coh.train_df, p4_coh.test_df, p4_coh.feature_cols
        )
        oos_m = evaluate_cross_sectional_oos(
            p4_coh.test_df,
            harm_te,
            p4_coh.x_true_test,
            p4_coh.feature_cols,
            site_col=p4_coh.site_col,
            covar_cols=p4_coh.covar_cols,
            spline_cols=p4_coh.spline_cols,
            run_classifiers=False,
        )
        norm_m = evaluate_normative_calibration(
            harm_tr,
            harm_te,
            p4_coh.z_latent_test,
            p4_coh.outlier_mask_test,
            p4_coh.mahalanobis_true_test,
            p4_coh.feature_cols,
            covar_cols=p4_coh.covar_cols,
            spline_cols=p4_coh.spline_cols,
        )
        p4_rows.append({"method": label, **oos_m, **norm_m})
    out["p4_disjoint_age"] = p4_rows

    return out


def run_stress_frameworks(*, quick: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Run S1-S4 adversarial generative frameworks (BART/IQM, cov drift, bounded/ZI, irregular long)."""
    out: dict[str, list[dict[str, Any]]] = {}

    # S1: BARTharm-style nonlinear tree/IQM drift
    s1 = generate_bart_iqm_cohort(
        n_train_per_site=50 if quick else 70,
        n_test_per_site=40 if quick else 50,
    )
    s1_rows: list[dict[str, Any]] = []
    s1_rows.append(
        {
            "method": "Raw",
            **evaluate_cross_sectional_oos(
                s1.test_df,
                s1.test_df,
                s1.x_true_test,
                s1.feature_cols,
                site_col=s1.site_col,
                covar_cols=s1.covar_cols,
                spline_cols=s1.spline_cols,
            ),
        }
    )
    for label, q_pre in [("BW-OT (affine)", False), ("ShrinkQ+BW-OT (auto)", "auto")]:
        harm = TohoHarmonizer(
            feature_cols=s1.feature_cols,
            site_col=s1.site_col,
            covar_cols=s1.covar_cols,
            spline_cols=s1.spline_cols,
            quantile_pre=q_pre,  # type: ignore[arg-type]
        )
        _, h_te, _, _, _ = _fit_transform_timed(harm, s1.train_df, s1.test_df, s1.feature_cols)
        s1_rows.append(
            {
                "method": label,
                **evaluate_cross_sectional_oos(
                    s1.test_df,
                    h_te,
                    s1.x_true_test,
                    s1.feature_cols,
                    site_col=s1.site_col,
                    covar_cols=s1.covar_cols,
                    spline_cols=s1.spline_cols,
                ),
            }
        )
    out["s1_bart_iqm"] = s1_rows

    # S2: Covariate-varying biological covariance (lifespan network dedifferentiation)
    s2 = generate_cov_drift_cohort(
        n_train_per_site=60 if quick else 90,
        n_test_per_site=45 if quick else 60,
    )
    s2_rows: list[dict[str, Any]] = []
    s2_rows.append(
        {
            "method": "Raw",
            **evaluate_cross_sectional_oos(
                s2.test_df,
                s2.test_df,
                s2.x_true_test,
                s2.feature_cols,
                site_col=s2.site_col,
                covar_cols=s2.covar_cols,
                spline_cols=s2.spline_cols,
            ),
            **evaluate_cov_drift_preservation(s2.test_df, s2.test_df, s2.x_true_test, s2.feature_cols),
        }
    )
    for label, q_pre in [("BW-OT (affine)", False), ("ShrinkQ+BW-OT (auto)", "auto")]:
        harm = TohoHarmonizer(
            feature_cols=s2.feature_cols,
            site_col=s2.site_col,
            covar_cols=s2.covar_cols,
            spline_cols=s2.spline_cols,
            quantile_pre=q_pre,  # type: ignore[arg-type]
        )
        _, h_te, _, _, _ = _fit_transform_timed(harm, s2.train_df, s2.test_df, s2.feature_cols)
        s2_rows.append(
            {
                "method": label,
                **evaluate_cross_sectional_oos(
                    s2.test_df,
                    h_te,
                    s2.x_true_test,
                    s2.feature_cols,
                    site_col=s2.site_col,
                    covar_cols=s2.covar_cols,
                    spline_cols=s2.spline_cols,
                ),
                **evaluate_cov_drift_preservation(s2.test_df, h_te, s2.x_true_test, s2.feature_cols),
            }
        )
    out["s2_cov_drift"] = s2_rows

    # S3: Positive / bounded [0, 1] / zero-inflated tabular domains
    s3 = generate_nonnegative_domain_cohort(
        n_train_per_site=60 if quick else 80,
        n_test_per_site=40 if quick else 50,
    )
    pos_cols = list(s3.metadata["pos_cols"])
    bnd_cols = list(s3.metadata["bnd_cols"])
    zi_cols = list(s3.metadata["zi_cols"])
    s3_rows: list[dict[str, Any]] = []
    s3_rows.append(
        {
            "method": "Raw",
            **evaluate_cross_sectional_oos(
                s3.test_df,
                s3.test_df,
                s3.x_true_test,
                s3.feature_cols,
                site_col=s3.site_col,
                covar_cols=s3.covar_cols,
                spline_cols=s3.spline_cols,
            ),
            **evaluate_domain_bounds(s3.test_df, pos_cols=pos_cols, bnd_cols=bnd_cols, zi_cols=zi_cols),
        }
    )
    for label, q_pre in [("BW-OT (affine)", False), ("ShrinkQ+BW-OT (auto)", "auto")]:
        harm = TohoHarmonizer(
            feature_cols=s3.feature_cols,
            site_col=s3.site_col,
            covar_cols=s3.covar_cols,
            spline_cols=s3.spline_cols,
            quantile_pre=q_pre,  # type: ignore[arg-type]
        )
        _, h_te, _, _, _ = _fit_transform_timed(harm, s3.train_df, s3.test_df, s3.feature_cols)
        s3_rows.append(
            {
                "method": label,
                **evaluate_cross_sectional_oos(
                    s3.test_df,
                    h_te,
                    s3.x_true_test,
                    s3.feature_cols,
                    site_col=s3.site_col,
                    covar_cols=s3.covar_cols,
                    spline_cols=s3.spline_cols,
                ),
                **evaluate_domain_bounds(h_te, pos_cols=pos_cols, bnd_cols=bnd_cols, zi_cols=zi_cols),
            }
        )
    out["s3_nonnegative_domain"] = s3_rows

    # S4: Irregular longitudinal + mid-study scanner upgrades + informative dropout
    s4 = generate_irregular_longitudinal_cohort(n_subjects=90 if quick else 140)
    full_df = pd.concat([s4.train_df, s4.test_df], ignore_index=True)
    full_true = np.vstack([s4.x_true_train, s4.x_true_test])
    s4_rows: list[dict[str, Any]] = []
    s4_rows.append(
        {"method": "Raw", **evaluate_longitudinal_nested(full_df, full_df, full_true, s4.feature_cols)}
    )
    s4_configs: list[tuple[str, dict[str, Any]]] = [
        ("Cross-sectional BW-OT", {"subject_col": None, "quantile_pre": False}),
        (
            "Longitudinal BW-OT (ridge)",
            {"subject_col": s4.subject_col, "lme_solver": "ridge_blup", "quantile_pre": False},
        ),
        (
            "Longitudinal BW-OT (REML)",
            {"subject_col": s4.subject_col, "lme_solver": "reml", "quantile_pre": False},
        ),
        (
            "Longitudinal REML+Slope",
            {
                "subject_col": s4.subject_col,
                "random_slope_col": "time",
                "lme_solver": "reml",
                "quantile_pre": False,
            },
        ),
    ]
    for label, kwargs in s4_configs:
        harm = TohoHarmonizer(
            feature_cols=s4.feature_cols,
            site_col=s4.site_col,
            covar_cols=s4.covar_cols,
            **kwargs,
        )
        h_full = harm.fit_transform(full_df)
        assert isinstance(h_full, pd.DataFrame)
        s4_rows.append(
            {"method": label, **evaluate_longitudinal_nested(full_df, h_full, full_true, s4.feature_cols)}
        )
    out["s4_irregular_longitudinal"] = s4_rows

    return out


_ROW_KEY_FIELDS = ("mode", "shape", "scenario", "n_site", "n_cal", "tau_slope", "method")


def _row_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(f"{f}={row[f]}" for f in _ROW_KEY_FIELDS if f in row)


def _flatten_tables(results: dict[str, Any], prefix: str = "") -> dict[str, list[dict[str, Any]]]:
    """Map `suite` or `suite/table` names to their row lists."""
    tables: dict[str, list[dict[str, Any]]] = {}
    for name, value in results.items():
        if isinstance(value, dict):
            tables.update(_flatten_tables(value, f"{prefix}{name}/"))
        else:
            tables[f"{prefix}{name}"] = value
    return tables


def _load_baseline(path: Path, *, quick: bool) -> dict[str, Any]:
    baseline: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    base_quick = bool(baseline.get("meta", {}).get("quick", False))
    if base_quick != quick:
        raise SystemExit(
            f"Cannot compare: baseline {path} has quick={base_quick}, but this run has quick={quick}."
        )
    return baseline


def _print_comparison(current: dict[str, Any], baseline: dict[str, Any]) -> None:
    print("\n## Comparison vs. Baseline")
    print(
        f"Baseline: commit={baseline.get('meta', {}).get('git_commit')} "
        f"(v{baseline.get('meta', {}).get('toho_version')})  ->  "
        f"Current: commit={current.get('meta', {}).get('git_commit')} "
        f"(v{current.get('meta', {}).get('toho_version')})"
    )
    cur_tables = _flatten_tables(current.get("results", {}))
    base_tables = _flatten_tables(baseline.get("results", {}))
    for name in sorted(cur_tables.keys() | base_tables.keys()):
        if name not in cur_tables or name not in base_tables:
            missing = "current run" if name not in cur_tables else "baseline"
            print(f"  - [{name}] Skipped: not in the {missing}.")
            continue
        cur_rows = {_row_key(r): r for r in cur_tables[name]}
        base_rows = {_row_key(r): r for r in base_tables[name]}
        if len(cur_rows) != len(cur_tables[name]) or len(base_rows) != len(base_tables[name]):
            print(f"  - [{name}] Skipped: rows do not have unique labels.")
            continue
        lines: list[str] = []
        for key in cur_rows.keys() ^ base_rows.keys():
            where = "current run" if key in cur_rows else "baseline"
            lines.append(f"  - [{name}] {' '.join(key)}: only in the {where}")
        for key, c_r in cur_rows.items():
            b_r = base_rows.get(key, {})
            for metric, cur_val in c_r.items():
                base_val = b_r.get(metric)
                # Timings and memory vary between runs of the same code.
                if metric.endswith(("_ms", "_mb")) or metric in _ROW_KEY_FIELDS:
                    continue
                if not isinstance(cur_val, float) or not isinstance(base_val, float):
                    continue
                delta = cur_val - base_val
                if abs(delta) >= 1e-4:
                    lines.append(
                        f"  - [{name}] {' '.join(key)} {metric}: {base_val:.4f} -> {cur_val:.4f} ({delta:+.4f})"
                    )
        print("\n".join(lines) if lines else f"  - [{name}] No metric delta >= 1e-4.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toho-benchmarks",
        description="Run reproducible synthetic benchmarks for toho harmonization operators.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated suites to run: all, v0.1, b1, b2, b3, b4, b5, b6, b8, pcn, stress (default: all).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller sample grids for rapid local iteration.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON file path to save benchmark results for cross-commit diffing.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional path to a previous benchmark JSON file to diff against.",
    )
    return parser


def _resolve_suites(spec: str) -> set[str]:
    tokens = {t.strip().lower() for t in spec.split(",") if t.strip()}
    if "all" in tokens:
        return {"b1", "b2", "b3", "b4", "b5", "b6", "b8", "pcn", "stress"}
    resolved: set[str] = set()
    for t in tokens:
        if t == "v0.1":
            resolved.update({"b1", "b2", "b8"})
        elif t in {"b1", "b2", "b3", "b4", "b5", "b6", "b8", "pcn", "stress"}:
            resolved.add(t)
        else:
            raise ValueError(
                f"Unknown benchmark suite {t!r}; choose from all, v0.1, b1, b2, b3, b4, b5, b6, b8, pcn, stress."
            )
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    suites = _resolve_suites(args.suite)
    # Load before running: --out may overwrite the same file.
    baseline = _load_baseline(args.compare, quick=args.quick) if args.compare is not None else None

    payload: dict[str, Any] = {
        "meta": {
            "toho_version": __version__,
            "git_commit": _git_head_short(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "quick": bool(args.quick),
        },
        "results": {},
    }

    print(
        f"# toho v{__version__} Benchmark Report (commit={payload['meta']['git_commit']}, quick={args.quick})"
    )

    if "b1" in suites:
        b1_rows = run_b1_nongaussian_sweep(quick=args.quick)
        payload["results"]["b1"] = b1_rows
        print("\n## B1 — Small-N vs. Large-N Non-Gaussian Sweep (OOS)")
        print(
            _format_markdown_table(
                b1_rows,
                [
                    ("n_site", "n_site"),
                    ("method", "Method"),
                    ("q_on", "Q_on"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("age_r2", "Age R^2"),
                    ("fit_ms", "Fit (ms)"),
                ],
            )
        )

    if "b2" in suites:
        b2_rows = run_b2_confounded_and_reference(quick=args.quick)
        payload["results"]["b2"] = b2_rows
        print("\n## B2 — Demographic Confounding & Reference-Site Pinning (OOS)")
        print(
            _format_markdown_table(
                b2_rows,
                [
                    ("method", "Method"),
                    ("site_eta2", "Raw eta^2"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("truth_r2", "Truth R^2"),
                    ("age_r2", "Age R^2"),
                    ("sex_auc", "Sex AUC"),
                    ("dx_group_ovr_auc", "Dx OVR AUC"),
                    ("ref_shift", "Ref MaxDiff"),
                ],
            )
        )

    if "b3" in suites:
        b3_rows = run_b3_heteroscedastic_baseline(quick=args.quick)
        payload["results"]["b3"] = b3_rows
        print("\n## B3 — Heteroscedastic Biological Scale Baseline (Pre-P2.1 BW-OT-LS)")
        print(
            _format_markdown_table(
                b3_rows,
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("sex_log_var_mae", "Sex LogVar MAE"),
                    ("age_het_log_var_mae", "AgeHet LogVar MAE"),
                ],
            )
        )

    if "b4" in suites:
        b4_res = run_b4_longitudinal_baselines(quick=args.quick)
        payload["results"]["b4"] = b4_res
        print("\n## B4a — Longitudinal Crossed / Traveling Subjects (Unseen Test Subjects)")
        print(
            _format_markdown_table(
                b4_res["crossed"],
                [
                    ("method", "Method"),
                    ("site_eta2", "Site eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("fingerprint_1nn", "1-NN ID Acc"),
                    ("fit_ms", "Fit (ms)"),
                ],
            )
        )
        print("\n## B4b — Longitudinal Nested (`subject ⊂ site`, Pre-P2.2 REML)")
        print(
            _format_markdown_table(
                b4_res["nested"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("slope_mae", "Slope MAE"),
                    ("slope_spearman", "Slope rho"),
                    ("group_d_true", "True d"),
                    ("group_d_harm", "Harm d"),
                    ("group_d_abs_err", "|d err|"),
                    ("fit_ms", "Fit (ms)"),
                ],
            )
        )

    if "b5" in suites:
        b5_rows = run_b5_unseen_site_calibration(quick=args.quick)
        payload["results"]["b5"] = b5_rows
        print("\n## B5 — Unseen-Site Small-N Calibration Sweep (P2.3 adapt_unseen_site)")
        print(
            _format_markdown_table(
                b5_rows,
                [
                    ("n_cal", "n_cal"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("age_r2", "Age R^2"),
                    ("sex_auc", "Sex AUC"),
                    ("adapt_ms", "Adapt (ms)"),
                ],
            )
        )

    if "b6" in suites:
        b6_rows = run_b6_federated_equivalence(quick=args.quick)
        payload["results"]["b6"] = b6_rows
        print("\n## B6 — Federated vs. Pooled Exact Equivalence & Payload Audit (P2.4)")
        print(
            _format_markdown_table(
                b6_rows,
                [
                    ("scenario", "Scenario"),
                    ("n_sites", "Sites"),
                    ("n_rounds", "Rounds"),
                    ("max_abs_diff", "Max |Diff|"),
                    ("payload_kb", "Payload (KB)"),
                    ("pooled_ms", "Pooled (ms)"),
                    ("fed_ms", "Fed (ms)"),
                ],
            )
        )

    if "b8" in suites:
        b8_rows = run_b8_scaling_profile(quick=args.quick)
        payload["results"]["b8"] = b8_rows
        print("\n## B8 — Computational Scaling & Memory Profile")
        print(
            _format_markdown_table(
                b8_rows,
                [
                    ("mode", "Mode"),
                    ("shape", "Problem Size"),
                    ("fit_ms", "Fit (ms)"),
                    ("transform_ms", "Transform (ms)"),
                    ("peak_mb", "Peak Py MB"),
                ],
            )
        )

    if "pcn" in suites:
        pcn_res = run_pcn_stress_tests(quick=args.quick)
        payload["results"]["pcn"] = pcn_res
        print("\n## PCN-P1 — High-Dimensional P >> N HBR-SHASH Regime (n_site=15)")
        print(
            _format_markdown_table(
                pcn_res["p1_high_dim"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("z_mae", "Z MAE"),
                    ("maha_spearman", "Maha rho"),
                    ("fit_ms", "Fit (ms)"),
                ],
            )
        )
        print("\n## PCN-P2 — Site x Age Random Slope Violation Sweep (tau_slope)")
        print(
            _format_markdown_table(
                pcn_res["p2_site_age_slope"],
                [
                    ("tau_slope", "tau_slope"),
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("z_mae", "Z MAE"),
                    ("age_r2", "Age R^2"),
                ],
            )
        )
        print("\n## PCN-P3 — Normative Extreme-Tail Outliers & Multivariate Mahalanobis (SHASH)")
        print(
            _format_markdown_table(
                pcn_res["p3_normative_outliers"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("z_mae", "Z MAE"),
                    ("maha_spearman", "Maha rho"),
                    ("outlier_auroc", "Outlier AUROC"),
                    ("outlier_recall_2sd", "Recall@2SD"),
                    ("control_fpr_2sd", "Ctrl FPR@2SD"),
                ],
            )
        )
        print("\n## PCN-P4 — Disjoint Age Overlap (Zero-Overlap Pediatric -> Senior Extrapolation)")
        print(
            _format_markdown_table(
                pcn_res["p4_disjoint_age"],
                [
                    ("method", "Method"),
                    ("site_eta2", "Raw eta^2"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("truth_r2", "Truth R^2"),
                    ("age_r2", "Age R^2"),
                    ("z_mae", "Z MAE"),
                ],
            )
        )

    if "stress" in suites:
        stress_res = run_stress_frameworks(quick=args.quick)
        payload["results"]["stress"] = stress_res
        print("\n## S1 — BARTharm-Style Nonlinear Tree/IQM Drift (Within-Site + Age-Motion Coupling)")
        print(
            _format_markdown_table(
                stress_res["s1_bart_iqm"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("age_r2", "Age R^2"),
                    ("sex_auc", "Sex AUC"),
                ],
            )
        )
        print("\n## S2 — Covariate-Varying Biological Covariance (Lifespan Network Dedifferentiation)")
        print(
            _format_markdown_table(
                stress_res["s2_cov_drift"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("corr_mae_young", "Young Corr MAE"),
                    ("corr_mae_old", "Old Corr MAE"),
                    ("corr_shift_mae", "Shift MAE"),
                ],
            )
        )
        print("\n## S3 — Positive / Bounded [0,1] / Zero-Inflated Domains (IQMs, Radiomics, Omics)")
        print(
            _format_markdown_table(
                stress_res["s3_nonnegative_domain"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("site_rf_auc", "RF Site AUC"),
                    ("truth_r2", "Truth R^2"),
                    ("pos_neg_rate", "Pos <0 Rate"),
                    ("bnd_oob_rate", "Bnd OOB Rate"),
                    ("zi_neg_rate", "ZI <0 Rate"),
                ],
            )
        )
        print("\n## S4 — Irregular Longitudinal + Scanner Upgrades + Informative Dropout")
        print(
            _format_markdown_table(
                stress_res["s4_irregular_longitudinal"],
                [
                    ("method", "Method"),
                    ("adj_site_eta2", "Adj eta^2"),
                    ("cov_frob", "CovFrob"),
                    ("slope_mae", "Slope MAE"),
                    ("slope_spearman", "Slope rho"),
                    ("group_d_true", "True d"),
                    ("group_d_harm", "Harm d"),
                    ("group_d_abs_err", "|d err|"),
                ],
            )
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark snapshot to {args.out}")

    if baseline is not None:
        _print_comparison(payload, baseline)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
