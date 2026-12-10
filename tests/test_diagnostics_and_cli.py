"""Unit tests for `harmonize_table`, `audit_harmonization`, and the `toho` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toho import HarmonizationAudit, audit_harmonization, harmonize_table
from toho.cli import main as cli_main


def _build_demo_df(n_per_site: int = 50, seed: int = 4) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    fcols = [f"roi_{j}" for j in range(5)]
    w_age = np.array([0.6, -0.5, 0.4, -0.3, 0.5])
    w_sex = np.array([0.8, 0.7, -0.6, 0.5, -0.4])
    frames = []
    for s_idx in range(3):
        age = rng.uniform(20.0, 70.0, size=n_per_site)
        age_z = (age - 45.0) / 15.0
        sex = rng.choice(["F", "M"], size=n_per_site)
        sex_num = (sex == "M").astype(np.float64)
        noise = rng.normal(0.0, 0.5 + 0.3 * s_idx, size=(n_per_site, 5))
        shift = np.full(5, (s_idx - 1) * 2.0)
        x = age_z[:, None] * w_age + sex_num[:, None] * w_sex + noise + shift
        d = pd.DataFrame(x, columns=fcols)
        d["site_id"] = f"Hospital_{s_idx}"
        d["age"] = age
        d["sex"] = sex
        frames.append(d)
    return (pd.concat(frames, ignore_index=True), fcols)


def test_harmonize_table_and_audit_report() -> None:
    df, fcols = _build_demo_df(n_per_site=50, seed=4)
    harm_df, audit = harmonize_table(
        df,
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "sex"],
        spline_cols=["age"],
        return_diagnostics=True,
    )
    assert isinstance(harm_df, pd.DataFrame)
    assert isinstance(audit, HarmonizationAudit)
    assert audit.mean_site_eta2_harmonized < audit.mean_site_eta2_raw * 0.05
    assert audit.cov_frob_harmonized < audit.cov_frob_raw * 0.7
    assert audit.oos_site_lr_auc_harmonized is not None
    assert audit.oos_site_lr_auc_raw is not None
    assert audit.oos_site_lr_auc_harmonized < audit.oos_site_lr_auc_raw - 0.2
    assert audit.covar_preservation["age"]["harmonized"] > audit.covar_preservation["age"]["raw"]
    assert audit.covar_preservation["sex"]["harmonized"] >= audit.covar_preservation["sex"]["raw"] - 0.01
    assert audit.mean_site_eta2_adjusted_raw is not None
    assert audit.mean_site_eta2_adjusted_harmonized is not None
    assert audit.mean_site_eta2_adjusted_harmonized < audit.mean_site_eta2_adjusted_raw * 0.05
    assert "Mean Site eta^2" in audit.summary()
    assert "Adj Site eta^2" in audit.summary()


def test_audit_covariate_adjusted_eta2_on_age_imbalanced_cohort_and_multiclass() -> None:
    rng = np.random.default_rng(101)
    fcols = [f"roi_{j}" for j in range(5)]
    w_age = np.array([1.2, -1.0, 0.9, -0.8, 1.1])
    dx_labels = ["CN", "MCI", "AD"]
    dx_effects = {
        "CN": np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        "MCI": np.array([0.7, 0.7, -0.7, -0.7, 0.0]),
        "AD": np.array([1.5, 1.5, -1.5, -1.5, 0.0]),
    }

    frames = []
    # Deliberately strong age imbalance across sites: Site_0 young (20-35), Site_1 mid (40-55), Site_2 older (60-75)
    age_ranges = [(20.0, 35.0), (40.0, 55.0), (60.0, 75.0)]
    for s_idx, (lo, hi) in enumerate(age_ranges):
        n_s = 60
        age = rng.uniform(lo, hi, size=n_s)
        age_z = (age - 47.5) / 15.0
        dx = rng.choice(dx_labels, size=n_s)
        dx_mat = np.vstack([dx_effects[d] for d in dx])
        site_shift = np.full(5, (s_idx - 1) * 1.8)
        x = age_z[:, None] * w_age + dx_mat + site_shift + rng.normal(0.0, 0.4, size=(n_s, 5))
        d = pd.DataFrame(x, columns=fcols)
        d["site_id"] = f"Site_{s_idx}"
        d["age"] = age
        d["dx_group"] = dx
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    harm_df, audit = harmonize_table(
        df,
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age", "dx_group"],
        spline_cols=["age"],
        return_diagnostics=True,
        run_audit_classifiers=False,
    )
    assert isinstance(harm_df, pd.DataFrame)
    # Unadjusted eta^2 remains noticeably > 0 because true age differs across sites
    assert audit.mean_site_eta2_harmonized > 0.15
    # Covariate-adjusted site eta^2 drops close to zero once age & dx_group are accounted for
    assert audit.mean_site_eta2_adjusted_raw is not None
    assert audit.mean_site_eta2_adjusted_harmonized is not None
    assert audit.mean_site_eta2_adjusted_harmonized < 0.02
    assert audit.mean_site_eta2_adjusted_harmonized < audit.mean_site_eta2_adjusted_raw * 0.05

    # Multi-class categorical covariate preservation is evaluated via macro-OVR AUC
    assert "dx_group" in audit.covar_preservation
    assert audit.covar_preservation["dx_group"]["metric"] == "ovr_auc"
    assert audit.covar_preservation["dx_group"]["harmonized"] > 0.85

    # Mismatched lengths or NaN sites fail fast in audit_harmonization
    with pytest.raises(ValueError, match="same length"):
        audit_harmonization(df, harm_df.iloc[:-1], feature_cols=fcols, site_col="site_id", run_classifiers=False)
    df_bad = df.copy()
    df_bad.loc[0, "site_id"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        audit_harmonization(df_bad, harm_df, feature_cols=fcols, site_col="site_id", run_classifiers=False)


def test_cli_fit_transform_transform_and_audit(tmp_path: Path) -> None:
    df, fcols = _build_demo_df(n_per_site=40, seed=19)
    tr_path = tmp_path / "train.tsv"
    te_path = tmp_path / "test.csv"
    out_tr = tmp_path / "train_harm.tsv"
    out_te = tmp_path / "test_harm.csv"
    model_path = tmp_path / "cohort.toho"
    audit_path = tmp_path / "audit.json"
    audit2_path = tmp_path / "audit2.json"

    df.iloc[:90].to_csv(tr_path, sep="\t", index=False)
    df.iloc[90:].to_csv(te_path, index=False)

    rc1 = cli_main(
        [
            "fit-transform",
            "--input",
            str(tr_path),
            "--features-prefix",
            "roi_",
            "--site-col",
            "site_id",
            "--covar-cols",
            "age,sex",
            "--spline-cols",
            "age",
            "--quantile-pre",
            "auto",
            "--out",
            str(out_tr),
            "--save-model",
            str(model_path),
            "--audit-json",
            str(audit_path),
            "--no-classifiers",
        ]
    )
    assert rc1 == 0
    assert out_tr.exists() and model_path.exists() and audit_path.exists()
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    assert payload["mean_site_eta2_harmonized"] < payload["mean_site_eta2_raw"] * 0.1

    rc2 = cli_main(
        [
            "transform",
            "--model",
            str(model_path),
            "--input",
            str(te_path),
            "--out",
            str(out_te),
        ]
    )
    assert rc2 == 0
    assert out_te.exists()
    te_harm_df = pd.read_csv(out_te)
    assert list(te_harm_df.columns) == list(df.columns)
    assert len(te_harm_df) == len(df) - 90

    rc3 = cli_main(
        [
            "audit",
            "--raw",
            str(tr_path),
            "--harmonized",
            str(out_tr),
            "--features",
            ",".join(fcols),
            "--site-col",
            "site_id",
            "--covar-cols",
            "age,sex",
            "--out-json",
            str(audit2_path),
            "--no-classifiers",
        ]
    )
    assert rc3 == 0
    assert audit2_path.exists()

    # Test --audit stdout flag, --spline-cols on audit, and --version
    out_tr2 = tmp_path / "train_harm2.tsv"
    rc4 = cli_main(
        [
            "fit-transform",
            "--input",
            str(tr_path),
            "--features-prefix",
            "roi_",
            "--site-col",
            "site_id",
            "--covar-cols",
            "age,sex",
            "--spline-cols",
            "age",
            "--ridge-alpha",
            "0.05",
            "--n-knots",
            "4",
            "--barycenter-iter",
            "10",
            "--quantile-auto-min-n",
            "30",
            "--out",
            str(out_tr2),
            "--audit",
            "--no-classifiers",
        ]
    )
    assert rc4 == 0 and out_tr2.exists()

    rc5 = cli_main(
        [
            "audit",
            "--raw",
            str(tr_path),
            "--harmonized",
            str(out_tr2),
            "--features-prefix",
            "roi_",
            "--site-col",
            "site_id",
            "--covar-cols",
            "age,sex",
            "--spline-cols",
            "age",
            "--no-classifiers",
        ]
    )
    assert rc5 == 0

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0

    # Test `toho adapt` CLI subcommand on an unseen hospital calibration table
    cal_df = df.iloc[:15].copy()
    cal_df["site_id"] = "NewHospital"
    cal_path = tmp_path / "new_cal.tsv"
    adapted_model_path = tmp_path / "cohort_adapted.toho"
    adapted_out_path = tmp_path / "new_harm.tsv"
    cal_df.to_csv(cal_path, sep="\t", index=False)

    rc6 = cli_main(
        [
            "adapt",
            "--model",
            str(model_path),
            "--calibration",
            str(cal_path),
            "--out-model",
            str(adapted_model_path),
        ]
    )
    assert rc6 == 0 and adapted_model_path.exists()
    rc7 = cli_main(
        [
            "transform",
            "--model",
            str(adapted_model_path),
            "--input",
            str(cal_path),
            "--out",
            str(adapted_out_path),
        ]
    )
    assert rc7 == 0 and adapted_out_path.exists()
