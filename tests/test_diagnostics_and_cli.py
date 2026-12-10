"""Unit tests for `harmonize_table`, `audit_harmonization`, and the `toho` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from toho import HarmonizationAudit, harmonize_table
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
    assert audit.covar_preservation["sex"]["harmonized"] > audit.covar_preservation["sex"]["raw"]
    assert "Mean Site eta^2" in audit.summary()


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
