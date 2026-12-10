"""Headless unit tests for `toho.plotting` and CLI `--plot-out` integration."""

from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from toho import (  # noqa: E402
    TohoHarmonizer,
    plot_covariance_and_maps,
    plot_covariate_trajectory,
    plot_feature_impact,
    plot_harmonization_report,
    plot_longitudinal_trajectories,
    plot_pca_alignment,
    plot_simulated_cohort_comparison,
    simulate_cohort,
)
from toho.cli import main as cli_main  # noqa: E402
from toho.plotting import _import_matplotlib  # noqa: E402


@pytest.fixture(scope="module")
def pcn_bundle() -> dict[str, Any]:
    """Fit a heteroscedastic harmonizer on a small `pcn_shash` simulated cohort."""
    coh = simulate_cohort("pcn_shash", n_sites=4, n_features=10, n_train_per_site=40, n_test_per_site=25, seed=11)
    harm = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col="site_id",
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        heteroscedastic=True,
    ).fit(coh.train_df)
    harm_train = harm.transform(coh.train_df)
    harm_test = harm.transform(coh.test_df)
    return {
        "coh": coh,
        "harm": harm,
        "harm_train": harm_train,
        "harm_test": harm_test,
    }


def test_import_toho_does_not_load_matplotlib() -> None:
    """Core `import toho` must remain lightweight and never eagerly import matplotlib."""
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, toho; assert 'matplotlib' not in sys.modules"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_missing_matplotlib_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing matplotlib produces an actionable ImportError mentioning `toho[plot]`."""
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    with pytest.raises(ImportError, match=r"toho\[plot\]"):
        _import_matplotlib()


def test_plot_pca_alignment_flexible_aesthetics(pcn_bundle: dict[str, Any], tmp_path: Path) -> None:
    """Test 2-panel, 3-panel with ground truth, and arbitrary color/shape/size mappings."""
    coh = pcn_bundle["coh"]
    harm_test = pcn_bundle["harm_test"]

    # 3-panel with external arrays for shape_by and size_by
    out_png = tmp_path / "pca_3panel.png"
    fig = plot_pca_alignment(
        coh.test_df,
        harm_test,
        coh.feature_cols,
        x_true=coh.x_true_test,
        color_by="site_id",
        shape_by=coh.is_patient_test,
        size_by=coh.mahalanobis_true_test,
        shape_label="Patient status",
        size_label="Mahalanobis D",
        title="PCN SHASH PCA Alignment",
        save_path=out_png,
    )
    assert len(fig.axes) == 3
    leg = fig.axes[-1].get_legend()
    assert leg is not None
    leg_texts = [t.get_text() for t in leg.get_texts()]
    assert "[Patient status]" in leg_texts and "[Mahalanobis D]" in leg_texts
    assert out_png.exists() and out_png.stat().st_size > 1000
    plt.close(fig)

    # 2-panel with continuous color_by (creates colorbar axis), categorical size_by, shared_basis=False
    fig2 = plot_pca_alignment(
        coh.test_df,
        harm_test,
        coh.feature_cols,
        color_by="age",
        shape_by="sex",
        size_by="site_id",
        show_ellipses=False,
        shared_basis=False,
    )
    assert len(fig2.axes) == 3  # 2 scatter panels + 1 colorbar axis
    plt.close(fig2)

    # Scalar numeric size_by + 1-feature edge case
    fig3 = plot_pca_alignment(
        coh.test_df,
        harm_test,
        [coh.feature_cols[0]],
        size_by=48.0,
    )
    assert len(fig3.axes) == 2
    plt.close(fig3)


def test_plot_pca_alignment_validation_errors(pcn_bundle: dict[str, Any]) -> None:
    """Invalid aesthetic specs or ground-truth shape raise clear errors."""
    coh = pcn_bundle["coh"]
    harm_test = pcn_bundle["harm_test"]

    with pytest.raises(ValueError, match="not found"):
        plot_pca_alignment(coh.test_df, harm_test, coh.feature_cols, color_by="nonexistent_col")

    with pytest.raises(ValueError, match="length"):
        plot_pca_alignment(coh.test_df, harm_test, coh.feature_cols, shape_by=np.zeros(3))

    with pytest.raises(TypeError, match="scalar boolean"):
        plot_pca_alignment(coh.test_df, harm_test, coh.feature_cols, size_by=True)

    with pytest.raises(ValueError, match="x_true shape"):
        plot_pca_alignment(coh.test_df, harm_test, coh.feature_cols, x_true=np.zeros((2, 2)))


def test_plot_feature_impact_variants(pcn_bundle: dict[str, Any]) -> None:
    """Test feature impact dumbbell + scatter with and without covariates, x_true, and feature aesthetics."""
    coh = pcn_bundle["coh"]
    harm_test = pcn_bundle["harm_test"]
    n_p = len(coh.feature_cols)

    # With covariates, ground truth, and custom per-feature aesthetics
    tags = ["affected" if i < n_p // 2 else "clean" for i in range(n_p)]
    groups = ["cortex" if i % 2 == 0 else "subcortex" for i in range(n_p)]
    weights = np.linspace(1.0, 5.0, n_p)

    fig = plot_feature_impact(
        coh.test_df,
        harm_test,
        coh.feature_cols,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        x_true=coh.x_true_test,
        color_by=tags,
        shape_by=groups,
        size_by=weights,
        top_n=8,
    )
    assert len(fig.axes) == 2
    assert "Ground-Truth" in fig.axes[1].get_ylabel()
    plt.close(fig)

    # Without covariates or x_true (default continuous eta_harm color adds a colorbar axis)
    fig2 = plot_feature_impact(
        coh.test_df,
        harm_test,
        coh.feature_cols,
    )
    assert len(fig2.axes) == 3
    assert "Reduction" in fig2.axes[1].get_ylabel()
    plt.close(fig2)


def test_plot_covariance_and_maps(pcn_bundle: dict[str, Any]) -> None:
    """Test 2-panel covariance heatmaps and 3-panel Monge-Brenier map panel."""
    coh = pcn_bundle["coh"]
    harm = pcn_bundle["harm"]
    harm_test = pcn_bundle["harm_test"]

    # Without harmonizer -> 2 heatmaps + 2 colorbars
    fig2 = plot_covariance_and_maps(coh.test_df, harm_test, coh.feature_cols)
    assert len(fig2.axes) == 4
    plt.close(fig2)

    # With harmonizer + covariate adjustment -> 3 heatmaps + 3 colorbars
    fig3 = plot_covariance_and_maps(
        coh.test_df,
        harm_test,
        coh.feature_cols,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        harmonizer=harm,
        site_for_map="Site_0",
    )
    assert len(fig3.axes) == 6
    assert "Covariate-Adj." in fig3.axes[0].get_title()
    plt.close(fig3)

    with pytest.raises(ValueError, match="not in fitted sites"):
        plot_covariance_and_maps(
            coh.test_df,
            harm_test,
            coh.feature_cols,
            harmonizer=harm,
            site_for_map="Missing_Site",
        )


def test_plot_covariate_trajectory_variants(pcn_bundle: dict[str, Any]) -> None:
    """Test raw/harm/ground-truth covariate trajectory plots with bands and aesthetics."""
    coh = pcn_bundle["coh"]
    harm_test = pcn_bundle["harm_test"]

    # 3-panel with 2D x_true + feature_idx
    fig = plot_covariate_trajectory(
        coh.test_df,
        harm_test,
        coh.feature_cols[0],
        x_col="age",
        x_true=coh.x_true_test,
        feature_idx=0,
        color_by="site_id",
        shape_by=coh.is_patient_test,
        size_by=coh.mahalanobis_true_test,
        show_bands=True,
    )
    assert len(fig.axes) == 3
    plt.close(fig)

    # 3-panel with 1D x_true and bands disabled
    fig2 = plot_covariate_trajectory(
        coh.test_df,
        harm_test,
        coh.feature_cols[0],
        x_col="age",
        x_true=coh.x_true_test[:, 0],
        show_bands=False,
    )
    assert len(fig2.axes) == 3
    plt.close(fig2)

    # Non-numeric covariate raises ValueError
    with pytest.raises(ValueError, match="must be numeric"):
        plot_covariate_trajectory(
            coh.test_df,
            harm_test,
            coh.feature_cols[0],
            x_col="sex",
        )


def test_plot_longitudinal_trajectories() -> None:
    """Test repeated-measures spaghetti plot highlighting site-switching subjects."""
    coh = simulate_cohort("longitudinal_upgrades", n_features=6, seed=5)
    harm = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col="site_id",
        covar_cols=coh.covar_cols,
        subject_col=coh.subject_col,
        random_slope_col=coh.random_slope_col,
        lme_solver="reml",
    ).fit(coh.train_df)
    harm_train = harm.transform(coh.train_df)

    fig = plot_longitudinal_trajectories(
        coh.train_df,
        harm_train,
        coh.feature_cols[0],
        subject_col=coh.subject_col or "subject_id",
        time_col=coh.random_slope_col or "time",
        color_by="site_id",
        shape_by="dx",
        size_by=np.abs(coh.train_df[coh.feature_cols[0]].to_numpy(dtype=float)),
        max_subjects=18,
    )
    assert len(fig.axes) == 2
    plt.close(fig)


def test_plot_harmonization_report_modes(pcn_bundle: dict[str, Any]) -> None:
    """Test 2x2 report in covariate mode, no-covariate CovFrob mode, and longitudinal mode."""
    coh = pcn_bundle["coh"]
    harm_test = pcn_bundle["harm_test"]

    # Mode 1: with numeric covariate + x_true + custom aesthetics
    fig1 = plot_harmonization_report(
        coh.test_df,
        harm_test,
        coh.feature_cols,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        x_true=coh.x_true_test,
        color_by="site_id",
        shape_by=coh.is_patient_test,
        size_by=coh.mahalanobis_true_test,
    )
    assert len(fig1.axes) >= 4
    plt.close(fig1)

    # Mode 2: no covariates -> bottom-right falls back to CovFrob delta heatmap
    fig2 = plot_harmonization_report(
        coh.test_df,
        harm_test,
        coh.feature_cols,
    )
    assert len(fig2.axes) >= 4
    plt.close(fig2)

    # Mode 3: longitudinal report
    coh_l = simulate_cohort("longitudinal_upgrades", n_features=6, seed=9)
    harm_l = TohoHarmonizer(
        feature_cols=coh_l.feature_cols,
        site_col="site_id",
        covar_cols=coh_l.covar_cols,
        subject_col=coh_l.subject_col,
    ).fit(coh_l.train_df)
    harm_l_train = harm_l.transform(coh_l.train_df)
    fig3 = plot_harmonization_report(
        coh_l.train_df,
        harm_l_train,
        coh_l.feature_cols,
        covar_cols=coh_l.covar_cols,
        subject_col=coh_l.subject_col,
        time_col=coh_l.random_slope_col,
    )
    assert len(fig3.axes) >= 4
    plt.close(fig3)


def test_plot_simulated_cohort_comparison(pcn_bundle: dict[str, Any], tmp_path: Path) -> None:
    """Test SimulatedCohort convenience wrapper across test, train, full, and invalid splits."""
    coh = pcn_bundle["coh"]
    harm_train = pcn_bundle["harm_train"]
    harm_test = pcn_bundle["harm_test"]

    out_path = tmp_path / "sim_report.png"
    fig_test = plot_simulated_cohort_comparison(
        coh,
        harm_test,
        split="test",
        color_by="site_id",
        shape_by=coh.is_patient_test,
        size_by=coh.mahalanobis_true_test,
        save_path=out_path,
    )
    assert out_path.exists() and out_path.stat().st_size > 1000
    plt.close(fig_test)

    fig_train = plot_simulated_cohort_comparison(coh, harm_train, split="train")
    plt.close(fig_train)

    full_harm = pd.concat([harm_train, harm_test], ignore_index=True)
    fig_full = plot_simulated_cohort_comparison(coh, full_harm, split="full")
    plt.close(fig_full)

    with pytest.raises(ValueError, match="split must be"):
        plot_simulated_cohort_comparison(coh, harm_test, split="invalid")  # type: ignore[arg-type]


def test_cli_plot_out_fit_transform_and_audit(pcn_bundle: dict[str, Any], tmp_path: Path) -> None:
    """Verify `--plot-out` writes non-empty PNG dashboards in both fit-transform and audit CLI commands."""
    coh = pcn_bundle["coh"]
    in_tsv = tmp_path / "raw.tsv"
    out_tsv = tmp_path / "harm.tsv"
    ft_plot = tmp_path / "ft_report.png"
    au_plot = tmp_path / "audit_report.png"
    coh.train_df.to_csv(in_tsv, sep="\t", index=False)

    rc_ft = cli_main(
        [
            "fit-transform",
            "--input",
            str(in_tsv),
            "--out",
            str(out_tsv),
            "--features-prefix",
            "f",
            "--site-col",
            "site_id",
            "--covar-cols",
            "age,sex",
            "--spline-cols",
            "age",
            "--plot-out",
            str(ft_plot),
        ]
    )
    assert rc_ft == 0
    assert ft_plot.exists() and ft_plot.stat().st_size > 1000

    rc_au = cli_main(
        [
            "audit",
            "--raw",
            str(in_tsv),
            "--harmonized",
            str(out_tsv),
            "--features-prefix",
            "f",
            "--site-col",
            "site_id",
            "--covar-cols",
            "age,sex",
            "--no-classifiers",
            "--plot-out",
            str(au_plot),
        ]
    )
    assert rc_au == 0
    assert au_plot.exists() and au_plot.stat().st_size > 1000
