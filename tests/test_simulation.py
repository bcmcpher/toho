"""Unit tests for the unified `toho.simulation` API, presets, compositions, and invariants."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from toho import (
    SimulatedCohort,
    SimulationSpec,
    TohoHarmonizer,
    TohoRegimeWarning,
    list_simulation_presets,
    simulate_cohort,
)
from toho.simulation import shash_b_unwarp, shash_b_warp


def test_shash_b_warp_unwarp_exact_inverse_and_standardized_moments() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(size=(20_000, 3))
    eps = np.array([[0.0, 0.55, -0.45]])
    delta = np.array([[1.0, 0.80, 1.25]])

    w = shash_b_warp(z, eps, delta)
    assert np.allclose(np.mean(w, axis=0), 0.0, atol=0.05)
    assert np.allclose(np.std(w, axis=0), 1.0, atol=0.05)

    z_rec = shash_b_unwarp(w, eps, delta)
    assert np.allclose(z_rec, z, atol=1e-10)


@pytest.mark.parametrize("preset_name", list_simulation_presets())
def test_all_presets_generate_valid_cohorts_and_fit_toho(preset_name: str) -> None:
    # Shrink sample counts slightly for fast parameterized smoke coverage across all 14 presets
    overrides: dict[str, object] = {"seed": 101}
    if preset_name == "high_dim":
        overrides["n_features"] = 24
    elif not preset_name.startswith("longitudinal_"):
        overrides["n_train_per_site"] = 20
        overrides["n_test_per_site"] = 10
    else:
        overrides["n_subjects"] = 24

    coh = simulate_cohort(preset_name, **overrides)
    assert isinstance(coh, SimulatedCohort)
    assert len(coh.train_df) == coh.x_true_train.shape[0]
    assert len(coh.test_df) == coh.x_true_test.shape[0]
    assert len(coh.full_df) == len(coh.train_df) + len(coh.test_df)
    assert coh.x_true_full.shape == (len(coh.full_df), len(coh.feature_cols))
    assert np.all(np.isfinite(coh.train_df[coh.feature_cols].to_numpy()))
    assert np.all(np.isfinite(coh.test_df[coh.feature_cols].to_numpy()))
    assert "SimulatedCohort" in coh.summary()

    # Verify every preset plugs straight into TohoHarmonizer without error
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        harm = TohoHarmonizer(
            feature_cols=coh.feature_cols,
            site_col=coh.site_col,
            covar_cols=coh.covar_cols or None,
            spline_cols=coh.spline_cols or None,
            subject_col=coh.subject_col,
            random_slope_col=coh.random_slope_col,
            quantile_pre="auto",
        ).fit(coh.train_df)
        out_te = harm.transform(coh.test_df)
    assert isinstance(out_te, pd.DataFrame)
    assert np.all(np.isfinite(out_te[coh.feature_cols].to_numpy()))


def test_composable_stress_combination_and_invariants() -> None:
    # Combine disjoint ages + heteroscedasticity + SHASH + BART IQM drift + test tail outliers
    coh = simulate_cohort(
        n_sites=4,
        n_features=12,
        n_train_per_site=25,
        n_test_per_site=20,
        age_overlap="disjoint",
        heteroscedastic=True,
        bio_shash_eps=0.3,
        site_shash_eps_sd=0.4,
        site_age_slope_sd=0.3,
        bart_iqm_drift=True,
        patient_frac=0.25,
        seed=55,
    )
    assert "iqm_cols" in coh.metadata
    for col in coh.metadata["iqm_cols"]:
        assert col in coh.train_df.columns
    assert coh.is_patient_test is not None and int(coh.is_patient_test.sum()) > 0
    assert coh.outlier_mask_test is not None and bool(coh.outlier_mask_test.any())
    assert coh.mahalanobis_true_test is not None and len(coh.mahalanobis_true_test) == len(coh.test_df)

    # Disjoint age ranges across sites: max(Site_k) < min(Site_{k+1})
    for k in range(3):
        a_lo = coh.train_df.loc[coh.train_df["site_id"] == f"Site_{k}", "age"]
        a_hi = coh.train_df.loc[coh.train_df["site_id"] == f"Site_{k + 1}", "age"]
        assert float(a_lo.max()) < float(a_hi.min())

    # Deterministic reproducibility with identical seed
    coh_same = simulate_cohort(coh.spec)
    assert np.allclose(
        coh.train_df[coh.feature_cols].to_numpy(),
        coh_same.train_df[coh_same.feature_cols].to_numpy(),
        atol=0.0,
    )


def test_constrained_domains_and_longitudinal_invariants() -> None:
    c_pos = simulate_cohort(domain="positive", n_train_per_site=20, n_test_per_site=10, seed=1)
    assert np.all(c_pos.train_df[c_pos.feature_cols].to_numpy() > 0.0)

    c_bnd = simulate_cohort(domain="bounded", n_train_per_site=20, n_test_per_site=10, seed=2)
    vals_bnd = c_bnd.train_df[c_bnd.feature_cols].to_numpy()
    assert np.all((vals_bnd > 0.0) & (vals_bnd < 1.0))

    c_zi = simulate_cohort(domain="zero_inflated", n_train_per_site=30, n_test_per_site=10, seed=3)
    vals_zi = c_zi.train_df[c_zi.feature_cols].to_numpy()
    assert np.all(vals_zi >= 0.0)
    assert float(np.mean(vals_zi == 0.0)) > 0.10

    c_upg = simulate_cohort("longitudinal_upgrades", n_subjects=40, seed=4)
    assert c_upg.subject_col == "subject_id"
    assert c_upg.random_slope_col == "time"
    tr_subjs = set(c_upg.train_df["subject_id"].unique())
    te_subjs = set(c_upg.test_df["subject_id"].unique())
    assert tr_subjs.isdisjoint(te_subjs)
    # Verify some subjects actually upgraded across >1 site
    sites_per_subj = c_upg.full_df.groupby("subject_id")["site_id"].nunique()
    assert int((sites_per_subj > 1).sum()) > 0


def test_simulation_error_handling() -> None:
    with pytest.raises(ValueError, match="Unknown simulation preset"):
        simulate_cohort("nonexistent_preset")
    with pytest.raises(ValueError, match="Unknown SimulationSpec override"):
        simulate_cohort("balanced_gaussian", bogus_param=123)
    with pytest.raises(TypeError, match="preset must be"):
        simulate_cohort(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        simulate_cohort(SimulationSpec(n_sites=0))
