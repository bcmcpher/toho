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
    describe_simulation_presets,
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
    elif preset_name == "imbalanced_sites":
        overrides["n_train_per_site"] = [40, 25, 14, 7, 4]
        overrides["n_test_per_site"] = 10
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
    assert "Preset     :" in coh.summary()

    descs = describe_simulation_presets()
    assert preset_name in descs and len(descs[preset_name]) > 20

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
    with pytest.raises(ValueError, match="must match n_sites"):
        simulate_cohort(n_sites=3, n_train_per_site=[20, 10])
    with pytest.raises(ValueError, match="site_affected_feature_frac"):
        simulate_cohort(site_affected_feature_frac=0.0)
    with pytest.raises(ValueError, match="lod_quantile"):
        simulate_cohort(lod_quantile=0.6)


def test_variable_site_counts_sparse_artifacts_dirty_qc_and_multimodal_invariants() -> None:
    # 1. Explicit per-site sample count array auto-infers n_sites & exact site counts
    counts = [60, 30, 15, 5]
    c_imb = simulate_cohort(n_train_per_site=counts, n_test_per_site=12, n_vendors=2, seed=201)
    assert c_imb.spec.n_sites == 4
    assert "vendor" in c_imb.train_df.columns
    for idx, expected_n in enumerate(counts):
        assert int((c_imb.train_df["site_id"] == f"Site_{idx}").sum()) == expected_n

    # Power-law site_size_imbalance produces strictly non-uniform counts (Site_0 > Site_last)
    c_zipf = simulate_cohort(n_sites=6, n_train_per_site=40, site_size_imbalance=1.1, seed=202)
    sc = c_zipf.metadata["site_train_counts"]
    assert sc["Site_0"] > sc["Site_5"] * 2

    # Longitudinal per-site subject counts
    c_l_imb = simulate_cohort(
        "longitudinal_nested", n_subjects_per_site=[30, 15, 6], visits_per_subject=3, seed=203
    )
    assert c_l_imb.spec.n_sites == 3
    assert c_l_imb.full_df["subject_id"].nunique() == 51

    # 2. Sparse site effects: clean features have EXACT zero site distortion (x_obs == x_true)
    c_sparse = simulate_cohort(
        n_sites=4,
        n_features=10,
        n_train_per_site=25,
        n_test_per_site=15,
        site_affected_feature_frac=0.4,
        feature_scale_log10_sd=2.0,
        collinear_feature_pairs=2,
        seed=204,
    )
    clean_cols = c_sparse.metadata["clean_feature_cols"]
    assert len(clean_cols) == 6
    clean_idx = [c_sparse.feature_cols.index(c) for c in clean_cols]
    assert np.allclose(
        c_sparse.train_df[clean_cols].to_numpy(),
        c_sparse.x_true_train[:, clean_idx],
        atol=1e-12,
    )
    # Mixed feature scales span > 2 orders of magnitude
    scales = c_sparse.metadata["feature_scales"]
    assert float(np.max(scales) / np.min(scales)) > 100.0
    # Near-collinear feature pairs inside affected block have high correlation
    x_tr_arr = c_sparse.train_df[c_sparse.feature_cols].to_numpy()
    assert abs(float(np.corrcoef(x_tr_arr[:, 0], x_tr_arr[:, 3])[0, 1])) > 0.90

    # 3. Dirty QC: binned ages, mislabeled sites, QC spikes, and unobserved biological confounder
    c_dirty = simulate_cohort("dirty_qc", n_train_per_site=60, n_test_per_site=40, seed=205)
    assert np.allclose(c_dirty.train_df["age"].to_numpy() % 5.0, 0.0, atol=1e-12)
    assert "true_site_test" in c_dirty.metadata
    assert bool(np.any(c_dirty.metadata["true_site_test"] != c_dirty.test_df["site_id"].to_numpy()))
    assert bool(np.any(c_dirty.metadata["qc_outlier_mask_train"]))
    assert "unobserved_confounder_test" in c_dirty.metadata
    assert "unobserved_confounder" not in c_dirty.covar_cols

    # 4. Multimodal subtypes + LOD censoring floor
    c_mm = simulate_cohort("multimodal_subtypes", n_train_per_site=50, n_test_per_site=30, seed=206)
    assert "subtype_test" in c_mm.metadata
    assert set(c_mm.metadata["subtype_test"].tolist()).issubset({0, 1, 2})
    floors = c_mm.metadata["lod_floors"]
    assert np.all(c_mm.train_df[c_mm.feature_cols].to_numpy() >= floors[None, :] - 1e-12)
