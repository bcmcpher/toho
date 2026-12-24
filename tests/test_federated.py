"""Unit tests for the federated fit (`toho.federated`)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from toho import (
    SiteQuantileStats,
    SiteRound1Stats,
    SiteRound2Stats,
    SiteSchemaStats,
    TohoHarmonizer,
    aggregate_round1_stats,
    aggregate_round2_stats,
    build_shared_covariate_template,
    compute_site_quantile_stats,
    compute_site_round1_stats,
    compute_site_round2_stats,
    compute_site_schema_stats,
    extract_site_harmonizer,
    fit_federated,
    simulate_cohort,
)


def _split_by_site(df: pd.DataFrame, site_col: str = "site_id") -> dict[str, pd.DataFrame]:
    return {
        str(s): grp.reset_index(drop=True)
        for s, grp in df.groupby(site_col, sort=True)
    }


@pytest.mark.parametrize("quantile_pre", [False, True, "auto"])
@pytest.mark.parametrize("reference_site", [None, "Site_1"])
def test_federated_dataframe_equals_robust_false_pooled_fit(
    quantile_pre: bool | Literal["auto"],
    reference_site: str | None,
) -> None:
    coh = simulate_cohort(
        "pcn_shash",
        n_sites=5,
        n_features=12,
        n_train_per_site=[700, 600, 560, 540, 520],  # enough rows for all 101 quantiles
        n_test_per_site=20,
        include_dx="multiclass",
        heteroscedastic=False,
        seed=701,
    )
    pooled = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col=coh.site_col,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=quantile_pre,
        reference_site=reference_site,
        robust=False,
    ).fit(coh.train_df)
    bounds = {c: (coh.train_df[c].min(), coh.train_df[c].max()) for c in coh.spline_cols}

    fed, report = TohoHarmonizer.fit_federated(
        _split_by_site(coh.train_df, coh.site_col),
        feature_cols=coh.feature_cols,
        site_col=coh.site_col,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=quantile_pre,
        reference_site=reference_site,
        spline_bounds=bounds,
    )

    assert fed.quantile_active_ == pooled.quantile_active_
    assert report.n_sites == 5
    assert report.n_samples_total == len(coh.train_df)
    assert report.total_payload_bytes > 0
    assert "Federated Fit Report" in report.summary()
    assert "robust=False" in report.summary() and report.min_cell_n_guardrail == 5

    out_pooled = pooled.transform(coh.test_df)
    out_fed = fed.transform(coh.test_df)
    assert isinstance(out_pooled, pd.DataFrame) and isinstance(out_fed, pd.DataFrame)
    max_diff = float(
        np.max(np.abs(out_pooled[coh.feature_cols].to_numpy() - out_fed[coh.feature_cols].to_numpy()))
    )
    assert max_diff < 1e-10

    # Exact analytical inverse also matches on federated harmonizer
    rec_fed = fed.inverse_transform(out_fed)
    assert isinstance(rec_fed, pd.DataFrame)
    assert np.allclose(rec_fed[coh.feature_cols].to_numpy(), coh.test_df[coh.feature_cols].to_numpy(), atol=1e-9)


def test_federated_numpy_and_no_covariate_equivalence_on_imbalanced_sites() -> None:
    coh = simulate_cohort(
        n_train_per_site=[110, 55, 25, 10, 6],
        n_test_per_site=15,
        n_features=14,
        seed=702,
    )
    x_tr = coh.train_df[coh.feature_cols].to_numpy(dtype=np.float64)
    s_tr = coh.train_df["site_id"].astype(str).to_numpy()
    c_tr = coh.train_df[["age"]].to_numpy(dtype=np.float64)
    x_te = coh.test_df[coh.feature_cols].to_numpy(dtype=np.float64)
    s_te = coh.test_df["site_id"].astype(str).to_numpy()
    c_te = coh.test_df[["age"]].to_numpy(dtype=np.float64)

    # 1. NumPy with covariates
    pooled_c = TohoHarmonizer(quantile_pre=False).fit(x_tr, sites=s_tr, covars=c_tr)
    site_tuples_c = {
        s: (x_tr[s_tr == s], c_tr[s_tr == s]) for s in sorted(np.unique(s_tr).tolist())
    }
    fed_c, rep_c = fit_federated(site_tuples_c, quantile_pre=False, min_site_n=5)
    assert rep_c.n_rounds == 2
    assert np.allclose(
        pooled_c.transform(x_te, sites=s_te, covars=c_te),
        fed_c.transform(x_te, sites=s_te, covars=c_te),
        atol=1e-10,
    )

    # 2. NumPy without covariates
    pooled_0 = TohoHarmonizer(quantile_pre=False).fit(x_tr, sites=s_tr)
    site_tuples_0: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        s: (x_tr[s_tr == s], None) for s in sorted(np.unique(s_tr).tolist())
    }
    fed_0, rep_0 = fit_federated(site_tuples_0, quantile_pre=False, min_site_n=5)
    assert rep_0.n_rounds == 2
    assert np.allclose(
        pooled_0.transform(x_te, sites=s_te),
        fed_0.transform(x_te, sites=s_te),
        atol=1e-10,
    )


def test_federated_privacy_guardrail_and_per_site_extraction(tmp_path: Path) -> None:
    coh = simulate_cohort(
        n_train_per_site=[50, 30, 4],
        n_test_per_site=15,
        n_features=8,
        seed=703,
    )
    site_dfs = _split_by_site(coh.train_df)

    # Default min_site_n=5 blocks Site_2 (n=4)
    with pytest.raises(ValueError, match="Privacy disclosure guardrail"):
        fit_federated(site_dfs, feature_cols=coh.feature_cols, covar_cols=coh.covar_cols, min_site_n=5)

    # Lower limits succeed and match pooled
    fed, _ = fit_federated(
        site_dfs,
        feature_cols=coh.feature_cols,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=False,
        min_site_n=3,
        min_cell_n=0,
        spline_bounds={c: (coh.train_df[c].min(), coh.train_df[c].max()) for c in coh.spline_cols},
    )
    pooled = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=False,
    ).fit(coh.train_df)
    out_fed_all = fed.transform(coh.test_df)
    out_pooled_all = pooled.transform(coh.test_df)
    assert isinstance(out_fed_all, pd.DataFrame) and isinstance(out_pooled_all, pd.DataFrame)
    assert np.allclose(
        out_fed_all[coh.feature_cols].to_numpy(),
        out_pooled_all[coh.feature_cols].to_numpy(),
        atol=1e-10,
    )

    # Extract private per-site model for Site_0 only
    site0_model = extract_site_harmonizer(fed, "Site_0")
    assert list(site0_model.bw_map_.site_maps_.keys()) == ["Site_0"]
    assert list(site0_model.site_counts_.keys()) == ["Site_0"]

    s0_test = coh.test_df[coh.test_df["site_id"] == "Site_0"].reset_index(drop=True)
    s1_test = coh.test_df[coh.test_df["site_id"] == "Site_1"].reset_index(drop=True)
    s0_out = site0_model.transform(s0_test)
    s0_full = fed.transform(s0_test)
    assert isinstance(s0_out, pd.DataFrame) and isinstance(s0_full, pd.DataFrame)
    assert np.allclose(s0_out[coh.feature_cols].to_numpy(), s0_full[coh.feature_cols].to_numpy(), atol=1e-12)

    # Other sites pass through untouched on Site_0's private model
    s1_out = site0_model.transform(s1_test)
    assert isinstance(s1_out, pd.DataFrame)
    assert np.allclose(s1_out[coh.feature_cols].to_numpy(), s1_test[coh.feature_cols].to_numpy(), atol=1e-12)

    # Private model saves & reloads cleanly via .toho
    p = tmp_path / "site0_private.toho"
    site0_model.save(p)
    reloaded = TohoHarmonizer.load(p)
    assert list(reloaded.bw_map_.site_maps_.keys()) == ["Site_0"]
    s0_re = reloaded.transform(s0_test)
    assert isinstance(s0_re, pd.DataFrame)
    assert np.allclose(s0_re[coh.feature_cols].to_numpy(), s0_out[coh.feature_cols].to_numpy(), atol=1e-12)


def test_federated_npz_stats_file_exchange_round_trip(tmp_path: Path) -> None:
    """Verify full file-based pickle-free .npz stats exchange across decoupled sites."""
    coh = simulate_cohort(n_sites=3, n_features=6, n_train_per_site=35, n_test_per_site=10, seed=704)
    site_dfs = _split_by_site(coh.train_df)

    # Schema round via disk files
    schema_loaded: list[SiteSchemaStats] = []
    for s, df_s in site_dfs.items():
        st = compute_site_schema_stats(
            s, df_s, feature_cols=coh.feature_cols, covar_cols=coh.covar_cols, spline_cols=coh.spline_cols
        )
        p_file = st.save(tmp_path / f"{s}_schema.npz")
        schema_loaded.append(SiteSchemaStats.load(p_file))
    fcols, tmpl = build_shared_covariate_template(
        schema_loaded, covar_cols=coh.covar_cols, spline_cols=coh.spline_cols
    )

    # Round 1 via disk files
    r1_loaded: list[SiteRound1Stats] = []
    for s, df_s in site_dfs.items():
        st1 = compute_site_round1_stats(s, df_s[fcols].to_numpy(dtype=np.float64), tmpl.transform(df_s))
        p_file = st1.save(tmp_path / f"{s}_r1.npz")
        r1_loaded.append(SiteRound1Stats.load(p_file))
    r1_agg = aggregate_round1_stats(r1_loaded)
    assert r1_agg.beta is not None and r1_agg.cov_mean is not None and r1_agg.cov_scale is not None

    # Quantile stats serialization smoke check + Round 2 via disk files
    r2_loaded: list[SiteRound2Stats] = []
    for s, df_s in site_dfs.items():
        c_raw = tmpl.transform(df_s)
        assert c_raw is not None
        c_std = (c_raw - r1_agg.cov_mean) / r1_agg.cov_scale
        resid_s = df_s[fcols].to_numpy(dtype=np.float64) - c_std @ r1_agg.beta

        qs = compute_site_quantile_stats(s, resid_s)
        qs_re = SiteQuantileStats.load(qs.save(tmp_path / f"{s}_q.npz"))
        assert np.allclose(qs_re.knots, qs.knots, atol=1e-12)

        z_s = (resid_s - r1_agg.resid_mean) / r1_agg.resid_scale
        st2 = compute_site_round2_stats(s, z_s)
        r2_loaded.append(SiteRound2Stats.load(st2.save(tmp_path / f"{s}_r2.npz")))

    bw_fed = aggregate_round2_stats(r2_loaded)
    assert bw_fed.is_fitted_
    assert sorted(bw_fed.site_maps_.keys()) == ["Site_0", "Site_1", "Site_2"]


def test_federated_rejects_a_covariate_with_different_types_between_sites() -> None:
    coh = simulate_cohort(n_sites=3, n_features=4, n_train_per_site=40, n_test_per_site=5, seed=705)
    tables = _split_by_site(coh.train_df)
    for i, tbl in enumerate(tables.values()):
        is_patient = np.arange(len(tbl)) % 2
        tbl["dx"] = is_patient if i == 1 else np.where(is_patient, "pat", "ctl")
    with pytest.raises(ValueError, match=r"\['dx'\].*'Site_0' and 'Site_1'"):
        fit_federated(tables, feature_cols=coh.feature_cols, covar_cols=["dx"])


def _case_mix_cohort(n_per_site: int = 520, seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    """Return three sites with skewed features and 20%, 50% and 80% patients."""
    rng = np.random.default_rng(seed)
    fcols = [f"f{j}" for j in range(5)]
    parts: list[pd.DataFrame] = []
    for i, share in enumerate([0.2, 0.5, 0.8]):
        patient = rng.random(n_per_site) < share
        age = rng.uniform(20.0, 70.0, n_per_site)
        x = rng.gamma(2.0, 1.0, (n_per_site, 5)) ** (1.0 + 0.3 * i) + i + 0.03 * age[:, None]
        x += 0.8 * patient[:, None] * np.linspace(0.0, 2.0, 5)
        parts.append(
            pd.DataFrame(x, columns=fcols).assign(
                site_id=f"S{i}",
                age=age,
                sex=rng.choice(["F", "M"], n_per_site),
                dx=np.where(patient, "pat", "ctl"),
                score=2.0 * patient + rng.normal(size=n_per_site),
            )
        )
    return (pd.concat(parts, ignore_index=True), fcols)


def _values(model: TohoHarmonizer, df: pd.DataFrame, fcols: list[str]) -> np.ndarray:
    out = model.transform(df)
    assert isinstance(out, pd.DataFrame)
    return out[fcols].to_numpy(dtype=np.float64)


@pytest.mark.parametrize("quantile_pre", [False, True, "auto"])
@pytest.mark.parametrize("reference_site", [None, "S1"])
@pytest.mark.parametrize("covar_cols", [None, ["sex", "age"]])
def test_federated_fit_only_covariates_equal_pooled_fit(
    tmp_path: Path,
    quantile_pre: bool | Literal["auto"],
    reference_site: str | None,
    covar_cols: list[str] | None,
) -> None:
    df, fcols = _case_mix_cohort()
    spline_cols = ["age"] if covar_cols else None
    pooled = TohoHarmonizer(
        feature_cols=fcols,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        fit_only_covar_cols=["dx", "score"],
        quantile_pre=quantile_pre,
        reference_site=reference_site,
        robust=False,
    ).fit(df)
    fed, _ = TohoHarmonizer.fit_federated(
        _split_by_site(df),
        feature_cols=fcols,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        fit_only_covar_cols=["dx", "score"],
        quantile_pre=quantile_pre,
        reference_site=reference_site,
        spline_bounds={"age": (df["age"].min(), df["age"].max())} if spline_cols else None,
    )
    assert fed.quantile_active_ == pooled.quantile_active_
    assert (fed.beta_ is None) == (covar_cols is None)
    assert fed.fit_only_beta_ is not None and pooled.fit_only_beta_ is not None
    np.testing.assert_allclose(fed.fit_only_beta_, pooled.fit_only_beta_, atol=1e-10)

    new, _ = _case_mix_cohort(n_per_site=40, seed=1)
    expected = _values(pooled, new, fcols)
    np.testing.assert_allclose(_values(fed, new, fcols), expected, atol=1e-10)

    # The label is not used, and can be absent
    without = new.drop(columns=["dx", "score"])
    flipped = new.assign(dx=np.where(new["dx"] == "pat", "ctl", "pat"))
    assert np.array_equal(_values(fed, without, fcols), _values(fed, new, fcols))
    assert np.array_equal(_values(fed, flipped, fcols), _values(fed, new, fcols))

    fed.save(tmp_path / "fed.toho")
    loaded = TohoHarmonizer.load(tmp_path / "fed.toho")
    np.testing.assert_allclose(_values(loaded, new, fcols), expected, atol=1e-10)

    cal = new[new["site_id"] == "S2"].assign(site_id="S9").reset_index(drop=True)
    adapted = [m.adapt_unseen_site(cal, site_name="S9") for m in (pooled, fed, loaded)]
    for model in adapted[1:]:
        np.testing.assert_allclose(_values(model, cal, fcols), _values(adapted[0], cal, fcols), atol=1e-10)

    export = extract_site_harmonizer(fed, "S0")
    assert export.fit_only_beta_ is None and export.fit_only_encoder_ is None


def test_federated_fit_only_covariates_are_checked() -> None:
    df, fcols = _case_mix_cohort(n_per_site=60)
    tables = _split_by_site(df)

    rare = {s: t.copy() for s, t in tables.items()}
    rare["S0"]["dx"] = np.where(np.arange(60) < 2, "pat", "ctl")
    with pytest.raises(ValueError, match="category 'pat' of covariate 'dx'"):
        fit_federated(rare, feature_cols=fcols, fit_only_covar_cols=["dx"])

    far = {s: t.copy() for s, t in tables.items()}
    far["S0"].loc[0, "score"] = 1e4
    with pytest.raises(ValueError, match="covariate 'score' singles out 1"):
        fit_federated(far, feature_cols=fcols, covar_cols=["sex"], fit_only_covar_cols=["score"])

    by_site = {s: t.assign(dx="pat" if s == "S0" else "ctl") for s, t in tables.items()}
    with pytest.raises(ValueError, match="dx"):
        fit_federated(by_site, feature_cols=fcols, fit_only_covar_cols=["dx"])

    mixed = {s: t.copy() for s, t in tables.items()}
    mixed["S1"]["dx"] = (mixed["S1"]["dx"] == "pat").astype(int)
    with pytest.raises(ValueError, match="same coding"):
        fit_federated(mixed, feature_cols=fcols, fit_only_covar_cols=["dx"])

    with pytest.raises(ValueError, match="cannot also be in covar_cols"):
        fit_federated(tables, feature_cols=fcols, covar_cols=["dx"], fit_only_covar_cols=["dx"])

    arrays = {s: (t[fcols].to_numpy(), None) for s, t in tables.items()}
    with pytest.raises(ValueError, match="must be a DataFrame"):
        fit_federated(arrays, fit_only_covar_cols=["dx"])


def test_federated_fit_only_covariate_with_one_category() -> None:
    df, fcols = _case_mix_cohort(n_per_site=60)
    df["dx"] = "ctl"
    kwargs = {"feature_cols": fcols, "fit_only_covar_cols": ["dx"]}
    fed, _ = fit_federated(_split_by_site(df), **kwargs)
    pooled = TohoHarmonizer(robust=False, quantile_pre=False, **kwargs).fit(df)
    assert fed.fit_only_beta_ is not None and fed.fit_only_beta_.shape == (0, 5)
    np.testing.assert_allclose(_values(fed, df, fcols), _values(pooled, df, fcols), atol=1e-10)


@pytest.mark.parametrize("missing", ["S0", "S2"])
def test_federated_arrays_need_covariates_at_all_sites(missing: str) -> None:
    df, fcols = _case_mix_cohort(n_per_site=60)
    arrays = {
        s: (t[fcols].to_numpy(), None if s == missing else t[["age"]].to_numpy())
        for s, t in _split_by_site(df).items()
    }
    with pytest.raises(ValueError, match=rf"Sites \['{missing}'\] have no covariates"):
        fit_federated(arrays)
