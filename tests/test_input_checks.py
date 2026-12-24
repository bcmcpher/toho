"""Tests for the site-confounding test, unseen-level warnings, and required feature columns."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from toho import TohoHarmonizer, TohoRegimeWarning, extract_site_harmonizer, harmonize_table
from toho.cli import main as cli_main

FCOLS = [f"roi_{j}" for j in range(4)]


def _cohort(site_dx: dict[str, list[str]], seed: int = 0) -> pd.DataFrame:
    """Build a table with one row per listed diagnosis, keyed by site."""
    rng = np.random.default_rng(seed)
    site = np.concatenate([[s] * len(dx) for s, dx in site_dx.items()])
    dx = np.concatenate(list(site_dx.values()))
    x = rng.normal(size=(len(site), len(FCOLS))) + (dx == "PT")[:, None]
    df = pd.DataFrame(x, columns=FCOLS)
    df["site_id"] = site
    df["dx"] = dx
    df["age"] = rng.uniform(20.0, 80.0, len(site))
    return df


def _model(**kwargs: Any) -> TohoHarmonizer:
    params: dict[str, Any] = {"feature_cols": FCOLS, "covar_cols": ["dx", "age"], "quantile_pre": False}
    return TohoHarmonizer(**{**params, **kwargs})


SEPARATED = {"A": ["HC"] * 60, "B": ["PT"] * 60}
BALANCED = {"A": ["HC", "PT"] * 30, "B": ["HC", "PT"] * 30}
SKEWED = {"A": ["HC"] * 57 + ["PT"] * 3, "B": ["PT"] * 57 + ["HC"] * 3}


def test_complete_confounding_is_an_error_that_names_covariate_and_sites() -> None:
    with pytest.raises(ValueError, match=r"\['dx'\] are completely confounded.*'A', 'B'"):
        _model().fit(_cohort(SEPARATED))


def test_on_confounded_warn_continues_and_records_the_warning(tmp_path: Path) -> None:
    df = _cohort(SEPARATED)
    with pytest.warns(TohoRegimeWarning, match="completely confounded"):
        harm = _model(on_confounded="warn").fit(df)
    assert sum("completely confounded" in w for w in harm.fit_warnings_) == 1
    harm.save(tmp_path / "m.toho")
    assert TohoHarmonizer.load(tmp_path / "m.toho").on_confounded == "warn"


def test_balanced_design_gives_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        harm = _model().fit(_cohort(BALANCED))
    assert harm.fit_warnings_ == []


def test_strong_partial_confounding_warns() -> None:
    with pytest.warns(TohoRegimeWarning, match=r"strongly confounded.*'dx' \(1\d\.\d%\)"):
        harm = _model().fit(_cohort(SKEWED))
    assert len(harm.fit_warnings_) == 1


def test_category_in_one_site_is_accepted_if_that_site_has_other_categories() -> None:
    _model().fit(_cohort({"A": ["HC", "PT"] * 30, "B": ["HC", "PT", "MCI"] * 20}))


def test_combination_of_levels_can_be_confounded() -> None:
    # Within B, each level varies. The contrast of HC against the other two does not.
    with pytest.raises(ValueError, match=r"\['dx'\].*do not vary within sites: 'A'\."):
        _model().fit(_cohort({"A": ["HC"] * 40, "B": ["PT", "MCI"] * 20}))


def test_duplicated_confounded_covariates_are_both_named() -> None:
    df = _cohort(SEPARATED)
    df["field_strength"] = np.where(df["site_id"] == "A", 1.5, 3.0)
    with pytest.raises(ValueError, match=r"\['field_strength', 'dx'\]"):
        _model(covar_cols=["dx", "age", "field_strength"]).fit(df)


def test_collinear_covariates_that_vary_within_site_are_accepted() -> None:
    df = _cohort(BALANCED)
    df["age_months"] = df["age"] * 12.0
    df["constant"] = 2020.0
    harm = _model(covar_cols=["dx", "age", "age_months", "constant"], spline_cols=["age"]).fit(df)
    assert harm.fit_warnings_ == []


@pytest.mark.parametrize("solver", ["ridge_blup", "reml"])
def test_longitudinal_path_is_checked(solver: Any) -> None:
    df = _cohort(SEPARATED)
    df["subject"] = [f"s{i // 3}" for i in range(len(df))]
    with pytest.raises(ValueError, match="completely confounded"):
        _model(subject_col="subject", lme_solver=solver).fit(df)


@pytest.mark.parametrize("strategy", ["auto", "sequential"])
@pytest.mark.parametrize("nested", [True, False])
def test_multibatch_paths_are_checked_once(strategy: Any, nested: bool) -> None:
    df = _cohort({"A": ["HC"] * 40, "B": ["HC"] * 40, "C": ["PT"] * 40, "D": ["PT"] * 40})
    df["vendor"] = np.where(df["site_id"].isin(["A", "C"]), "GE", "Siemens")
    if not nested:
        df.loc[::4, "vendor"] = "Philips"
    kwargs: dict[str, Any] = {"site_col": ["vendor", "site_id"], "multibatch_strategy": strategy}
    with pytest.raises(ValueError, match=r"\['dx'\] are completely confounded"):
        _model(**kwargs).fit(df)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        harm = _model(**kwargs, on_confounded="warn").fit(df)
    assert sum("completely confounded" in str(w.message) for w in caught) == 1
    assert sum("completely confounded" in w for w in harm.fit_warnings_) == 1


@pytest.mark.parametrize("design", [SEPARATED, SKEWED, BALANCED])
def test_federated_check_agrees_with_pooled(design: dict[str, list[str]]) -> None:
    df = _cohort(design)
    df["scan_year"] = 2018.0 + np.arange(len(df)) % 5  # large mean, small spread
    kwargs: dict[str, Any] = {
        "feature_cols": FCOLS,
        "covar_cols": ["dx", "age", "scan_year"],
        "quantile_pre": False,
    }
    tables = {s: g for s, g in df.groupby("site_id")}
    if design is SEPARATED:
        with pytest.raises(ValueError, match="completely confounded.*'A', 'B'"):
            TohoHarmonizer.fit_federated(tables, **kwargs)
        kwargs["on_confounded"] = "warn"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pooled = TohoHarmonizer(robust=False, **kwargs).fit(df)
        fed, _ = TohoHarmonizer.fit_federated(tables, min_cell_n=0, **kwargs)
    assert fed.fit_warnings_ == pooled.fit_warnings_


def test_invalid_on_confounded_is_rejected() -> None:
    bad: Any = "ignore"
    with pytest.raises(ValueError, match="on_confounded must be"):
        _model(on_confounded=bad).fit(_cohort(BALANCED))


def test_unseen_sites_and_categories_warn_once_with_row_counts(tmp_path: Path) -> None:
    harm = _model().fit(_cohort(BALANCED))
    harm.save(tmp_path / "m.toho")
    new = _cohort({"A": ["HC"] * 4 + ["MCI"] * 2, "Z": ["PT"] * 3})
    for model in (harm, TohoHarmonizer.load(tmp_path / "m.toho")):
        with pytest.warns(TohoRegimeWarning) as caught:
            model.transform(new)
        assert len(caught) == 1
        msg = str(caught[0].message)
        assert "site_id {'Z': 3}" in msg and "dx {'MCI': 2}" in msg
        assert caught[0].filename == __file__

    adapted = harm.adapt_unseen_site(_cohort({"Z": ["HC", "PT"] * 10}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapted.transform(new[new["dx"] != "MCI"])


def test_reference_category_is_not_reported_as_unseen() -> None:
    harm = _model().fit(_cohort(BALANCED))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        harm.transform(_cohort({"A": ["HC"] * 5}))


def test_hierarchical_unseen_site_with_known_parent_does_not_warn() -> None:
    df = _cohort({s: ["HC", "PT"] * 20 for s in "ABCD"})
    df["vendor"] = np.where(df["site_id"].isin(["A", "B"]), "GE", "Siemens")
    harm = _model(site_col=["vendor", "site_id"]).fit(df)
    new = _cohort({"Z": ["HC", "PT"] * 3})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        harm.transform(new.assign(vendor="GE"))
    with pytest.warns(TohoRegimeWarning, match=r"site_id \{'Z': 6\}"):
        harm.transform(new.assign(vendor="Unknown"))


@pytest.mark.parametrize("strategy", ["auto", "sequential"])
def test_crossed_unseen_site_warns_until_adapted(strategy: Any, tmp_path: Path) -> None:
    df = _cohort({s: ["HC", "PT"] * 30 for s in "ABC"})
    df.loc[df["site_id"] == "B", FCOLS] = 4.0 * df.loc[df["site_id"] == "B", FCOLS] + 2.0
    df["coil"] = np.tile(["c8", "c8", "c32", "c32"], len(df) // 4)
    df.loc[df["coil"] == "c8", FCOLS] *= 2.0
    harm = _model(site_col=["coil", "site_id"], multibatch_strategy=strategy).fit(df)
    new = _cohort({"Z": ["HC", "PT"] * 10}).assign(coil="c8")
    harm.save(tmp_path / "m.toho")
    for model in (harm, TohoHarmonizer.load(tmp_path / "m.toho")):
        with pytest.warns(TohoRegimeWarning, match=r"site_id \{'Z': 20\}") as caught:
            model.transform(new)
        assert len(caught) == 1
    adapted = harm.adapt_unseen_site(new, batch_col="site_id")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapted.transform(new)


@pytest.mark.parametrize("strategy", ["auto", "sequential"])
def test_crossed_unseen_site_without_a_stage_advises_refit(strategy: Any, tmp_path: Path) -> None:
    df = _cohort({s: ["HC", "PT"] * 30 for s in "ABC"})
    df["coil"] = np.tile(["c8", "c8", "c32", "c32"], len(df) // 4)
    df.loc[df["coil"] == "c8", FCOLS] = 2.0 * df.loc[df["coil"] == "c8", FCOLS] + 2.0
    # The limit is raised so that the sequential strategy also skips site_id
    harm = _model(
        site_col=["coil", "site_id"], multibatch_strategy=strategy, batch_min_eta2=0.03
    ).fit(df)
    assert harm.batch_skipped_ == ["site_id"]
    harm.save(tmp_path / "m.toho")
    for model in (harm, TohoHarmonizer.load(tmp_path / "m.toho")):
        with pytest.warns(TohoRegimeWarning, match=r"'Z': 20.*Refit to include them") as caught:
            model.transform(_cohort({"Z": ["HC", "PT"] * 10}).assign(coil="c8"))
        assert len(caught) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.transform(df)


def test_feature_cols_is_required_for_tables() -> None:
    df = _cohort(BALANCED)
    with pytest.raises(ValueError, match="feature_cols is required"):
        TohoHarmonizer(covar_cols=["dx"]).fit(df)
    with pytest.raises(ValueError, match="feature_cols is required"):
        TohoHarmonizer.fit_federated({s: g for s, g in df.groupby("site_id")})
    # NumPy input has no other columns, so names stay optional
    TohoHarmonizer(quantile_pre=False).fit(df[FCOLS].to_numpy(), sites=df["site_id"].to_numpy())


@pytest.mark.parametrize("as_type", [pd.Index, np.array, tuple])
def test_feature_cols_can_be_an_index_or_an_array(as_type: Any, tmp_path: Path) -> None:
    df = _cohort(BALANCED)
    expected = TohoHarmonizer(feature_cols=FCOLS, covar_cols=["dx"]).fit_transform(df)
    harm = TohoHarmonizer(feature_cols=as_type(FCOLS), covar_cols=["dx"]).fit(df)
    assert harm.feature_cols_ == FCOLS
    pd.testing.assert_frame_equal(harm.transform(df), expected)
    harm.save(tmp_path / "m.toho")
    pd.testing.assert_frame_equal(TohoHarmonizer.load(tmp_path / "m.toho").transform(df), expected)
    harmonize_table(df, as_type(FCOLS), covar_cols=["dx"])


def test_harmonize_table_passes_on_confounded() -> None:
    df = _cohort(SEPARATED)
    with pytest.raises(ValueError, match="completely confounded"):
        harmonize_table(df, FCOLS, covar_cols=["dx"])
    with pytest.warns(TohoRegimeWarning, match="completely confounded"):
        harmonize_table(df, FCOLS, covar_cols=["dx"], on_confounded="warn")


def test_cli_prints_warnings_and_requires_features(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src, out, model = tmp_path / "in.csv", tmp_path / "out.csv", tmp_path / "m.toho"
    _cohort(SEPARATED).to_csv(src, index=False)
    base = ["fit-transform", "--input", str(src), "--out", str(out), "--covar-cols", "dx"]
    with pytest.raises(ValueError, match="--features"):
        cli_main(base)
    base += ["--features-prefix", "roi_"]
    with pytest.raises(ValueError, match="completely confounded"):
        cli_main(base)
    assert not out.exists()
    assert cli_main([*base, "--on-confounded", "warn", "--save-model", str(model)]) == 0
    assert "warning: Covariates ['dx'] are completely confounded" in capsys.readouterr().err

    _cohort({"Z": ["HC"] * 3}).to_csv(src, index=False)
    assert cli_main(["transform", "--model", str(model), "--input", str(src), "--out", str(out)]) == 0
    assert "warning: Unseen sites (rows per level): site_id {'Z': 3}" in capsys.readouterr().err


def test_partial_confounding_is_found_for_spline_and_multilevel_covariates() -> None:
    df = _cohort({"A": ["HC", "PT"] * 50, "B": ["HC", "PT"] * 50})
    rng = np.random.default_rng(1)
    df["age"] = np.where(df["site_id"] == "A", rng.uniform(8, 21, 200), rng.uniform(45, 80, 200))
    for spline_cols in (None, ["age"]):
        with pytest.warns(TohoRegimeWarning, match=r"strongly confounded.*'age' \(\d\.\d%\)"):
            _model(spline_cols=spline_cols).fit(df)

    # Each level varies in both sites, but the split of a+b against c+d follows site
    levels = {"A": ["a", "b"] * 48 + ["c", "d"] * 2, "B": ["c", "d"] * 48 + ["a", "b"] * 2}
    with pytest.warns(TohoRegimeWarning, match=r"strongly confounded.*'dx'"):
        _model().fit(_cohort(levels))


def test_spline_with_the_same_range_at_each_site_does_not_warn() -> None:
    df = _cohort({s: ["HC", "PT"] * 15 for s in "ABCDEF"})
    assert _model(spline_cols=["age"]).fit(df).fit_warnings_ == []


@pytest.mark.parametrize("offset", [1e6, 1e7, 1.5e9])
def test_federated_check_with_large_covariate_mean(offset: float) -> None:
    df = _cohort(BALANCED)
    df["t"] = offset + (df["site_id"] == "B")
    tables = {s: g for s, g in df.groupby("site_id")}
    kwargs: dict[str, Any] = {"feature_cols": FCOLS, "covar_cols": ["t"], "quantile_pre": False}
    with pytest.raises(ValueError, match=r"\['t'\] are completely confounded"):
        TohoHarmonizer.fit_federated(tables, **kwargs)

    # A covariate that varies within site is accepted, and the fit still equals the pooled fit
    df["t"] = offset + np.arange(len(df)) % 7
    tables = {s: g for s, g in df.groupby("site_id")}
    fed, _ = TohoHarmonizer.fit_federated(tables, **kwargs)
    pooled = TohoHarmonizer(robust=False, **kwargs).fit(df)
    assert fed.fit_warnings_ == pooled.fit_warnings_ == []
    np.testing.assert_allclose(fed.transform(df)[FCOLS], pooled.transform(df)[FCOLS], atol=1e-8)


def test_site_scoped_model_does_not_name_other_sites(tmp_path: Path) -> None:
    df = _cohort({"Hosp_A": ["HC"] * 60, "Hosp_B": ["PT"] * 60})
    with pytest.warns(TohoRegimeWarning, match="Hosp_B"):
        fed, _ = TohoHarmonizer.fit_federated(
            {s: g for s, g in df.groupby("site_id")},
            feature_cols=FCOLS,
            covar_cols=["dx"],
            on_confounded="warn",
        )
    scoped = extract_site_harmonizer(fed, "Hosp_A")
    scoped.save(tmp_path / "a.toho")
    with np.load(tmp_path / "a.toho") as archive:
        assert b"Hosp_A" in archive["__toho_meta_json__"].tobytes()
        assert b"Hosp_B" not in archive["__toho_meta_json__"].tobytes()
    assert fed.fit_warnings_


def test_rejected_refit_leaves_the_model_unfitted() -> None:
    harm = _model(feature_cols=FCOLS[:2]).fit(_cohort(BALANCED))
    harm.set_params(feature_cols=FCOLS[2:])
    with pytest.raises(ValueError, match="completely confounded"):
        harm.fit(_cohort(SEPARATED))
    with pytest.raises(NotFittedError):
        harm.transform(_cohort(BALANCED))
    harm.fit(_cohort(BALANCED)).transform(_cohort(BALANCED))


def test_missing_categorical_column_at_transform() -> None:
    df = _cohort(BALANCED)
    with pytest.raises(ValueError, match=r"Missing covariate/spline columns in DataFrame: \['dx'\]"):
        _model().fit(df).transform(df.drop(columns="dx"))
    # A covariate with one level has no encoded column, so transform() does not need it
    one_level = _cohort({"A": ["HC"] * 30, "B": ["HC"] * 30})
    _model(covar_cols=["dx"]).fit(one_level).transform(one_level.drop(columns="dx"))


@pytest.mark.parametrize("missing", ["on_confounded", "batch_skipped_levels_"])
def test_joblib_model_from_an_earlier_version_asks_for_a_refit(tmp_path: Path, missing: str) -> None:
    harm = _model().fit(_cohort(BALANCED))
    delattr(harm, missing)
    harm.save(tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="Refit the model"):
        TohoHarmonizer.load(tmp_path / "old.joblib")


def test_sites_mapping_can_omit_a_skipped_batch_column() -> None:
    df = _cohort({s: ["HC", "PT"] * 30 for s in "ABC"})
    df["coil"] = np.tile(["c8", "c8", "c32", "c32"], len(df) // 4)
    df.loc[df["coil"] == "c8", FCOLS] = 2.0 * df.loc[df["coil"] == "c8", FCOLS] + 2.0
    harm = _model(
        site_col=["coil", "site_id"], multibatch_strategy="sequential", batch_min_eta2=0.03
    ).fit(df)
    assert harm.batch_skipped_ == ["site_id"]
    out = harm.transform(df, sites={"coil": df["coil"].to_numpy()})
    np.testing.assert_array_equal(out[FCOLS], harm.transform(df)[FCOLS])


def test_more_covariates_than_within_site_rows_warns_and_fits() -> None:
    rng = np.random.default_rng(0)
    x, sites = rng.normal(size=(30, 4)), np.repeat(["A", "B", "C"], 10)
    covars = rng.normal(size=(30, 28))
    with pytest.warns(TohoRegimeWarning, match="Too few rows.* 28 independent.* 27 degrees"):
        harm = TohoHarmonizer(quantile_pre=False).fit(x, sites=sites, covars=covars)
    assert not any("completely confounded" in w for w in harm.fit_warnings_)

    # A covariate that is constant within each site is still rejected, and it is the only one named
    df = pd.DataFrame(x, columns=FCOLS).assign(site_id=sites, dx=np.where(sites == "A", "HC", "PT"))
    names = [f"c{j}" for j in range(28)]
    df = pd.concat([df, pd.DataFrame(covars, columns=names)], axis=1)
    kwargs: dict[str, Any] = {"feature_cols": FCOLS, "covar_cols": ["dx", *names], "quantile_pre": False}
    with pytest.raises(ValueError, match=r"^Covariates \['dx'\] are completely confounded"):
        TohoHarmonizer(**kwargs).fit(df)
    tables = {s: g for s, g in df.groupby("site_id")}
    with pytest.raises(ValueError, match=r"^Covariates \['dx'\] are completely confounded"):
        TohoHarmonizer.fit_federated(tables, **kwargs)
    with pytest.warns(TohoRegimeWarning, match="Too few rows"):
        TohoHarmonizer.fit_federated(tables, **{**kwargs, "covar_cols": names})


def test_many_level_category_with_few_rows() -> None:
    df = _cohort({"A": ["HC"] * 8, "B": ["HC"] * 8})
    df["dx"] = [f"level_{i}" for i in range(16)]
    with pytest.warns(TohoRegimeWarning, match="Too few rows"):
        _model(covar_cols=["dx"]).fit(df)


@pytest.mark.parametrize("reference_site", [None, "Hosp_Big1"])
def test_site_scoped_model_after_the_quantile_stage_skips_a_site(
    reference_site: str | None, tmp_path: Path
) -> None:
    df = _cohort({"Hosp_Big1": ["HC"] * 80, "Hosp_Big2": ["HC"] * 80, "Hosp_Tiny": ["HC"] * 8})
    df[FCOLS] = np.exp(df[FCOLS])
    harm = _model(covar_cols=["age"], quantile_pre="auto", reference_site=reference_site).fit(df)
    assert harm.quantile_map_ is not None and harm.quantile_map_.skipped_sites_ == ["Hosp_Tiny"]
    hospitals = {"Hosp_Big1", "Hosp_Big2", "Hosp_Tiny"}
    for site in hospitals:
        scoped = extract_site_harmonizer(harm, site)
        assert scoped.quantile_map_ is not None
        assert set(scoped.quantile_map_.site_knots_) <= {site}
        scoped.save(tmp_path / "s.toho")
        for payload in (
            pickle.dumps(scoped),
            np.load(tmp_path / "s.toho")["__toho_meta_json__"].tobytes(),
        ):
            assert [h for h in hospitals - {site} if h.encode() in payload] == []
        rows = df[df["site_id"] == site]
        want = harm.transform(rows)
        for model in (scoped, TohoHarmonizer.load(tmp_path / "s.toho")):
            got = model.transform(rows)
            np.testing.assert_array_equal(got[FCOLS], want[FCOLS])
            np.testing.assert_allclose(
                model.inverse_transform(got)[FCOLS], harm.inverse_transform(want)[FCOLS], atol=1e-12
            )


@pytest.mark.parametrize("allow_quantile", [True, False])
@pytest.mark.parametrize("n_rows", [12, 60])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"heteroscedastic": True},
        {"site_col": ["vendor", "site_id"]},
        {"site_col": ["site_id", "coil"], "batch_min_eta2": 0.0},
        {"subject_col": "subject_id"},
    ],
    ids=["single", "heteroscedastic", "hierarchical", "crossed", "longitudinal"],
)
def test_overwrite_leaves_nothing_of_the_earlier_calibration(
    params: dict[str, Any], n_rows: int, allow_quantile: bool
) -> None:
    rng = np.random.default_rng(5)

    def table(sites: list[str], n: int, prefix: str) -> pd.DataFrame:
        site = np.repeat(sites, n)
        x = rng.gamma(2.0, 1.0 + 0.5 * (site == "S1")[:, None], size=(len(site), len(FCOLS)))
        df = pd.DataFrame(x + 2.0 * (site == "S1")[:, None], columns=FCOLS)
        df["site_id"], df["age"] = site, rng.uniform(20.0, 80.0, len(site))
        df["vendor"] = np.where(np.isin(site, ["S0", "S1"]), "V0", "V1")
        df["coil"] = rng.choice(["c0", "c1"], len(site))
        df["subject_id"] = [f"{prefix}{i // 2}" for i in range(len(site))]
        return df

    harm = TohoHarmonizer(
        **{"feature_cols": FCOLS, "covar_cols": ["age"], "quantile_pre": True, **params}
    ).fit(table(["S0", "S1", "S2", "S3"], 60, "P"))
    rows = table(["S1"], n_rows, "new")
    rows[FCOLS] = 3.0 * rows[FCOLS] - 5.0
    renamed = rows.assign(site_id="S1_again")
    options: dict[str, Any] = {"batch_col": "site_id", "allow_quantile": allow_quantile}

    replaced = harm.adapt_unseen_site(rows, overwrite=True, **options)
    added = harm.adapt_unseen_site(renamed, **options)
    np.testing.assert_allclose(
        replaced.transform(rows)[FCOLS], added.transform(renamed)[FCOLS], atol=1e-10
    )
    # The input model keeps the first calibration
    assert not np.allclose(harm.transform(rows)[FCOLS], replaced.transform(rows)[FCOLS])


@pytest.mark.parametrize("site_col", ["site_id", ["vendor", "site_id"], ["site_id", "coil"], "sequential"])
@pytest.mark.parametrize("call", ["fit", "fit_transform", "pipeline", "cross_validation", "table", "federated"])
def test_warnings_of_a_fit_point_to_the_line_of_the_user(site_col: Any, call: str) -> None:
    df = _cohort({s: ["HC", "PT"] * 6 for s in "ABCD"} | {"E": ["HC", "PT", "HC", "PT"]})
    df["vendor"] = np.where(df["site_id"].isin(["A", "B"]), "V0", "V1")
    df["coil"] = np.where(np.arange(len(df)) % 3 == 0, "c0", "c1")
    df["copy"] = df["age"]
    params: dict[str, Any] = {"covar_cols": ["age"], "nuisance_cols": ["copy"], "site_col": site_col}
    if site_col == "sequential":
        params |= {"site_col": ["site_id", "coil"], "multibatch_strategy": "sequential"}
    if "coil" in params["site_col"]:
        params |= {"batch_min_eta2": 0.0, "batch_min_cov_relevance": 0.0}  # skip no stage
    if call == "federated":
        if site_col != "site_id":
            pytest.skip("a federated model has one batch column")
        params = {"covar_cols": ["age"], "min_site_n": 4}
    if call != "federated":
        harm = TohoHarmonizer(feature_cols=FCOLS, return_features_only=True, **params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if call == "fit":
            harm.fit(df)
        elif call == "fit_transform":
            harm.fit_transform(df)
        elif call == "pipeline":
            Pipeline([("toho", harm), ("model", LogisticRegression())]).fit(df, df["dx"])
        elif call == "cross_validation":
            pipe = Pipeline([("toho", harm), ("model", LogisticRegression())])
            cross_val_score(pipe, df, df["dx"], cv=3)
        elif call == "table":
            harmonize_table(df, FCOLS, **params)
        else:
            TohoHarmonizer.fit_federated({s: g for s, g in df.groupby("site_id")}, feature_cols=FCOLS, **params)
    ours = [w for w in caught if issubclass(w.category, TohoRegimeWarning)]
    assert ours
    assert {w.filename for w in ours} == {__file__}
