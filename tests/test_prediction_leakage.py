"""Tests that a prediction target can adjust the site effects without reaching the transformed rows."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from toho import TohoHarmonizer, TohoRegimeWarning, extract_site_harmonizer, harmonize_table
from toho.cli import main as cli_main

FCOLS = [f"f{j}" for j in range(4)]

# One entry per path through the estimator
MODES: dict[str, dict[str, Any]] = {
    "flat": {},
    "no_other_covariates": {"covar_cols": None},
    "spline": {"spline_cols": ["age"]},
    "robust": {"robust": True},
    "quantile": {"quantile_pre": True},
    "heteroscedastic": {"heteroscedastic": True},
    "nuisance": {"nuisance_cols": ["iqm"]},
    "site_free": {"site_col": None, "nuisance_cols": ["iqm"]},
    "ridge_blup": {"subject_col": "subject"},
    "reml_slope": {"subject_col": "subject", "lme_solver": "reml", "random_slope_col": "visit"},
    "longitudinal_nuisance": {"subject_col": "subject", "nuisance_cols": ["iqm"]},
    "nested": {"site_col": ["vendor", "site_id"]},
    "crossed": {"site_col": ["site_id", "coil"]},
    "sequential": {"site_col": ["site_id", "coil"], "multibatch_strategy": "sequential"},
}


def _table(seed: int = 0, n: int = 480) -> pd.DataFrame:
    """Simulate four sites whose share of patients differs, with a patient effect of 1.0."""
    rng = np.random.default_rng(seed)
    site = rng.integers(0, 4, size=n)
    subject = rng.integers(0, n // 3, size=n)
    dx = rng.random(n) < np.array([0.2, 0.4, 0.6, 0.8])[site]
    df = pd.DataFrame({"site_id": [f"S{i}" for i in site], "vendor": [f"V{i // 2}" for i in site]})
    df["coil"] = [f"C{i}" for i in rng.integers(0, 2, size=n)]
    df["subject"], df["visit"] = [f"P{i}" for i in subject], rng.uniform(0, 3, size=n)
    df["dx"] = np.where(dx, "PT", "HC")
    df["age"], df["iqm"] = rng.uniform(20, 80, size=n), rng.normal(size=n)
    x = rng.normal(size=(n, 4)) * np.array([0.7, 1.0, 1.3, 1.6])[site][:, None]
    x += 2.0 * site[:, None] + 1.5 * (df["coil"] == "C1").to_numpy()[:, None]
    x += dx[:, None] + 0.03 * df["age"].to_numpy()[:, None] + 0.5 * df["iqm"].to_numpy()[:, None]
    df[FCOLS] = x + rng.normal(0, 0.5, size=(n, 4))[subject]
    return df


def _model(**kwargs: Any) -> TohoHarmonizer:
    params: dict[str, Any] = {
        "feature_cols": FCOLS,
        "covar_cols": ["age"],
        "fit_only_covar_cols": ["dx"],
        "quantile_pre": False,
    }
    return TohoHarmonizer(**{**params, **kwargs})


def _noise_auc(reference: str | None, seed: int, **kwargs: Any) -> float:
    """Return the held-out AUC for pure noise, with a different feature scale in each site."""
    rng = np.random.default_rng(seed)
    cols = [f"x{j}" for j in range(20)]
    site = np.repeat(np.arange(4), 60)
    df = pd.DataFrame(rng.normal(size=(240, 20)) * np.array([0.5, 1.0, 2.0, 3.0])[site][:, None], columns=cols)
    df["site_id"], df["dx"] = [f"S{i}" for i in site], rng.integers(0, 2, size=240)
    train = np.arange(240) % 60 < 30
    harm = TohoHarmonizer(
        feature_cols=cols, reference_site=reference, quantile_pre=False, return_features_only=True, **kwargs
    ).fit(df[train])
    clf = LogisticRegression(max_iter=1000).fit(harm.transform(df[train]), df["dx"][train])
    return float(roc_auc_score(df["dx"][~train], clf.decision_function(harm.transform(df[~train]))))


@pytest.mark.parametrize("reference", ["S0", None, "S3"])
def test_noise_features_do_not_predict_a_fit_only_target(reference: str | None) -> None:
    auc = [_noise_auc(reference, seed, fit_only_covar_cols=["dx"]) for seed in range(40)]
    assert abs(np.mean(auc) - 0.5) < 3.0 * np.std(auc, ddof=1) / np.sqrt(len(auc))


def test_noise_features_predict_a_protected_target() -> None:
    # Shows that the test above can detect the leak
    assert np.mean([_noise_auc("S0", seed, covar_cols=["dx"]) for seed in range(40)]) > 0.58


@pytest.mark.parametrize("mode", MODES)
def test_label_is_not_needed_or_used_and_the_inverse_is_exact(mode: str, tmp_path: Path) -> None:
    df = _table()
    harm = _model(**MODES[mode]).fit(df[:360])
    test = df[360:]
    out = harm.transform(test)
    flipped = test.assign(dx=np.where(test["dx"] == "PT", "HC", "PT"))
    unlabeled = test.drop(columns="dx")
    pd.testing.assert_frame_equal(harm.transform(flipped)[FCOLS], out[FCOLS], check_exact=True)
    pd.testing.assert_frame_equal(harm.transform(unlabeled)[FCOLS], out[FCOLS], check_exact=True)

    back = harm.inverse_transform(out.drop(columns="dx"))
    np.testing.assert_allclose(back[FCOLS], test[FCOLS], atol=1e-8)

    # `test` has only some visits of the training subjects, so their stored effects are necessary
    harm.save(tmp_path / "m.toho", include_subjects=True)
    loaded = TohoHarmonizer.load(tmp_path / "m.toho")
    assert loaded.fit_only_covar_cols == ["dx"]
    pd.testing.assert_frame_equal(loaded.transform(unlabeled)[FCOLS], out[FCOLS], check_exact=True)


def _site_and_dx_effects(out: pd.DataFrame) -> tuple[float, float]:
    """Return the largest remaining site difference and the patient effect, from a joint regression."""
    sites = pd.get_dummies(out["site_id"]).to_numpy(dtype=float)
    design = np.column_stack([sites, out["dx"] == "PT", out["age"] - 50.0, out["iqm"], out["coil"] == "C1"])
    coef = np.linalg.lstsq(design.astype(float), out[FCOLS].to_numpy(), rcond=None)[0].mean(axis=1)
    return float(np.ptp(coef[:4])), float(coef[4])


@pytest.mark.parametrize("mode", ["flat", "nuisance", "ridge_blup", "nested", "crossed", "sequential"])
def test_partly_confounded_target_does_not_bias_the_site_effects(mode: str) -> None:
    tables = [_table(seed, n=1600) for seed in range(6)]
    fit_only = np.array([_site_and_dx_effects(_model(**MODES[mode]).fit_transform(t)) for t in tables])
    ignored = np.array(
        [
            _site_and_dx_effects(_model(**MODES[mode], fit_only_covar_cols=None).fit_transform(t))
            for t in tables
        ]
    )
    assert fit_only[:, 0].mean() < 0.15
    assert abs(fit_only[:, 1].mean() - 1.0) < 0.12
    assert ignored[:, 0].mean() > 0.4  # without the target, a part of its effect is taken for a site effect


def test_nuisance_that_correlates_with_the_target_is_estimated_without_bias() -> None:
    rng = np.random.default_rng(5)
    df = _table(5, n=4000)
    pt = (df["dx"] == "PT").to_numpy()
    shift = 1.5 * pt
    df[FCOLS] += 0.5 * shift[:, None]
    df["iqm"] += shift
    df["age"] = rng.uniform(20, 80, size=len(df))
    harm = _model(nuisance_cols=["iqm"], nuisance_ridge_alpha=0.0).fit(df)
    assert harm.nuisance_model_ is not None and harm.nuisance_model_.encoder_ is not None
    scale = harm.nuisance_model_.encoder_.numeric_scale_
    assert harm.nuisance_model_.theta_ is not None and scale is not None
    np.testing.assert_allclose(harm.nuisance_model_.theta_[0] / scale, 0.5, atol=0.08)
    site_gap, dx_effect = _site_and_dx_effects(harm.transform(df))
    assert site_gap < 0.15
    assert abs(dx_effect - 1.0) < 0.15


@pytest.mark.parametrize("mode", ["flat", "ridge_blup", "nested", "sequential"])
def test_calibration_uses_the_target_when_it_is_present(mode: str, tmp_path: Path) -> None:
    df = _table(2, n=1600)
    is_new = df["site_id"] == "S3"  # 80% patients
    model = _model(**MODES[mode]).fit(df[~is_new])
    model.save(tmp_path / "m.toho")
    kwargs: dict[str, Any] = {"batch_col": "site_id"} if mode == "sequential" else {}

    adapted = TohoHarmonizer.load(tmp_path / "m.toho").adapt_unseen_site(df[is_new], **kwargs)
    assert _site_and_dx_effects(adapted.transform(df))[0] < 0.25
    with pytest.warns(TohoRegimeWarning, match="calibration data do not have all fit_only_covar_cols"):
        blind = model.adapt_unseen_site(df[is_new].drop(columns="dx"), **kwargs)
    assert _site_and_dx_effects(blind.transform(df))[0] > 0.3


def test_fit_only_target_is_checked_for_confounding_with_site() -> None:
    df = _table()
    df["dx"] = np.where(df["site_id"].isin(["S0", "S1"]), "HC", "PT")
    with pytest.raises(ValueError, match=r"\['dx'\] are completely confounded"):
        _model().fit(df)


def _targets(df: pd.DataFrame) -> dict[str, tuple[str, Any]]:
    dx = df["dx"]
    return {
        "same": ("dx", dx),
        "other_index": ("dx", dx.set_axis(np.arange(len(df))[::-1])),
        "encoded": ("dx", (dx == "PT").astype(int).to_numpy()),
        "reversed_code": ("dx", (dx == "HC").astype(np.float32).tolist()),
        "categorical": ("dx", dx.astype("category")),
        "missing": ("dx", dx.where(np.arange(len(df)) > 5)),
        "column_of_2d": ("dx", np.column_stack([np.arange(len(df)) % 7, dx == "PT"])),
        "sparse": ("dx", sparse.csr_matrix((dx == "PT").to_numpy(dtype=float)[:, None])),
        "sparse_multilabel": ("dx", sparse.coo_matrix(np.column_stack([np.arange(len(df)) % 7, dx == "PT"]))),
        "spline": ("age", df["age"].astype(np.float32)),
        "rescaled": ("age", (df["age"] - 50.0) / 10.0),
    }


@pytest.mark.parametrize("case", _targets(_table()))
def test_target_that_is_also_protected_is_an_error(case: str) -> None:
    df = _table()
    column, y = _targets(df)[case]
    model = _model(covar_cols=["age", "dx"], spline_cols=["age"], fit_only_covar_cols=None)
    with pytest.raises(ValueError, match=rf"\['{column}'\].*fit_only_covar_cols"):
        model.fit(df, y)


def test_target_check_accepts_other_targets_and_array_input() -> None:
    df = _table()
    rng = np.random.default_rng(0)
    model = _model(covar_cols=["age", "dx"], fit_only_covar_cols=None)
    for y in (rng.normal(size=len(df)), rng.integers(0, 2, len(df)), np.arange(len(df)), np.ones(len(df))):
        model.fit(df, y)
    _model().fit(df, df["dx"])
    model.fit(df, sparse.random(len(df), 3, density=0.3, random_state=0, format="csr"))

    x, sites, dx = df[FCOLS].to_numpy(), df["site_id"], (df["dx"] == "PT").to_numpy(dtype=float)
    covars = np.column_stack([df["age"], dx])
    with pytest.raises(ValueError, match=r"covars\[:, 1\]"):
        TohoHarmonizer(quantile_pre=False).fit(x, dx, sites=sites, covars=covars)
    with pytest.raises(ValueError, match="one value per row"):
        model.fit(df, dx[:-1])


def test_array_input_needs_a_covariate_table() -> None:
    df = _table()
    x, sites = df[FCOLS].to_numpy(), df["site_id"]
    model = _model(feature_cols=None)
    with pytest.raises(ValueError, match="must be a DataFrame"):
        model.fit(x, sites=sites, covars=df[["age"]].to_numpy())
    with pytest.raises(ValueError, match=r"Missing covariate.*dx"):
        model.fit(x, sites=sites, covars=df[["age"]])
    out = model.fit(x, sites=sites, covars=df).transform(x, sites=sites, covars=df[["age"]])
    np.testing.assert_allclose(out, _model().fit_transform(df)[FCOLS], atol=1e-12)


@pytest.mark.parametrize("other", ["covar_cols", "spline_cols", "nuisance_cols"])
def test_column_cannot_have_two_roles(other: str) -> None:
    with pytest.raises(ValueError, match=r"fit_only_covar_cols cannot also.*\['age'\]"):
        _model(**{"covar_cols": None, other: ["age"], "fit_only_covar_cols": ["age"]}).fit(_table())


def test_pipeline_and_clone() -> None:
    df = _table()
    model = _model(return_features_only=True)
    assert clone(model).get_params() == model.get_params()
    pipe = Pipeline([("harmonize", model), ("clf", LogisticRegression(max_iter=1000))])
    assert np.mean(cross_val_score(pipe, df, df["dx"], cv=5, error_score="raise")) > 0.6
    leaky = clone(pipe).set_params(harmonize__covar_cols=["age", "dx"], harmonize__fit_only_covar_cols=None)
    with pytest.raises(ValueError, match="fit_only_covar_cols"):
        leaky.fit(df, df["dx"])


def test_refit_without_the_target_forgets_its_effect() -> None:
    model = _model().fit(_table())
    assert model.fit_only_beta_ is not None
    model.set_params(fit_only_covar_cols=None).fit(_table())
    assert model.fit_only_beta_ is None and model.fit_only_encoder_ is None


def test_table_helper_and_command_line_agree(tmp_path: Path) -> None:
    df = _table()
    expected = harmonize_table(
        df, FCOLS, covar_cols=["age"], fit_only_covar_cols=["dx"], quantile_pre=False
    )
    df.to_csv(tmp_path / "in.csv", index=False)
    model = tmp_path / "m.toho"
    args = ["fit-transform", "--input", str(tmp_path / "in.csv"), "--features", ",".join(FCOLS)]
    args += ["--covar-cols", "age", "--fit-only-covar-cols", "dx", "--quantile-pre", "false"]
    args += ["--out", str(tmp_path / "out.csv"), "--save-model", str(model)]
    assert cli_main(args) == 0
    np.testing.assert_allclose(pd.read_csv(tmp_path / "out.csv")[FCOLS], expected[FCOLS], atol=1e-8)

    df.drop(columns="dx").to_csv(tmp_path / "new.csv", index=False)
    args = ["transform", "--model", str(model), "--input", str(tmp_path / "new.csv")]
    assert cli_main([*args, "--out", str(tmp_path / "new_out.csv")]) == 0
    np.testing.assert_allclose(pd.read_csv(tmp_path / "new_out.csv")[FCOLS], expected[FCOLS], atol=1e-8)


def test_no_warning_for_an_unlabeled_test_table() -> None:
    df = _table()
    harm = _model().fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        harm.transform(df.drop(columns="dx"))


@pytest.mark.parametrize("repeats", [1, 3])
@pytest.mark.parametrize("mode", ["ridge_blup", "reml_slope", "longitudinal_nuisance", "nested_subjects"])
def test_training_subjects_that_differ_only_in_label_get_the_same_output(mode: str, repeats: int) -> None:
    modes = MODES | {"nested_subjects": {"subject_col": "subject", **MODES["nested"]}}
    df = _table(n=160 * repeats)
    df["subject"] = [f"P{i % 160}" for i in range(len(df))]
    df["dx"] = np.where(df["subject"].str[1:].astype(int) % 3 == 0, "PT", "HC")
    twin = df.assign(subject=df["subject"] + "b", dx=np.where(df["dx"] == "PT", "HC", "PT"))
    twin = twin[twin["subject"].str[1:-1].astype(int) < 40]
    out = _model(**modes[mode]).fit_transform(pd.concat([df, twin], ignore_index=True))[FCOLS].to_numpy()
    np.testing.assert_allclose(out[len(df) :], out[twin.index], atol=1e-10)


@pytest.mark.parametrize(("value", "message"), [(None, "missing values"), ("MCI", "not seen.*'MCI': 100")])
def test_calibration_rows_without_a_known_label_get_the_training_average(value: Any, message: str) -> None:
    df = _table(2, n=1600)
    new = df[df["site_id"] == "S3"]
    model = _model().fit(df[df["site_id"] != "S3"])
    partial = new.assign(dx=np.where(np.arange(len(new)) < 100, value, new["dx"]))
    with pytest.warns(TohoRegimeWarning, match=message):
        adapted = model.adapt_unseen_site(partial)

    # The same as removing the known effect by hand and giving no labels at all
    assert model.fit_only_encoder_ is not None and model.fit_only_beta_ is not None
    design = model.fit_only_encoder_.transform(new)
    assert design is not None
    effect = design @ model.fit_only_beta_
    effect[:100] = 0.0
    by_hand = new.drop(columns="dx")
    by_hand[FCOLS] = by_hand[FCOLS] - effect
    with pytest.warns(TohoRegimeWarning, match="do not have all"):
        expected = model.adapt_unseen_site(by_hand)
    np.testing.assert_allclose(adapted.transform(new)[FCOLS], expected.transform(new)[FCOLS], atol=1e-10)


@pytest.mark.parametrize("alpha", [0.0, "gcv"])
@pytest.mark.parametrize("orthogonalize", [True, False])
def test_nuisance_that_is_collinear_with_the_target_is_not_removed(alpha: Any, orthogonalize: bool) -> None:
    df = _table()
    kwargs: dict[str, Any] = {"nuisance_ridge_alpha": alpha, "orthogonalize_nuisance": orthogonalize}
    alone = _model(nuisance_cols=["iqm"], **kwargs).fit(df)
    df["dose"] = 3.0 * (df["dx"] == "PT") + 1.0
    with pytest.warns(TohoRegimeWarning, match=r"\['dose'\] are collinear.*\['dx'\]"):
        both = _model(nuisance_cols=["iqm", "dose"], **kwargs).fit(df)
    assert both.nuisance_model_ is not None and both.nuisance_model_.theta_ is not None
    assert alone.nuisance_model_ is not None and alone.nuisance_model_.theta_ is not None
    np.testing.assert_allclose(both.nuisance_model_.theta_[1], 0.0, atol=1e-6)
    np.testing.assert_allclose(both.nuisance_model_.theta_[0], alone.nuisance_model_.theta_[0], atol=1e-6)


def test_site_export_does_not_contain_the_pooled_target_effect(tmp_path: Path) -> None:
    df = _table()
    model = _model().fit(df[df["site_id"] != "S3"])
    scoped = extract_site_harmonizer(model, "S0")
    scoped.save(tmp_path / "s.toho")
    loaded = TohoHarmonizer.load(tmp_path / "s.toho")
    with np.load(tmp_path / "s.toho") as data:
        assert not [k for k in data.files if k.startswith("fit_only")]
        assert "PT" not in bytes(data["__toho_meta_json__"].tolist()).decode()
    own = df[df["site_id"] == "S0"]
    for export in (scoped, loaded):
        pd.testing.assert_frame_equal(export.transform(own), model.transform(own))
        with pytest.warns(TohoRegimeWarning, match="does not contain the effect of fit_only_covar_cols"):
            export.adapt_unseen_site(df[df["site_id"] == "S3"])
    assert model.fit_only_beta_ is not None  # the original is unchanged


@pytest.mark.parametrize(
    "roles", [{"nuisance_cols": ["iqm", "dx"]}, {"nuisance_cols": ["iqm"], "nuisance_spline_cols": ["score"]}]
)
@pytest.mark.parametrize("site_col", ["site_id", None, ["site_id", "coil"]])
def test_target_in_the_nuisance_columns_is_an_error(roles: dict[str, Any], site_col: Any) -> None:
    df = _table()
    df["score"] = np.random.default_rng(1).normal(size=len(df))
    model = _model(fit_only_covar_cols=None, site_col=site_col, **roles)
    leaked = "score" if "nuisance_spline_cols" in roles else "dx"
    with pytest.raises(ValueError, match=rf"nuisance column: \['{leaked}'\].*fit_only_covar_cols"):
        model.fit(df, df[leaked])
    model.fit(df, df["visit"])


def test_target_in_a_nuisance_array_is_an_error() -> None:
    df = _table()
    dx = (df["dx"] == "PT").to_numpy(dtype=float)
    arrays = {"sites": df["site_id"], "nuisance": np.column_stack([df["iqm"], dx])}
    model = TohoHarmonizer(quantile_pre=False)
    with pytest.raises(ValueError, match=r"nuisance\[:, 1\]"):
        model.fit(df[FCOLS].to_numpy(), dx, **arrays)
    # A separate table has its own columns
    table = TohoHarmonizer(quantile_pre=False, nuisance_cols=["dx"])
    with pytest.raises(ValueError, match=r"nuisance column: \['dx'\]"):
        table.fit(df[FCOLS].to_numpy(), dx, sites=df["site_id"], nuisance=df[["dx"]])
