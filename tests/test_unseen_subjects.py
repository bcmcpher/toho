"""Harmonization of subjects that were not in training, in longitudinal mode."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from toho import TohoHarmonizer
from toho.estimator import TohoRegimeWarning

FEATURES = [f"f{j}" for j in range(4)]
SITE_NOISE = (0.2, 0.4, 0.8)
LONG: dict[str, Any] = {"feature_cols": FEATURES, "site_col": "site_id", "subject_col": "subject_id"}

pytestmark = pytest.mark.filterwarnings("ignore::toho.estimator.TohoRegimeWarning")

MODES: dict[str, dict[str, Any]] = {
    "ridge_blup": {},
    "reml": {"lme_solver": "reml"},
    "slope": {"random_slope_col": "visit"},
    "reml_slope": {"random_slope_col": "visit", "lme_solver": "reml"},
    "covariate_nuisance": {"covar_cols": ["age"], "nuisance_cols": ["iqm"]},
    "fit_only_nuisance": {"fit_only_covar_cols": ["age"], "nuisance_cols": ["iqm"]},
    "quantile": {"quantile_pre": True},
    "heteroscedastic": {"covar_cols": ["age"], "heteroscedastic": True},
    "everything": {
        "covar_cols": ["age"],
        "nuisance_cols": ["iqm"],
        "heteroscedastic": True,
        "quantile_pre": True,
        "random_slope_col": "visit",
    },
    "nested_batches": {"site_col": ["vendor", "site_id"]},
    "crossed_batches": {"site_col": ["site_id", "coil"]},
    "sequential": {"site_col": ["site_id", "coil"], "multibatch_strategy": "sequential"},
    "site_free": {"site_col": None, "nuisance_cols": ["iqm"]},
}


def _cohort(
    seed: int = 0, *, crossed: bool = False, n_subjects: int = 120, slope_sd: float = 0.2
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a table with 3 visits per subject, and the features without site offset and noise."""
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0.0, 1.0, size=(3, 4))
    rows, truth = [], []
    for i in range(n_subjects):
        level, trend = rng.normal(size=4), slope_sd * rng.normal(size=4)
        age = rng.uniform(20.0, 80.0)
        for visit in range(3):
            site = visit if crossed else i % 3
            signal = level + trend * visit + 0.01 * (age - 50.0)
            iqm = rng.normal()
            truth.append(signal)
            values = signal + offsets[site] + SITE_NOISE[site] * rng.normal(size=4) + 0.1 * iqm
            rows.append(
                {
                    **dict(zip(FEATURES, values, strict=True)),
                    "site_id": f"S{site}",
                    "vendor": f"V{min(site, 1)}",
                    "coil": f"C{rng.integers(0, 2)}",
                    "subject_id": f"p{i:03d}",
                    "visit": float(visit),
                    "age": age,
                    "iqm": iqm,
                }
            )
    return (pd.DataFrame(rows), np.array(truth))


def _values(table: Any) -> np.ndarray:
    return np.asarray(table[FEATURES], dtype=np.float64)


def _r2(out: np.ndarray, truth: np.ndarray) -> float:
    err = (out - out.mean(axis=0)) - (truth - truth.mean(axis=0))
    return 1.0 - float(np.sum(err**2) / np.sum((truth - truth.mean(axis=0)) ** 2))


def _split(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(df["subject_id"] < "p080")


@pytest.mark.parametrize("mode", MODES)
def test_training_rows_under_new_names_give_the_training_output(mode: str) -> None:
    df, _ = _cohort()
    harm = TohoHarmonizer(**{**LONG, **MODES[mode]}).fit(df)
    renamed = df.assign(subject_id="new_" + df["subject_id"])
    np.testing.assert_allclose(_values(harm.transform(renamed)), _values(harm.transform(df)), atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_inverse_recovers_new_subjects(mode: str, tmp_path: Path) -> None:
    df, _ = _cohort(crossed=mode == "slope")
    train = _split(df)
    harm = TohoHarmonizer(**{**LONG, **MODES[mode]}).fit(df[train])
    # Training subjects, new subjects, one-visit subjects and an unregistered site in one call
    table = df[~((df["subject_id"] > "p110") & (df["visit"] > 0))].copy()
    table.loc[(table["subject_id"] > "p100") & (table["visit"] == 2), "site_id"] = "S_new"
    out = harm.transform(table)
    np.testing.assert_allclose(_values(harm.inverse_transform(out)), _values(table), atol=1e-8)

    harm.save(tmp_path / "model.toho")
    loaded = TohoHarmonizer.load(tmp_path / "model.toho")
    np.testing.assert_allclose(_values(loaded.transform(table)), _values(out), atol=1e-12)


@pytest.mark.parametrize("solver", ["ridge_blup", "reml"])
@pytest.mark.parametrize("crossed", [False, True])
def test_new_subjects_are_as_accurate_as_without_subject_col(solver: str, crossed: bool) -> None:
    scores = []
    for seed in range(6):
        df, truth = _cohort(seed, crossed=crossed, slope_sd=0.0)
        train = _split(df)
        plain = TohoHarmonizer(feature_cols=FEATURES, site_col="site_id").fit(df[train])
        longitudinal = TohoHarmonizer(**LONG, lme_solver=solver).fit(df[train])
        scores.append([_r2(_values(m.transform(df[~train])), truth[~train]) for m in (plain, longitudinal)])
    without, with_subjects = np.mean(scores, axis=0)
    assert with_subjects > without


def test_output_does_not_depend_on_the_other_subjects() -> None:
    df, _ = _cohort()
    train = _split(df)
    harm = TohoHarmonizer(**LONG).fit(df[train])
    out = harm.transform(df)
    for name in ("p003", "p090", "p101"):
        one = df["subject_id"] == name
        np.testing.assert_allclose(_values(harm.transform(df[one])), _values(out[one]), atol=1e-12)


def test_unknown_site_passes_through_and_does_not_change_other_visits() -> None:
    df, _ = _cohort(crossed=True)
    train = _split(df)
    harm = TohoHarmonizer(**LONG).fit(df[train])
    test = df[~train].reset_index(drop=True)
    at_new = test["visit"] == 2
    test.loc[at_new, "site_id"] = "S_new"
    test.loc[at_new, FEATURES] += 50.0
    out = _values(harm.transform(test))
    np.testing.assert_allclose(out[at_new], _values(test[at_new]), atol=1e-10)
    np.testing.assert_allclose(out[~at_new], _values(harm.transform(test[~at_new])), atol=1e-10)


@pytest.mark.parametrize("strategy", ["auto", "sequential"])
def test_unknown_site_does_not_change_other_visits_in_a_multi_batch_model(strategy: str) -> None:
    df, _ = _cohort(crossed=True)
    df.loc[df["coil"] == "C1", FEATURES] = 1.8 * df.loc[df["coil"] == "C1", FEATURES] + 1.0
    train = _split(df)
    settings = {"site_col": ["site_id", "coil"], "multibatch_strategy": strategy}
    harm = TohoHarmonizer(**{**LONG, **settings}).fit(df[train])
    test = df[~train].reset_index(drop=True)
    at_new = test["visit"] == 2
    test.loc[at_new, "site_id"] = "S_new"
    test.loc[at_new, FEATURES] += 5.0
    out = harm.transform(test)
    np.testing.assert_allclose(_values(out[~at_new]), _values(harm.transform(test[~at_new])), atol=1e-10)
    np.testing.assert_allclose(_values(harm.inverse_transform(out)), _values(test), atol=1e-8)


@pytest.mark.parametrize("solver", ["ridge_blup", "reml"])
def test_inverse_recovers_new_subjects_with_tied_values(solver: str) -> None:
    for seed in range(20):  # seeds 2, 3 and 10 failed with ridge_blup when the solver judged relative error
        df, _ = _cohort(seed)
        df[FEATURES] = np.where(_values(df) < 1.0, 0.0, _values(df))
        harm = TohoHarmonizer(**LONG, lme_solver=solver, quantile_pre=True, quantile_shrinkage_n0=0.0)
        out = harm.fit(df[_split(df)]).transform(df)
        np.testing.assert_allclose(_values(harm.inverse_transform(out)), _values(df), atol=1e-7)


def test_inverse_crosses_quantile_knots() -> None:
    df, _ = _cohort(37)  # one subject stopped before a knot with this seed
    df[FEATURES] = np.where(_values(df) < 1.0, 0.0, _values(df))
    settings = {"quantile_pre": True, "quantile_shrinkage_n0": 0.0, "heteroscedastic": True, "covar_cols": ["age"]}
    out = (harm := TohoHarmonizer(**LONG, **settings).fit(df[_split(df)])).transform(df)
    np.testing.assert_allclose(_values(harm.inverse_transform(out)), _values(df), atol=1e-8)


def test_rows_without_subject_ids_are_one_visit_subjects() -> None:
    df, _ = _cohort()
    x, sites = _values(df), df["site_id"].to_numpy()
    harm = TohoHarmonizer().fit(x, sites=sites, subjects=df["subject_id"].to_numpy())
    single = np.array([f"row{i}" for i in range(len(df))])
    out = harm.transform(x, sites=sites)
    np.testing.assert_allclose(out, harm.transform(x, sites=sites, subjects=single), atol=1e-12)
    np.testing.assert_allclose(harm.inverse_transform(out, sites=sites), x, atol=1e-8)


@pytest.mark.parametrize("solver", ["ridge_blup", "reml"])
def test_calibration_with_one_visit_per_subject_does_not_enlarge_noise(solver: str) -> None:
    ratios = []
    for seed in range(6):
        df, truth = _cohort(seed, crossed=True, n_subjects=180, slope_sd=0.0)
        new = df["site_id"] == "S2"
        train = _split(df) & ~new
        calibration = new & (df["subject_id"] >= "p080") & (df["subject_id"] < "p110")
        test = df["subject_id"] >= "p110"
        harm = TohoHarmonizer(**LONG, lme_solver=solver).fit(df[train]).adapt_unseen_site(df[calibration])
        out = harm.transform(df[test])
        np.testing.assert_allclose(_values(harm.inverse_transform(out)), _values(df[test]), atol=1e-8)
        at_new = np.asarray(new[test])
        error = _values(out) - truth[test]
        error = error[at_new] - error[at_new].mean(axis=0)
        ratios.append(np.std(error) / SITE_NOISE[2])
    assert np.mean(ratios) < 1.15


def test_model_without_the_new_terms_keeps_its_output_and_warns() -> None:
    df, _ = _cohort()
    harm = TohoHarmonizer(**LONG).fit(df[_split(df)])
    assert harm.lme_ is not None
    del harm.lme_.psi_, harm.lme_.intercept_, harm.lme_.residual_share_  # as in an earlier pickle
    with pytest.warns(TohoRegimeWarning, match="earlier version of toho"):
        out = harm.transform(df)
    with pytest.warns(TohoRegimeWarning, match="earlier version of toho"):
        np.testing.assert_allclose(_values(harm.inverse_transform(out)), _values(df), atol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        harm.transform(df[_split(df)])  # training subjects only
