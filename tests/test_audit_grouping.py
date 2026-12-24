"""Tests for audits with subject-grouped folds, and for the audit that refits in each fold."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toho import (
    HarmonizationAudit,
    TohoHarmonizer,
    audit_harmonization,
    audit_with_refit,
    harmonize_table,
)
from toho._scoring import class_splits
from toho.cli import main as cli_main
from toho.diagnostics import _mean_pairwise_cov_frob

FEATURES = [f"f{j}" for j in range(10)]


def _repeated_measures(
    seed: int, *, n_subjects: int = 60, n_sites: int = 2, offset: float = 0.0, traveling: bool = False
) -> pd.DataFrame:
    """Simulate five rows per subject. Subjects differ more than the rows of one subject."""
    rng = np.random.default_rng(seed)
    subject = np.repeat(np.arange(n_subjects), 5)
    if traveling:
        site = np.tile(np.arange(5) % n_sites, n_subjects)
    else:
        site = rng.permutation(np.arange(n_subjects) % n_sites)[subject]
    x = rng.normal(size=(n_subjects, 10))[subject] + 0.3 * rng.normal(size=(len(subject), 10))
    df = pd.DataFrame(x + offset * site[:, None], columns=FEATURES)
    df["site_id"] = [f"S{s}" for s in site]
    df["subject_id"] = [f"P{s}" for s in subject]
    df["sex"] = rng.permutation(np.arange(n_subjects) % 2)[subject]
    df["age"] = rng.uniform(20, 80, size=n_subjects)[subject]
    return df


def _audit(df: pd.DataFrame, **kwargs: object) -> HarmonizationAudit:
    kwargs.setdefault("subject_col", "subject_id")
    return audit_harmonization(df, df, FEATURES, **kwargs)  # type: ignore[arg-type]


def test_grouped_folds_report_no_site_signal_without_site_effect() -> None:
    audits = [_audit(_repeated_measures(seed)) for seed in range(10)]
    lr = np.mean([a.oos_site_lr_auc_raw for a in audits])
    rf = np.mean([a.oos_site_rf_auc_raw for a in audits])
    assert 0.35 < lr < 0.65
    assert 0.35 < rf < 0.65
    # Row folds show the error that the grouped folds correct.
    assert _audit(_repeated_measures(0), subject_col=None).oos_site_rf_auc_raw > 0.95


@pytest.mark.parametrize("traveling", [False, True])
def test_grouped_folds_still_detect_a_site_effect(traveling: bool) -> None:
    audit = _audit(_repeated_measures(1, offset=1.5, traveling=traveling))
    assert audit.oos_site_lr_auc_raw > 0.9
    assert audit.oos_site_rf_auc_raw > 0.9
    assert audit.warnings == []


def test_grouped_folds_report_no_signal_for_subject_constant_covariates() -> None:
    df = _repeated_measures(2)
    grouped = _audit(df, covar_cols=["sex"], nuisance_cols=["age"], run_classifiers=False)
    by_row = _audit(df, covar_cols=["sex"], nuisance_cols=["age"], run_classifiers=False, subject_col=None)
    assert grouped.covar_preservation["sex"]["raw"] < by_row.covar_preservation["sex"]["raw"] - 0.1
    assert grouped.nuisance_attenuation["age"]["raw"] < 0.1
    assert (grouped.cv_unit, by_row.cv_unit) == ("subject", "row")


def test_split_keeps_subjects_together_and_covers_all_rows() -> None:
    df = _repeated_measures(3, n_sites=3, traveling=True)
    groups = df["subject_id"].to_numpy()
    y = df["site_id"].astype("category").cat.codes.to_numpy()
    splits = class_splits(y, groups=groups, min_count=3)
    assert splits is not None
    for train, test in splits:
        assert not set(groups[train]) & set(groups[test])
        assert set(y[train]) == {0, 1, 2}
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(df)))


def test_each_training_fold_has_a_site_with_the_minimum_number_of_subjects() -> None:
    # Shuffled StratifiedGroupKFold fails here for some seeds in scikit-learn 1.7 and earlier.
    for seed in range(60):
        rng = np.random.default_rng(seed)
        subjects = np.repeat(np.arange(83), rng.integers(1, 4, size=83))
        y = rng.permutation(np.repeat([0, 1, 2], [3, 40, 40]))[subjects]
        assert class_splits(y, groups=subjects, min_count=3, random_state=seed) is not None


def test_too_few_subjects_gives_none_and_a_warning() -> None:
    df = _repeated_measures(4, n_subjects=9, n_sites=2)
    few = df["subject_id"].isin(["P0", "P1"])
    df["site_id"] = np.where(few, "S1", "S0")
    df["sex"] = few.astype(int)
    audit = _audit(df, covar_cols=["sex", "age"])
    assert audit.oos_site_lr_auc_raw is None and audit.oos_site_rf_auc_harmonized is None
    assert audit.covar_preservation["sex"] == {"metric": "auc", "raw": None, "harmonized": None}
    assert audit.covar_preservation["age"] == {"metric": "r2", "raw": None, "harmonized": None}
    text = "\n".join(audit.warnings)
    for expected in ("No site AUC for 'site_id'", "No score for 'sex'", "No score for 'age'"):
        assert expected in text
    assert _audit(df, subject_col=None).oos_site_lr_auc_raw is not None


def test_one_site_gives_no_auc() -> None:
    audit = _audit(_repeated_measures(5).assign(site_id="S0"))
    assert audit.oos_site_lr_auc_raw is None
    assert not any("No site AUC" in w for w in audit.warnings)


def test_missing_subjects_are_rejected() -> None:
    df = _repeated_measures(6)
    with pytest.raises(ValueError, match="not found"):
        _audit(df, subject_col="nope")
    df.loc[3, "subject_id"] = None
    with pytest.raises(ValueError, match="subject_col='subject_id'.*missing"):
        _audit(df)


def test_summary_states_the_fit_scope_and_puts_adjusted_eta2_first() -> None:
    df = _repeated_measures(7, offset=1.0)
    _, audit = harmonize_table(
        df, FEATURES, "site_id", ["age"], subject_col="subject_id", return_diagnostics=True
    )
    text = audit.summary()
    assert audit.cv_unit == "subject"
    assert "fitted on these same rows" in text and "OOS" not in text
    assert text.index("Adj Site eta^2") < text.index("Mean Site eta^2")
    assert "If it was fitted on these rows" in _audit(df, run_classifiers=False).summary()


def test_cli_passes_the_subject_column(tmp_path: Path) -> None:
    df = _repeated_measures(8, offset=1.0)
    raw, harm, fit_json, audit_json = (tmp_path / n for n in ("raw.csv", "harm.csv", "fit.json", "audit.json"))
    df.to_csv(raw, index=False)
    shared = ["--features-prefix", "f", "--subject-col", "subject_id"]
    assert cli_main(["fit-transform", "--input", str(raw), "--out", str(harm), "--audit-json", str(fit_json), *shared]) == 0
    assert cli_main(["audit", "--raw", str(raw), "--harmonized", str(harm), "--out-json", str(audit_json), *shared]) == 0
    fit, audit = (json.loads(p.read_text(encoding="utf-8")) for p in (fit_json, audit_json))
    assert fit["cv_unit"] == audit["cv_unit"] == "subject"
    assert (fit["fit_scope"], audit["fit_scope"]) == ("same_rows", "unspecified")
    assert fit["oos_site_rf_auc_raw"] == pytest.approx(audit["oos_site_rf_auc_raw"])


def test_refit_audit_fits_only_on_the_training_subjects(monkeypatch: pytest.MonkeyPatch) -> None:
    fitted: list[pd.DataFrame] = []
    transformed: list[pd.DataFrame] = []
    fit, transform = TohoHarmonizer.fit, TohoHarmonizer.transform

    def spy_fit(self, X, *args, **kwargs):  # type: ignore[no-untyped-def]
        fitted.append(X)
        return fit(self, X, *args, **kwargs)

    def spy_transform(self, X, *args, **kwargs):  # type: ignore[no-untyped-def]
        transformed.append(X)
        return transform(self, X, *args, **kwargs)

    monkeypatch.setattr(TohoHarmonizer, "fit", spy_fit)
    monkeypatch.setattr(TohoHarmonizer, "transform", spy_transform)
    df = _repeated_measures(0, offset=1.5)
    harmonizer = TohoHarmonizer(feature_cols=FEATURES)
    audit = audit_with_refit(df, harmonizer, subject_col="subject_id", run_classifiers=False)

    held_out = transformed[1::2]
    assert len(fitted) == len(held_out) == 5
    for train, test in zip(fitted, held_out, strict=True):
        assert not set(train["subject_id"]) & set(test["subject_id"])
    assert sorted(i for test in held_out for i in test.index) == list(range(len(df)))
    assert not hasattr(harmonizer, "feature_cols_")
    assert audit.fit_scope == "out_of_fold" and "refitted without" in audit.summary()


def test_refit_audit_shows_site_effects_that_the_same_row_audit_hides() -> None:
    df = _repeated_measures(1, offset=1.5)
    harmonizer = TohoHarmonizer(feature_cols=FEATURES)
    same_rows = audit_harmonization(df, harmonizer.fit_transform(df), FEATURES, subject_col="subject_id")
    refit = audit_with_refit(df, harmonizer, subject_col="subject_id")
    assert refit.oos_site_lr_auc_raw > 0.9 and refit.oos_site_lr_auc_harmonized < 0.7
    assert same_rows.mean_site_eta2_harmonized < 0.01
    assert 0.02 < refit.mean_site_eta2_harmonized < 0.5 * refit.mean_site_eta2_raw


@pytest.mark.parametrize(
    "settings",
    [
        {"site_col": ["coil", "site_id"]},
        {"site_col": None, "nuisance_cols": ["iqm"]},
        {"subject_col": "subject_id"},
    ],
)
def test_refit_audit_runs_in_each_mode(settings: dict[str, object]) -> None:
    df = _repeated_measures(2, offset=1.0)
    rng = np.random.default_rng(2)
    df["coil"] = rng.choice(["C0", "C1"], size=len(df))
    df["iqm"] = rng.normal(size=len(df))
    df.loc[:20, "age"] = np.nan
    df.index = np.zeros(len(df), dtype=int)  # labels must not matter
    audit = audit_with_refit(
        df, TohoHarmonizer(feature_cols=FEATURES, **settings), subject_col="subject_id", covar_cols=["sex", "age"]
    )
    assert audit.cv_unit == "subject"
    assert audit.covar_preservation["age"]["harmonized"] is not None
    assert (audit.oos_site_rf_auc_harmonized is None) == (settings.get("site_col", "") is None)
    assert set(audit.batch_audits) == (set(settings["site_col"]) if "coil" in str(settings) else set())
    # The coil has no effect here, so the model skips its covariance pass.
    assert all("covariance pass for 'coil' skipped" in w for w in audit.warnings)


def test_refit_audit_warns_about_covariates_that_the_harmonizer_reads() -> None:
    df = _repeated_measures(3)
    harmonizer = TohoHarmonizer(feature_cols=FEATURES, covar_cols=["sex"], subject_col="subject_id")
    audit = audit_with_refit(df, harmonizer, covar_cols=["sex", "age"], run_classifiers=False)
    assert audit.cv_unit == "subject"
    flagged = [w for w in audit.warnings if "not an honest prediction score" in w]
    assert len(flagged) == 1 and "'sex'" in flagged[0]


def test_refit_audit_gives_none_for_a_rare_category() -> None:
    df = _repeated_measures(4)
    df["rare"] = np.where(df["subject_id"] == "P0", "x", "y")
    audit = audit_with_refit(
        df, TohoHarmonizer(feature_cols=FEATURES), covar_cols=["rare"], subject_col="subject_id"
    )
    assert audit.covar_preservation["rare"]["raw"] is None
    assert any("No score for 'rare'" in w for w in audit.warnings)


def test_refit_audit_rejects_sites_that_cannot_be_in_each_training_fold() -> None:
    df = _repeated_measures(5)
    harmonizer = TohoHarmonizer(feature_cols=FEATURES)
    small = df.assign(site_id=np.where(df["subject_id"].isin(["P0", "P1"]), "S1", "S0"))
    with pytest.raises(ValueError, match="at least 3 subjects in each level of 'site_id'"):
        audit_with_refit(small, harmonizer, subject_col="subject_id")
    with pytest.raises(ValueError, match="at least two levels"):
        audit_with_refit(df.assign(site_id="S0"), harmonizer)


def _cross_sectional(
    seed: int, site_n: list[int], *, n_features: int = 5, offset: float = 0.0, slope: float = 0.0
) -> tuple[pd.DataFrame, list[str]]:
    """Simulate one row per subject. Age rises with the site number if `slope` is not zero."""
    rng = np.random.default_rng(seed)
    site = np.repeat(np.arange(len(site_n)), site_n)
    cols = [f"f{j}" for j in range(n_features)]
    age = rng.uniform(20, 60, size=len(site)) + (20.0 * site if slope else 0.0)
    x = rng.normal(0, offset, size=(len(site_n), n_features))[site] + slope * age[:, None]
    df = pd.DataFrame(x + rng.normal(size=x.shape), columns=cols)
    df["site_id"] = [f"S{s}" for s in site]
    df["age"] = age
    return df, cols


def test_refit_audit_leaves_out_statistics_that_no_fold_can_give() -> None:
    df, cols = _cross_sectional(0, [5] * 4, offset=2.0)
    harmonizer = TohoHarmonizer(feature_cols=cols)
    audit = audit_with_refit(df, harmonizer, run_classifiers=False)  # one row per site and fold
    assert audit.cov_frob_raw is None and audit.cov_frob_harmonized is None
    assert audit.mean_site_eta2_raw is None and audit.mean_site_eta2_harmonized is None
    text = "\n".join(audit.warnings)
    assert "No covariance distance for 'site_id'" in text and "No eta^2 for 'site_id'" in text
    assert "not computed" in audit.summary()
    fewer = audit_with_refit(df.loc[df.index.repeat(2)], harmonizer, n_splits=2, run_classifiers=False)
    assert fewer.cov_frob_raw is not None and fewer.cov_frob_raw > 0


def test_refit_audit_averages_only_the_folds_that_give_a_covariance_distance() -> None:
    # Held-out folds have 2 or 3 rows of S1, so only some folds give a distance.
    df, cols = _cross_sectional(1, [60, 12])
    df[cols] = df[cols].mul(np.where(df["site_id"] == "S1", 3.0, 1.0), axis=0)
    sites = df["site_id"].to_numpy()
    splits = class_splits((sites == "S1").astype(int), groups=None, min_count=2)
    assert splits is not None
    per_fold = [_mean_pairwise_cov_frob(df[cols].to_numpy()[te], sites[te]) for _, te in splits]
    weights = [len(te) for _, te in splits]
    known = [k for k, v in enumerate(per_fold) if v > 0]
    assert 0 < len(known) < 5
    expected = np.average([per_fold[k] for k in known], weights=[weights[k] for k in known])
    audit = audit_with_refit(df, TohoHarmonizer(feature_cols=cols), run_classifiers=False)
    assert audit.cov_frob_raw == pytest.approx(expected)


def test_refit_audit_adjusts_eta2_for_spline_columns_outside_covar_cols() -> None:
    df, cols = _cross_sectional(2, [40] * 3, slope=0.1)
    audit = audit_with_refit(df, TohoHarmonizer(feature_cols=cols, spline_cols=["age"]), run_classifiers=False)
    assert audit.mean_site_eta2_adjusted_raw is not None
    assert audit.mean_site_eta2_adjusted_raw < 0.5 * audit.mean_site_eta2_raw


def test_refit_audit_accepts_a_harmonizer_that_returns_only_features() -> None:
    df, cols = _cross_sectional(3, [30] * 3, offset=1.0)
    table = audit_with_refit(df, TohoHarmonizer(feature_cols=cols), run_classifiers=False)
    harmonizer = TohoHarmonizer(feature_cols=cols, return_features_only=True)
    assert audit_with_refit(df, harmonizer, run_classifiers=False).to_dict() == table.to_dict()
    assert harmonizer.return_features_only


def test_refit_adjusted_eta2_is_not_inflated_when_folds_are_small() -> None:
    # Six held-out rows, three sites and three covariates: slopes fitted there leave no variance.
    values = []
    for seed in range(5):
        df, cols = _cross_sectional(seed, [10] * 3)
        covars = ["age", "c1", "c2"]
        df[["c1", "c2"]] = np.random.default_rng(seed).normal(size=(len(df), 2))
        audit = audit_with_refit(df, TohoHarmonizer(feature_cols=cols), covar_cols=covars, run_classifiers=False)
        values.append((audit.mean_site_eta2_adjusted_raw, audit.mean_site_eta2_raw))
    adjusted, plain = np.mean(values, axis=0)
    assert abs(adjusted - plain) < 0.1  # no site effect: both are at the chance level of about 0.4


def test_refit_audit_reports_the_warnings_of_the_fit_and_of_the_plain_audit() -> None:
    df, cols = _cross_sectional(4, [40, 40, 4], offset=1.0)
    df[cols] = np.exp(df[cols])
    harmonizer = TohoHarmonizer(feature_cols=cols, quantile_pre="auto", quantile_auto_min_n=20)
    recorded = harmonizer.fit(df).fit_warnings_
    assert any("skipped small sites" in m for m in recorded)  # never sent through `warnings`
    messages = audit_with_refit(df, harmonizer, run_classifiers=False).warnings
    for start in ("quantile_pre='auto' skipped small sites", "Small-N site detected", "Ultra-small site detected"):
        assert sum(m.startswith(start) for m in messages) == 1


def test_within_held_out_auc_shows_an_offset_that_the_training_rows_hide() -> None:
    audits = []
    for seed in range(5):
        df, cols = _cross_sectional(seed, [15] * 3, n_features=50, offset=2.0)
        audits.append(audit_with_refit(df, TohoHarmonizer(feature_cols=cols, quantile_pre=False)))
    trained_on_training_rows = np.mean([a.oos_site_lr_auc_harmonized for a in audits])
    within_held_out = np.mean([a.held_out_site_lr_auc_harmonized for a in audits])
    assert trained_on_training_rows < 0.55 < 0.6 < within_held_out
    assert "within held-out rows" in audits[0].summary()


def test_within_held_out_auc_needs_enough_subjects() -> None:
    df = _repeated_measures(6, n_subjects=12)
    harmonizer = TohoHarmonizer(feature_cols=FEATURES)
    audit = audit_with_refit(df, harmonizer, subject_col="subject_id")
    assert audit.oos_site_lr_auc_harmonized is not None and audit.held_out_site_lr_auc_harmonized is None
    assert any("No site AUC within held-out rows" in w for w in audit.warnings)
    fewer = audit_with_refit(df, harmonizer, subject_col="subject_id", n_splits=2)
    assert fewer.held_out_site_lr_auc_harmonized is not None
