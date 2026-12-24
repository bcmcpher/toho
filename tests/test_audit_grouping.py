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
    assert audit.warnings == []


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
