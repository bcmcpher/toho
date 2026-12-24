"""Audit that refits the harmonizer in each cross-validation fold.

`audit_harmonization` scores tables that are already harmonized, so it usually audits the rows that
the harmonizer was fitted on. `audit_with_refit` measures the performance on rows that the
harmonizer did not use.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone

from toho._scoring import Fold, Split, class_splits, make_folds, numeric_splits
from toho.diagnostics import (
    _MIN_COVARIATE_N,
    HarmonizationAudit,
    _adjustment_design,
    _audit_single_batch_level,
    _resolve_batch_cols,
    _resolve_groups,
    _score_covariates,
    _site_auc,
    _site_codes,
    _unscored_message,
    min_per_class,
)
from toho.estimator import TohoHarmonizer, TohoRegimeWarning

_FOLD_MEANS = (
    "eta2_raw",
    "eta2_harmonized",
    "eta2_adjusted_raw",
    "eta2_adjusted_harmonized",
    "cov_frob_raw",
    "cov_frob_harmonized",
)


def _outer_splits(
    df: pd.DataFrame,
    batch_cols: Sequence[str],
    primary_col: str | None,
    groups: np.ndarray | None,
    unit: str,
    *,
    n_splits: int,
    random_state: int,
) -> list[Split]:
    """Split rows so that every batch level is in each training fold, or raise."""
    if primary_col is None:
        n_units = len(df) if groups is None else len(np.unique(groups))
        if n_units < 4 or n_splits < 2:
            raise ValueError(f"audit_with_refit needs at least 4 {unit}s and n_splits >= 2.")
        return numeric_splits(len(df), groups=groups, n_splits=n_splits, random_state=random_state)

    y = _site_codes(df[primary_col].astype(str).to_numpy())
    if int(np.max(y)) == 0:
        raise ValueError(f"audit_with_refit needs at least two levels in {primary_col!r}.")
    splits = class_splits(
        y, groups=groups, min_count=min_per_class(unit), n_splits=n_splits, random_state=random_state
    )
    if splits is None:
        raise ValueError(
            f"audit_with_refit needs n_splits >= 2, at least {min_per_class(unit)} {unit}s in each "
            f"level of {primary_col!r}, and every level in each training fold."
        )
    for col in batch_cols:
        levels = df[col].astype(str).to_numpy()
        for train, test in splits:
            absent = sorted(set(levels[test]) - set(levels[train]))
            if absent:
                raise ValueError(f"A training fold has no rows of {col!r} level(s) {absent}.")
    return splits


def _refit_fold(
    harmonizer: TohoHarmonizer, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Fit a copy on the training rows. Return features, harmonized train and test rows, and warnings."""
    messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = clone(harmonizer).fit(train_df)
        fcols = list(fitted.feature_cols_)
        x_train, x_test = (
            fitted.transform(part)[fcols].to_numpy(dtype=np.float64) for part in (train_df, test_df)
        )
    for item in caught:
        if issubclass(item.category, TohoRegimeWarning):
            messages.append(str(item.message))
        else:
            warnings.warn(item.message, stacklevel=3)
    return (fcols, x_train, x_test, messages)


def audit_with_refit(
    df: pd.DataFrame,
    harmonizer: TohoHarmonizer,
    *,
    covar_cols: Sequence[str] | None = None,
    subject_col: str | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    run_classifiers: bool = True,
) -> HarmonizationAudit:
    """Audit a harmonizer on rows that it was not fitted on, with one fit per fold.

    In each fold, a copy of `harmonizer` is fitted on the training rows and applied to the training
    and the held-out rows. The site and covariate classifiers are trained on the training rows and
    scored on the held-out rows. `eta^2` and the covariance distance are computed on the held-out
    rows of each fold, then averaged with the fold sizes as weights. They are higher than in
    `audit_harmonization`, because a fold has fewer rows. Compare them with the raw values.

    Parameters
    ----------
    df : DataFrame
        Raw table with all columns that `harmonizer` uses.
    harmonizer : TohoHarmonizer
        Supplies the settings. It is copied, and does not need to be fitted.
    covar_cols : Sequence[str], optional
        Covariates to score and to adjust `eta^2` for. The default is `harmonizer.covar_cols`.
        If the harmonizer uses a covariate, `transform` reads its held-out values, so its score is
        not an honest prediction score. The report contains a warning for each such column.
    subject_col : str, optional
        Keeps all rows of a subject in one fold. The default is `harmonizer.subject_col`. In
        longitudinal mode, held-out subjects are then new to the harmonizer.

    Raises
    ------
    ValueError
        If a site has too few rows or subjects to be in each training fold.
    """
    if len(df) == 0:
        raise ValueError("df has no rows.")
    df = df.reset_index(drop=True)
    batch_cols = _resolve_batch_cols(df, harmonizer.site_col)
    subject = subject_col if subject_col is not None else harmonizer.subject_col
    groups = _resolve_groups(df, subject)
    unit: Literal["row", "subject"] = "row" if groups is None else "subject"
    primary_col = max(batch_cols, key=lambda c: df[c].astype(str).nunique()) if batch_cols else None
    splits = _outer_splits(
        df, batch_cols, primary_col, groups, unit, n_splits=n_splits, random_state=random_state
    )

    harm_folds: list[Fold] = []
    messages: list[str] = []
    fcols: list[str] = []
    for train, test in splits:
        fold_cols, x_train, x_test, fold_messages = _refit_fold(harmonizer, df.iloc[train], df.iloc[test])
        if fcols and fold_cols != fcols:
            raise ValueError("The folds have different features. Set feature_cols on the harmonizer.")
        fcols = fold_cols
        messages.extend(fold_messages)
        harm_folds.append(Fold(train=train, test=test, x_train=x_train, x_test=x_test))
    if subject in fcols:
        raise ValueError(f"subject_col={subject!r} is a feature. Set feature_cols on the harmonizer.")
    x_raw = df[fcols].to_numpy(dtype=np.float64)
    raw_folds = make_folds(x_raw, splits)

    scored = list(covar_cols if covar_cols is not None else harmonizer.covar_cols or [])
    used = {*(harmonizer.covar_cols or []), *(harmonizer.spline_cols or [])}
    design, complete = _adjustment_design(df, scored, [c for c in harmonizer.spline_cols or [] if c in scored])
    levels = {
        col: _held_out_level(df[col].astype(str).to_numpy(), raw_folds, harm_folds, design, complete)
        for col in batch_cols
    }

    def choose_folds(
        metric: str, valid: np.ndarray, y: np.ndarray
    ) -> tuple[list[Fold], list[Fold]] | None:
        unit_ids = np.flatnonzero(valid) if groups is None else groups[valid]
        if metric == "r2":
            enough = len(np.unique(unit_ids)) >= _MIN_COVARIATE_N
        else:
            enough = all(
                len(np.unique(unit_ids[y == k])) >= min_per_class(unit) for k in range(int(np.max(y)) + 1)
            )
        if not enough:
            return None
        raw_v = _restrict_folds(raw_folds, valid)
        if metric == "r2":
            complete_training = all(len(f.train) >= 2 for f in raw_v)
        else:
            complete_training = all(len(np.unique(y[f.train])) == int(np.max(y)) + 1 for f in raw_v)
        return (raw_v, _restrict_folds(harm_folds, valid)) if complete_training else None

    covar_scores, covar_none = _score_covariates(df, scored, choose_folds, random_state=random_state)
    nuisance = [*(harmonizer.nuisance_cols or []), *(harmonizer.nuisance_spline_cols or [])]
    nuis_scores, nuis_none = _score_covariates(
        df, list(dict.fromkeys(nuisance)), choose_folds, random_state=random_state
    )
    metrics = {c: i["metric"] for c, i in [*covar_scores.items(), *nuis_scores.items()]}
    messages.extend(_unscored_message(c, metrics[c], unit) for c in dict.fromkeys(covar_none + nuis_none))
    messages.extend(
        f"The score for {c!r} is not an honest prediction score: the harmonizer reads this covariate "
        "in held-out rows."
        for c in covar_scores
        if c in used and c not in covar_none
    )

    auc: dict[str, float] = {}
    if run_classifiers and primary_col is not None:
        y_site = _site_codes(df[primary_col].astype(str).to_numpy())
        for name, folds in (("raw", raw_folds), ("harmonized", harm_folds)):
            auc[f"oos_site_lr_auc_{name}"], auc[f"oos_site_rf_auc_{name}"] = _site_auc(
                folds, y_site, random_state=random_state
            )

    primary: dict[str, Any] = levels[primary_col] if primary_col is not None else {}
    return HarmonizationAudit(
        n_samples=len(df),
        n_features=len(fcols),
        n_sites=primary.get("n_levels", 0),
        min_site_n=primary.get("min_n", 0),
        median_site_n=primary.get("median_n", 0.0),
        site_counts=primary.get("counts", {}),
        mean_site_eta2_raw=primary.get("eta2_raw", 0.0),
        mean_site_eta2_harmonized=primary.get("eta2_harmonized", 0.0),
        cov_frob_raw=primary.get("cov_frob_raw", 0.0),
        cov_frob_harmonized=primary.get("cov_frob_harmonized", 0.0),
        mean_site_eta2_adjusted_raw=primary.get("eta2_adjusted_raw"),
        mean_site_eta2_adjusted_harmonized=primary.get("eta2_adjusted_harmonized"),
        covar_preservation=covar_scores,
        nuisance_attenuation=nuis_scores,
        batch_audits={c: {k: v for k, v in i.items() if k != "counts"} for c, i in levels.items()}
        if len(batch_cols) > 1
        else {},
        warnings=list(dict.fromkeys(messages)),
        cv_unit=unit,
        fit_scope="out_of_fold",
        **auc,
    )


def _held_out_level(
    sites: np.ndarray,
    raw_folds: Sequence[Fold],
    harm_folds: Sequence[Fold],
    design: np.ndarray | None,
    complete: np.ndarray | None,
) -> dict[str, Any]:
    """Average the batch statistics of the held-out rows over the folds. Counts are for all rows."""
    row_in_design = np.cumsum(complete) - 1 if complete is not None else None
    per_fold: list[dict[str, Any]] = []
    for raw, harm in zip(raw_folds, harm_folds, strict=True):
        c_fold: np.ndarray | None = None
        mask: np.ndarray | None = None
        if design is not None and complete is not None and row_in_design is not None:
            mask = complete[raw.test]
            if int(np.sum(mask)) >= 3:
                c_fold = design[row_in_design[raw.test[mask]]]
        per_fold.append(_audit_single_batch_level(raw.x_test, harm.x_test, sites[raw.test], c_fold, mask))
    weights = np.array([len(f.test) for f in raw_folds], dtype=np.float64)
    names, counts = np.unique(sites, return_counts=True)
    level: dict[str, Any] = {
        "n_levels": len(names),
        "min_n": int(np.min(counts)),
        "median_n": float(np.median(counts)),
        "counts": {str(s): int(c) for s, c in zip(names, counts, strict=True)},
    }
    for key in _FOLD_MEANS:
        known = np.array([info[key] is not None for info in per_fold])
        values = np.array([info[key] for info in per_fold if info[key] is not None], dtype=np.float64)
        level[key] = float(np.average(values, weights=weights[known])) if len(values) else None
    return level


def _restrict_folds(folds: Sequence[Fold], valid: np.ndarray) -> list[Fold]:
    """Keep the rows in `valid`, and number them as in an array that has only these rows."""
    new_row = np.cumsum(valid) - 1
    kept: list[Fold] = []
    for f in folds:
        in_train, in_test = valid[f.train], valid[f.test]
        if np.any(in_test):
            kept.append(
                Fold(
                    train=new_row[f.train[in_train]],
                    test=new_row[f.test[in_test]],
                    x_train=f.x_train[in_train],
                    x_test=f.x_test[in_test],
                )
            )
    return kept
