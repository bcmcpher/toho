"""Audit that refits the harmonizer in each cross-validation fold.

`audit_harmonization` scores tables that are already harmonized, so it usually audits the rows that
the harmonizer was fitted on. `audit_with_refit` measures the performance on rows that the
harmonizer did not use.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone

from toho._scoring import Fold, Split, class_splits, make_folds, numeric_splits
from toho.covariates import fit_covariate_effects
from toho.diagnostics import (
    _MIN_COVARIATE_N,
    HarmonizationAudit,
    _adjustment_design,
    _mean_pairwise_cov_frob,
    _mean_site_eta2,
    _resolve_batch_cols,
    _resolve_groups,
    _score_covariates,
    _site_auc,
    _site_codes,
    _small_site_warnings,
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
    caught_messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # A table output gives the feature columns by name in every mode.
        fitted = clone(harmonizer).set_params(return_features_only=False).fit(train_df)
        fcols = list(fitted.feature_cols_)
        x_train, x_test = (
            fitted.transform(part)[fcols].to_numpy(dtype=np.float64) for part in (train_df, test_df)
        )
    for item in caught:
        if issubclass(item.category, TohoRegimeWarning):
            caught_messages.append(str(item.message))
        else:
            warnings.warn(item.message, stacklevel=3)
    # A stage of a multi-batch model warns without the "[column]" prefix that fit_warnings_ has.
    recorded = list(fitted.fit_warnings_)
    extra = [m for m in caught_messages if not any(r.endswith(m) for r in recorded)]
    return (fcols, x_train, x_test, recorded + extra)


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
    `audit_harmonization`, because a fold has fewer rows. Compare them with the raw values. The
    adjusted `eta^2` uses covariate slopes from the training rows. A fold with too few rows for a
    statistic is left out of its mean.

    The `oos_site_*` scores come from classifiers that are trained on harmonized training rows. The
    maps remove the site means of exactly these rows, so these scores stay near 0.5 even if the maps
    leave an offset in new rows. The `held_out_site_*` scores show such an offset. They come from
    classifiers that are cross-validated within the held-out rows of each fold. With few held-out
    rows they are noisy and too low, so a low value does not prove that no offset is left.

    Parameters
    ----------
    df : DataFrame
        Raw table with all columns that `harmonizer` uses.
    harmonizer : TohoHarmonizer
        Supplies the settings. It is copied, and does not need to be fitted.
    covar_cols : Sequence[str], optional
        Covariates to score. The default is `harmonizer.covar_cols`. `eta^2` is adjusted for these
        and for `harmonizer.spline_cols`.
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
    design, complete = _adjustment_design(df, scored, harmonizer.spline_cols)
    levels: dict[str, dict[str, Any]] = {}
    for col in batch_cols:
        levels[col], level_messages = _held_out_level(
            col, df[col].astype(str).to_numpy(), raw_folds, harm_folds, design, complete
        )
        messages.extend(level_messages)
    if primary_col is not None:
        messages.extend(_small_site_warnings(levels[primary_col]["min_n"]))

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
        within = _within_held_out_auc(
            raw_folds, harm_folds, y_site, groups, unit, n_splits=n_splits, random_state=random_state
        )
        auc.update(within)
        if not within:
            messages.append(
                f"No site AUC within held-out rows: no fold has {min_per_class(unit)} {unit}s in each "
                f"level of {primary_col!r}. Use fewer splits. Until then, the site AUC cannot show an "
                "offset that the maps leave in new rows."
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
        warnings=_merge_messages(messages),
        cv_unit=unit,
        fit_scope="out_of_fold",
        **auc,
    )


def _without_covariates(
    x_train: np.ndarray, x_test: np.ndarray, sites_train: np.ndarray, c_train: np.ndarray, c_test: np.ndarray
) -> np.ndarray:
    """Remove covariate effects from held-out rows, with slopes from the training rows.

    Slopes that are fitted on the few held-out rows would absorb the variance within site, and
    `eta^2` would approach 1 without a site effect.
    """
    _, beta = fit_covariate_effects(x_train, sites_train, c_train)
    return x_test if beta is None else np.asarray(x_test - c_test @ beta)


def _held_out_eta2(x_raw: np.ndarray, x_harm: np.ndarray, sites: np.ndarray) -> list[float | None]:
    """Return `eta^2` of raw and harmonized rows, or None if the rows cannot show a site effect."""
    if not len(np.unique(sites)) >= 2 or len(sites) <= len(np.unique(sites)):
        return [None, None]
    return [_mean_site_eta2(x_raw, sites), _mean_site_eta2(x_harm, sites)]


def _held_out_level(
    col: str,
    sites: np.ndarray,
    raw_folds: Sequence[Fold],
    harm_folds: Sequence[Fold],
    design: np.ndarray | None,
    complete: np.ndarray | None,
) -> tuple[dict[str, Any], list[str]]:
    """Average the batch statistics of the held-out rows over the folds that have enough rows.

    Counts are for all rows. The second value lists the statistics that no fold can give.
    """
    per_fold: dict[str, list[float | None]] = {key: [] for key in _FOLD_MEANS}
    full_design: np.ndarray | None = None
    if design is not None and complete is not None:
        full_design = np.zeros((len(sites), design.shape[1]))
        full_design[complete] = design
    for raw, harm in zip(raw_folds, harm_folds, strict=True):
        s_test = sites[raw.test]
        eta2 = _held_out_eta2(raw.x_test, harm.x_test, s_test)
        adjusted: list[float | None] = [None, None]
        if full_design is not None and complete is not None:
            in_tr, in_te = complete[raw.train], complete[raw.test]
            if int(np.sum(in_tr)) >= 3 and np.any(in_te):
                resid = [
                    _without_covariates(
                        f.x_train[in_tr],
                        f.x_test[in_te],
                        sites[f.train[in_tr]],
                        full_design[f.train[in_tr]],
                        full_design[f.test[in_te]],
                    )
                    for f in (raw, harm)
                ]
                adjusted = _held_out_eta2(resid[0], resid[1], s_test[in_te])
        # A covariance needs at least 3 rows, and a distance needs two of them.
        frob: list[float | None] = [None, None]
        if int(np.sum(np.unique(s_test, return_counts=True)[1] >= 3)) >= 2:
            frob = [_mean_pairwise_cov_frob(f.x_test, s_test) for f in (raw, harm)]
        for key, value in zip(_FOLD_MEANS, [*eta2, *adjusted, *frob], strict=True):
            per_fold[key].append(value)

    weights = np.array([len(f.test) for f in raw_folds], dtype=np.float64)
    names, counts = np.unique(sites, return_counts=True)
    level: dict[str, Any] = {
        "n_levels": len(names),
        "min_n": int(np.min(counts)),
        "median_n": float(np.median(counts)),
        "counts": {str(s): int(c) for s, c in zip(names, counts, strict=True)},
    }
    for key, values in per_fold.items():
        known = np.array([v is not None for v in values])
        scored = np.array([v for v in values if v is not None], dtype=np.float64)
        level[key] = float(np.average(scored, weights=weights[known])) if len(scored) else None
    messages = [
        f"No {name} for {col!r}: no held-out fold has {needed}. Use fewer splits or larger sites."
        for name, key, needed in (
            ("eta^2", "eta2_raw", "two levels and more rows than levels"),
            ("covariance distance", "cov_frob_raw", "two levels with at least 3 rows"),
            ("adjusted eta^2", "eta2_adjusted_raw", "enough rows with complete covariates"),
        )
        if level[key] is None and (key != "eta2_adjusted_raw" or design is not None)
    ]
    return (level, messages)


def _within_held_out_auc(
    raw_folds: Sequence[Fold],
    harm_folds: Sequence[Fold],
    y: np.ndarray,
    groups: np.ndarray | None,
    unit: str,
    *,
    n_splits: int,
    random_state: int,
) -> dict[str, float]:
    """Cross-validate site classifiers within the held-out rows of each fold, and average the AUC.

    These classifiers learn from rows that the harmonizer did not see, so they can find an offset
    that the maps leave in new rows. Returns an empty mapping if no fold has enough rows.
    """
    scores: list[list[float]] = []
    weights: list[int] = []
    for raw, harm in zip(raw_folds, harm_folds, strict=True):
        levels, y_test = np.unique(y[raw.test], return_inverse=True)
        if len(levels) < 2:
            continue
        inner = class_splits(
            y_test,
            groups=None if groups is None else groups[raw.test],
            min_count=min_per_class(unit),
            n_splits=n_splits,
            random_state=random_state,
        )
        if inner is not None:
            raw_auc = _site_auc(make_folds(raw.x_test, inner), y_test, random_state=random_state)
            harm_auc = _site_auc(make_folds(harm.x_test, inner), y_test, random_state=random_state)
            scores.append([*raw_auc, *harm_auc])
            weights.append(len(raw.test))
    if not scores:
        return {}
    means = np.average(np.array(scores), axis=0, weights=weights)
    names = ("lr_auc_raw", "rf_auc_raw", "lr_auc_harmonized", "rf_auc_harmonized")
    return {f"held_out_site_{name}": float(v) for name, v in zip(names, means, strict=True)}


def _merge_messages(messages: Sequence[str]) -> list[str]:
    """Drop repeats. Messages of different folds that differ only in a count are repeats."""
    kept: dict[str, str] = {}
    for message in messages:
        kept.setdefault(re.sub(r"=[\d.]+", "=#", message), message)
    return list(kept.values())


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
