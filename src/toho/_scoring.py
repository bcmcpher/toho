"""Cross-validated scores for predicting a site or a covariate from the features.

All rows of one subject can be kept in one fold. Without this, a classifier learns to recognize the
subject, and its score is reported as site or covariate signal. The audit in `toho.diagnostics` and
the scripts in `benchmarks/` share these functions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Split = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Fold:
    """Row numbers and features of one train/test split.

    The features are stored per fold because a harmonizer that is refitted in each fold gives
    different values for the same row.
    """

    train: np.ndarray
    test: np.ndarray
    x_train: np.ndarray
    x_test: np.ndarray


def make_folds(x: np.ndarray, splits: Sequence[Split]) -> list[Fold]:
    """Take the train and test rows of `x` for each split."""
    return [Fold(train=tr, test=te, x_train=x[tr], x_test=x[te]) for tr, te in splits]


def class_splits(
    y: np.ndarray,
    *,
    groups: np.ndarray | None,
    min_count: int,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[Split] | None:
    """Split rows into folds stratified by `y`; `groups` keeps all rows of one subject in one fold.

    `y` holds codes 0..K-1. Returns None if there is one class, if a class has fewer than
    `min_count` rows (or groups), or if a training fold lacks a class.
    """
    n_classes = int(np.max(y)) + 1
    if groups is None:
        smallest = int(np.min(np.bincount(y)))
    else:
        smallest = min(len(np.unique(groups[y == k])) for k in range(n_classes))
    eff_splits = min(int(n_splits), smallest)
    if n_classes < 2 or smallest < min_count or eff_splits < 2:
        return None
    x_unused = np.zeros((len(y), 1))
    if groups is None:
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
        return list(skf.split(x_unused, y))
    # With shuffle=True, scikit-learn 1.7 and earlier do not stratify correctly. A random order of
    # the subject codes gives the same randomness, because the splitter breaks ties by code.
    codes = np.unique(groups, return_inverse=True)[1]
    codes = np.random.default_rng(random_state).permutation(int(np.max(codes)) + 1)[codes]
    sgkf = StratifiedGroupKFold(n_splits=eff_splits)
    splits = [(tr, te) for tr, te in sgkf.split(x_unused, y, codes) if len(te) > 0]
    if any(len(np.unique(y[tr])) < n_classes for tr, _ in splits):
        return None
    return splits


def numeric_splits(
    n_rows: int,
    *,
    groups: np.ndarray | None,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[Split]:
    """Split rows into folds without stratification; `groups` keeps one subject in one fold."""
    if groups is not None:
        gkf = GroupKFold(n_splits=min(int(n_splits), len(np.unique(groups))))
        return list(gkf.split(np.zeros((n_rows, 1)), groups=groups))
    perm = np.random.default_rng(random_state).permutation(n_rows)
    splits: list[Split] = []
    for test in np.array_split(perm, min(int(n_splits), n_rows // 2)):
        in_train = np.ones(n_rows, dtype=bool)
        in_train[test] = False
        splits.append((np.flatnonzero(in_train), test))
    return splits


def class_probabilities(
    folds: Sequence[Fold], y: np.ndarray, make_classifier: Callable[[], Any]
) -> np.ndarray:
    """Out-of-fold class probabilities. Each training fold must contain every class of `y`."""
    probs = np.zeros((len(y), int(np.max(y)) + 1), dtype=np.float64)
    for fold in folds:
        clf = make_classifier()
        clf.fit(fold.x_train, y[fold.train])
        probs[fold.test] = clf.predict_proba(fold.x_test)
    return probs


def ridge_predictions(folds: Sequence[Fold], y: np.ndarray) -> np.ndarray:
    """Out-of-fold ridge regression predictions of a numeric target."""
    preds = np.zeros(len(y), dtype=np.float64)
    for fold in folds:
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(fold.x_train, y[fold.train])
        preds[fold.test] = model.predict(fold.x_test)
    return preds


def macro_auc(y: np.ndarray, probs: np.ndarray) -> float:
    """ROC-AUC for two classes, or the mean one-versus-rest ROC-AUC for more."""
    if probs.shape[1] == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    return float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
