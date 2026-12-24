"""Input resolution and label checks for `TohoHarmonizer`.

`resolve_inputs()` turns a table, or arrays with keyword arguments, into one `ResolvedInputs`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from toho.estimator import TohoHarmonizer


@dataclass(frozen=True)
class ResolvedInputs:
    """The arguments of `fit()`, `transform()` and similar methods in one form. All parts share rows."""

    x: np.ndarray
    sites: np.ndarray | None  # labels of a model with one site column
    batches: dict[str, np.ndarray] | None  # labels per batch column of a multi-batch model
    covars: pd.DataFrame | np.ndarray | None
    nuisance: pd.DataFrame | np.ndarray | None
    subjects: np.ndarray | None
    slopes: np.ndarray | None
    feature_cols: list[str] | None  # None when `X` is an array


def is_nested_in(child_arr: np.ndarray, parent_arr: np.ndarray) -> bool:
    """Return True if every unique value in `child_arr` maps to exactly one value in `parent_arr`."""
    mapping: dict[str, str] = {}
    for c_val, p_val in zip(child_arr, parent_arr, strict=True):
        cs = str(c_val)
        ps = str(p_val)
        prev = mapping.get(cs)
        if prev is None:
            mapping[cs] = ps
        elif prev != ps:
            return False
    return True


def analyze_batch_topology(
    batch_dict: dict[str, np.ndarray],
) -> tuple[bool, list[list[str]]]:
    """Detect nested chains vs. crossed factors across batch columns in O(N * B^2).

    Returns
    -------
    tuple[bool, list[list[str]]]
        `(is_purely_nested, chains)` where each chain is ordered coarsest -> finest
        (strictly increasing cardinality). If `is_purely_nested` is True, `len(chains) == 1`
        and every column belongs to a single nested hierarchy (e.g., `["vendor", "site_id"]`).
    """
    cols = list(batch_dict.keys())
    n_uniq = {c: int(len(np.unique(batch_dict[c]))) for c in cols}
    ordered = sorted(cols, key=lambda c: (n_uniq[c], cols.index(c)))

    # Purely nested check along cardinality-sorted order
    if all(is_nested_in(batch_dict[ordered[i + 1]], batch_dict[ordered[i]]) for i in range(len(ordered) - 1)):
        # Drop exact 1-to-1 alias parents with identical cardinality (keep finest label)
        dedup: list[str] = []
        for c in ordered:
            if dedup and n_uniq[c] == n_uniq[dedup[-1]] and is_nested_in(batch_dict[dedup[-1]], batch_dict[c]):
                dedup[-1] = c
            else:
                dedup.append(c)
        return (True, [dedup])

    # Partially nested / crossed: group any strictly nested parent -> child pairs into chains
    # For each column c, find its finest strict parent p (largest n_uniq[p] < n_uniq[c] with c nested in p)
    direct_parent: dict[str, str | None] = {}
    children_of: dict[str, list[str]] = {c: [] for c in ordered}
    for idx, c in enumerate(ordered):
        best_p: str | None = None
        for p in reversed(ordered[:idx]):
            if n_uniq[p] < n_uniq[c] and is_nested_in(batch_dict[c], batch_dict[p]):
                best_p = p
                break
        direct_parent[c] = best_p
        if best_p is not None:
            children_of[best_p].append(c)

    # Leaves are columns with no children; each leaf traces its unique chain up to its root
    leaves = [c for c in ordered if not children_of[c]]
    chains: list[list[str]] = []
    for leaf in leaves:
        chain = [leaf]
        cur = direct_parent[leaf]
        while cur is not None:
            chain.append(cur)
            cur = direct_parent[cur]
        chain.reverse()
        chains.append(chain)
    return (False, chains)


def normalize_site_col(
    site_col: str | Sequence[str] | None,
) -> tuple[str | None, list[str] | None]:
    """Normalize `site_col` into `(single_site_col, multi_batch_cols)`.

    Returns:
      - `(None, None)` for site-ID-free mode (`site_col=None`).
      - `(col, None)` for single-batch mode (`str` or length-1 sequence).
      - `(None, cols)` for multi-batch sequential mode (sequence of >= 2 unique column names).
    """
    if site_col is None:
        return (None, None)
    if isinstance(site_col, str):
        return (site_col, None)
    if isinstance(site_col, Sequence):
        cols = list(dict.fromkeys(str(c) for c in site_col))
        if len(cols) == 0:
            raise ValueError(
                "site_col sequence must not be empty; pass site_col=None for site-ID-free mode."
            )
        if len(cols) == 1:
            return (cols[0], None)
        return (None, cols)
    raise TypeError(
        f"site_col must be a str, a sequence of str, or None; got {type(site_col)!r}."
    )


def coerce_id_array(
    values: pd.Series | Sequence[Any] | np.ndarray,
    name: str,
) -> np.ndarray:
    """Validate that an identifier column/array has no missing values and return a string ndarray."""
    if isinstance(values, pd.Series):
        if bool(values.isna().any()):
            raise ValueError(f"{name} contains missing (NaN/None) values.")
        return values.astype(str).to_numpy()
    arr_obj = np.asarray(values, dtype=object)
    if bool(np.any(pd.isna(arr_obj))):
        raise ValueError(f"{name} contains missing (NaN/None) values.")
    return arr_obj.astype(str)


def _same_information(target: np.ndarray, column: np.ndarray) -> bool:
    """Return True if `target` equals `column`, apart from a relabeling or a linear rescaling."""
    known = ~(pd.isna(target) | pd.isna(column))
    a, b = target[known], column[known]
    codes_a, levels_a = pd.factorize(a)
    codes_b, _ = pd.factorize(b)
    if len(a) < 3 or len(levels_a) < 2:
        return False
    # Codes follow the order of appearance, so they are equal exactly if the values map one to one.
    # That is always so when no value repeats, and then it says nothing.
    if len(levels_a) <= len(a) / 2 and np.array_equal(codes_a, codes_b):
        return True
    try:
        a_num, b_num = a.astype(np.float64), b.astype(np.float64)
    except (TypeError, ValueError):
        return False
    if np.ptp(b_num) == 0.0 or not (np.all(np.isfinite(a_num)) and np.all(np.isfinite(b_num))):
        return False
    return bool(abs(np.corrcoef(a_num, b_num)[0, 1]) > 1.0 - 1e-10)


def _named_columns(
    values: pd.DataFrame | np.ndarray | None, listed: Sequence[str], array_name: str, n_rows: int
) -> dict[str, np.ndarray]:
    """Return the listed columns of a table, or every column of an array."""
    if values is None:
        return {}
    if isinstance(values, pd.DataFrame):
        return {c: np.asarray(values[c]) for c in dict.fromkeys(listed) if c in values.columns}
    arr = np.asarray(values).reshape(n_rows, -1)
    return {f"{array_name}[:, {j}]": arr[:, j] for j in range(arr.shape[1])}


def check_target(y: Any, model: TohoHarmonizer, inputs: ResolvedInputs) -> None:
    """Raise if the prediction target `y` is also a protected covariate or a nuisance column."""
    n_rows = len(inputs.x)
    targets: Any = y if sparse.issparse(y) else np.asarray(y)
    if targets.ndim == 0 or targets.shape[0] != n_rows:
        raise ValueError(f"y must have one value per row of X ({n_rows}); got shape {targets.shape}.")
    protected = _named_columns(
        inputs.covars, [*(model.covar_cols or []), *(model.spline_cols or [])], "covars", n_rows
    )
    nuisance = _named_columns(
        inputs.nuisance, [*(model.nuisance_cols or []), *(model.nuisance_spline_cols or [])], "nuisance", n_rows
    )
    columns = {**protected, **nuisance}
    if sparse.issparse(targets):
        matrix: Any = targets
        by_column = matrix.reshape((n_rows, -1)).tocsc()  # one dense column at a time
        per_target = (by_column[:, [j]].toarray().ravel() for j in range(by_column.shape[1]))
    else:
        per_target = iter(targets.reshape(n_rows, -1).T)
    matches = {name for t in per_target for name, col in columns.items() if _same_information(t, col)}
    for role, action, group in (
        ("protected covariate", "restores covariate", protected),
        ("nuisance column", "removes nuisance", nuisance),
    ):
        found = [name for name in group if name in matches]
        if found:
            raise ValueError(
                f"The prediction target y is also a {role}: {found}. transform() {action} effects that "
                f"it computes from the values of each row, so every harmonized row would contain a "
                f"function of its own label. Move these columns to fit_only_covar_cols."
            )


def check_column_roles(model: TohoHarmonizer) -> None:
    """Raise if a column is listed in two roles that exclude each other."""
    bio_cols = set(model.covar_cols or []) | set(model.spline_cols or [])
    nuis_cols = set(model.nuisance_cols or []) | set(model.nuisance_spline_cols or [])
    overlap = sorted(bio_cols & nuis_cols)
    if overlap:
        raise ValueError(
            f"Columns cannot appear in both protected covariates (covar_cols/spline_cols) "
            f"and nuisance_cols/nuisance_spline_cols: {overlap}."
        )
    overlap = sorted((bio_cols | nuis_cols) & set(model.fit_only_covar_cols or []))
    if overlap:
        raise ValueError(
            f"Columns in fit_only_covar_cols cannot also be in covar_cols, spline_cols, nuisance_cols "
            f"or nuisance_spline_cols: {overlap}."
        )


def _labels(values: Any, name: str, n_rows: int) -> np.ndarray:
    """Return an identifier array, and check its length."""
    arr = coerce_id_array(values, name)
    if len(arr) != n_rows:
        raise ValueError(f"Length of {name} ({len(arr)}) does not match X rows ({n_rows}).")
    return arr


def _batch_labels(sites: Mapping[str, Any], n_rows: int) -> dict[str, np.ndarray]:
    return {str(col): _labels(values, f"sites[{col!r}]", n_rows) for col, values in sites.items()}


def _slopes(values: Any, n_rows: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if len(arr) != n_rows:
        raise ValueError(f"Length of random_slopes ({len(arr)}) does not match X rows ({n_rows}).")
    return arr


def resolve_inputs(
    model: TohoHarmonizer,
    X: pd.DataFrame | np.ndarray,
    *,
    sites: Sequence[Any] | np.ndarray | Mapping[str, Sequence[Any] | np.ndarray] | None,
    covars: pd.DataFrame | np.ndarray | None,
    nuisance: pd.DataFrame | np.ndarray | None,
    subjects: Sequence[Any] | np.ndarray | None,
    random_slopes: Sequence[Any] | np.ndarray | None,
    is_fit: bool,
) -> ResolvedInputs:
    """Collect labels, covariates and features. Explicit arguments replace the columns of a table."""
    check_column_roles(model)
    if isinstance(X, pd.DataFrame):
        return _resolve_table(model, X, sites, covars, nuisance, subjects, random_slopes, is_fit)
    return _resolve_array(model, X, sites, covars, nuisance, subjects, random_slopes)


def _resolve_table(
    model: TohoHarmonizer,
    X: pd.DataFrame,
    sites: Any,
    covars: pd.DataFrame | np.ndarray | None,
    nuisance: pd.DataFrame | np.ndarray | None,
    subjects: Any,
    random_slopes: Any,
    is_fit: bool,
) -> ResolvedInputs:
    single_site_col, multi_batch_cols = normalize_site_col(model.site_col)
    selected = model.feature_cols if is_fit else model.feature_cols_
    if selected is None:
        raise ValueError(
            "feature_cols is required when X is a DataFrame. Every listed column is "
            "changed, so the features are not guessed from the numeric columns."
        )
    fcols = list(selected)
    missing = [c for c in fcols if c not in X.columns]
    if missing:
        raise ValueError(f"Missing feature_cols in DataFrame: {missing}")
    x_arr = X[fcols].to_numpy(dtype=np.float64)
    n_rows = x_arr.shape[0]

    s_arr: np.ndarray | None = None
    batch_dict: dict[str, np.ndarray] | None = None
    if isinstance(sites, Mapping):
        batch_dict = _batch_labels(sites, n_rows)
    elif sites is not None:
        s_arr = _labels(sites, "sites", n_rows)
    elif multi_batch_cols is not None:
        batch_dict = {}
        for bcol in multi_batch_cols:
            if bcol not in X.columns:
                raise ValueError(f"site_col batch column {bcol!r} not found in DataFrame.")
            batch_dict[bcol] = coerce_id_array(X[bcol], f"site_col={bcol!r}")
    elif single_site_col is not None:
        if single_site_col not in X.columns:
            raise ValueError(f"site_col={single_site_col!r} not found in DataFrame.")
        s_arr = coerce_id_array(X[single_site_col], f"site_col={single_site_col!r}")

    subj_arr: np.ndarray | None = None
    if subjects is not None:
        subj_arr = _labels(subjects, "subjects", n_rows)
    elif model.subject_col is not None:
        if model.subject_col in X.columns:
            subj_arr = coerce_id_array(X[model.subject_col], f"subject_col={model.subject_col!r}")
        elif is_fit:
            raise ValueError(f"subject_col={model.subject_col!r} not found in DataFrame.")

    slope_arr: np.ndarray | None = None
    if random_slopes is not None:
        slope_arr = _slopes(random_slopes, n_rows)
    elif model.random_slope_col is not None:
        if model.random_slope_col in X.columns:
            slope_arr = X[model.random_slope_col].to_numpy(dtype=np.float64).ravel()
        elif is_fit:
            raise ValueError(f"random_slope_col={model.random_slope_col!r} not found in DataFrame.")
    if slope_arr is not None and not np.all(np.isfinite(slope_arr)):
        raise ValueError("random_slope_col / random_slopes contains NaN or Inf values.")

    if nuisance is None and (model.nuisance_cols or model.nuisance_spline_cols):
        nuisance = X
    return ResolvedInputs(
        x=x_arr,
        sites=s_arr,
        batches=batch_dict,
        covars=covars if covars is not None else X,
        nuisance=nuisance,
        subjects=subj_arr,
        slopes=slope_arr,
        feature_cols=fcols,
    )


def _resolve_array(
    model: TohoHarmonizer,
    X: np.ndarray,
    sites: Any,
    covars: pd.DataFrame | np.ndarray | None,
    nuisance: pd.DataFrame | np.ndarray | None,
    subjects: Any,
    random_slopes: Any,
) -> ResolvedInputs:
    single_site_col, multi_batch_cols = normalize_site_col(model.site_col)
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature array; got shape {x_arr.shape}.")
    n_rows = x_arr.shape[0]

    s_arr: np.ndarray | None = None
    batch_dict: dict[str, np.ndarray] | None = None
    if isinstance(sites, Mapping):
        batch_dict = _batch_labels(sites, n_rows)
    elif sites is not None:
        sites_obj = np.asarray(sites, dtype=object)
        if sites_obj.ndim == 2:
            n_cols = sites_obj.shape[1]
            if sites_obj.shape[0] != n_rows:
                raise ValueError(f"Rows of 2D sites ({sites_obj.shape[0]}) do not match X rows ({n_rows}).")
            if multi_batch_cols is not None and len(multi_batch_cols) == n_cols:
                bnames = multi_batch_cols
            else:
                bnames = [f"batch_{j}" for j in range(n_cols)]
            batch_dict = {
                name: coerce_id_array(sites_obj[:, j], f"sites[:, {j}]") for j, name in enumerate(bnames)
            }
        else:
            s_arr = _labels(sites, "sites", n_rows)
    elif single_site_col is not None or multi_batch_cols is not None:
        raise ValueError(
            "`sites` must be provided when passing a NumPy array to TohoHarmonizer "
            "(or set site_col=None with nuisance=... for site-ID-free mode)."
        )

    subj_arr = _labels(subjects, "subjects", n_rows) if subjects is not None else None
    slope_arr = _slopes(random_slopes, n_rows) if random_slopes is not None else None
    if slope_arr is not None and not np.all(np.isfinite(slope_arr)):
        raise ValueError("random_slopes contains NaN or Inf values.")
    return ResolvedInputs(
        x=x_arr,
        sites=s_arr,
        batches=batch_dict,
        covars=covars,
        nuisance=nuisance,
        subjects=subj_arr,
        slopes=slope_arr,
        feature_cols=None,
    )
