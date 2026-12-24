"""Compare the output of two revisions of `toho`, to show that a refactor changes nothing.

`record` fits one model per mode and writes arrays, messages, metadata and saved models. A message
includes the name of the file to which a warning points. `check`
repeats this with the current code, then compares. It also loads the recorded models. Put the
output directory outside the repository, because result files are not committed.

    git worktree add /tmp/toho_old <revision>
    PYTHONPATH=/tmp/toho_old/src python -m benchmarks.compare_revisions record /tmp/toho_ref
    python -m benchmarks.compare_revisions check /tmp/toho_ref
    git worktree remove /tmp/toho_old
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import toho
from toho import TohoHarmonizer
from toho.federated import extract_site_harmonizer, fit_federated

TOLERANCE = 1e-12
FEATURES = [f"f{j}" for j in range(5)]
NEW_SITE = "S_new"


def make_table(seed: int = 11, *, positive: bool = False) -> pd.DataFrame:
    """Simulate visits with nested (vendor) and crossed (coil) batches, image quality and skew."""
    rng = np.random.default_rng(seed)
    n = 360
    site_idx = rng.integers(0, 6, size=n)
    coil_idx = rng.integers(0, 3, size=n)
    subj_idx = rng.integers(0, 90, size=n)
    age = rng.uniform(20, 80, size=n)
    sex = rng.integers(0, 2, size=n)
    visit = rng.uniform(0, 3, size=n)
    iqm = rng.normal(0.3 * site_idx, 1.0)
    mix = np.eye(5) + 0.3 * rng.normal(size=(6, 5, 5))
    noise = rng.gamma(2.0, 1.0, size=(n, 5)) - 2.0
    x = np.einsum("nij,nj->ni", mix[site_idx], noise) * np.exp(0.01 * (age - 50.0))[:, None]
    x += rng.normal(0, 1.5, size=(6, 5))[site_idx] + rng.normal(0, 1.0, size=(3, 5))[coil_idx]
    x *= np.array([1.0, 1.6, 0.7])[coil_idx][:, None]
    x += np.outer(age - 50.0, rng.normal(0, 0.05, size=5)) + np.outer(sex, rng.normal(0, 0.5, size=5))
    x += rng.normal(0, 1.0, size=(90, 5))[subj_idx] + 0.4 * iqm[:, None]
    x += rng.normal(0, 0.3, size=(90, 5))[subj_idx] * visit[:, None]
    if positive:
        x = np.exp(0.2 * x)
    df = pd.DataFrame(x, columns=FEATURES)
    df["site_id"] = [f"S{i}" for i in site_idx]
    df["vendor"] = [f"V{i // 2}" for i in site_idx]
    df["coil"] = [f"C{i}" for i in coil_idx]
    df["subject_id"] = [f"P{i}" for i in subj_idx]
    df["age"], df["visit"], df["iqm"] = age, visit, iqm
    df["sex"] = np.where(sex == 1, "F", "M")
    df["software"] = np.where(rng.uniform(size=n) < 0.5, "v1", "v2")
    # A diagnosis that depends on the site and changes the features
    dx = rng.uniform(size=n) < 0.2 + 0.1 * site_idx
    df.loc[dx, FEATURES] *= 1.1
    df["dx"] = np.where(dx, "case", "control")
    return df


def training_table(mode: str) -> pd.DataFrame:
    """Return the training rows of `mode`. Two sites of the `small_sites` modes have few rows."""
    table = make_table(positive=mode.startswith("domain"))
    if mode.startswith("small_sites"):
        rank = table.groupby("site_id").cumcount()
        limit = table["site_id"].map({"S4": 9, "S5": 4}).fillna(len(table))
        table = table[rank < limit].reset_index(drop=True)
    return table


BIO: dict[str, Any] = {"covar_cols": ["age", "sex"]}
LONG: dict[str, Any] = {**BIO, "subject_col": "subject_id"}
NUIS: dict[str, Any] = {"nuisance_cols": ["iqm", "software"]}
DX: dict[str, Any] = {"fit_only_covar_cols": ["dx"]}
CROSSED = ["site_id", "coil"]
NESTED = ["vendor", "site_id"]
ALL_BATCHES = ["vendor", "site_id", "coil"]
SKIP_ALL: dict[str, Any] = {"batch_min_eta2": 0.99, "batch_min_cov_relevance": 1.0}
EVERYTHING: dict[str, Any] = {
    **LONG,
    **NUIS,
    "random_slope_col": "visit",
    "heteroscedastic": True,
    "quantile_pre": True,
}

# Values that differ from the constructor defaults, so that a parameter lost on the way is visible
TUNED: dict[str, Any] = {
    "spline_cols": ["age"],
    "covar_cols": ["sex"],
    "nuisance_spline_cols": ["iqm"],
    "nuisance_ridge_alpha": 3.0,
    "orthogonalize_nuisance": False,
    "nuisance_clip_quantiles": (0.05, 0.9),
    "quantile_pre": "auto",
    "quantile_auto_min_n": 12,
    "quantile_auto_min_skew": 0.01,
    "n_quantiles": 41,
    "quantile_shrinkage_n0": 7.0,
    "cov_shrinkage": "lw",
    "n_knots": 5,
    "ridge_alpha": 2.0,
    "barycenter_iter": 3,
    "heteroscedastic": True,
    "scale_ridge_alpha": 4.0,
    "scale_log_clip": 0.3,
    "robust": True,
    "robust_huber_k": 1.1,
}

MODES: dict[str, dict[str, Any]] = {
    "single": BIO,
    "single_no_covariates": {},
    "single_reference": {**BIO, "reference_site": "S1"},
    "single_tuned": TUNED,
    "hierarchical": {**BIO, "site_col": NESTED},
    "hierarchical_everything": {**EVERYTHING, "site_col": NESTED},
    "crossed": {**BIO, "site_col": CROSSED},
    "crossed_chain": {**BIO, "site_col": ALL_BATCHES},
    "crossed_everything": {**EVERYTHING, "site_col": ALL_BATCHES},
    "crossed_tuned": {**TUNED, "site_col": ALL_BATCHES},
    "crossed_cv_groups": {**BIO, **NUIS, "site_col": CROSSED, "nuisance_cv_groups": "vendor"},
    "crossed_all_skipped": {**BIO, **NUIS, **SKIP_ALL, "site_col": CROSSED},
    "crossed_all_skipped_tuned": {**TUNED, **SKIP_ALL, "site_col": CROSSED},
    "sequential": {**BIO, "site_col": CROSSED, "multibatch_strategy": "sequential"},
    "sequential_reference": {**BIO, "site_col": CROSSED, "reference_site": {"site_id": "S2"}},
    "sequential_given": {**BIO, **NUIS, "site_col": ALL_BATCHES, "batch_order": "given"},
    "sequential_everything": {**EVERYTHING, "site_col": CROSSED, "multibatch_strategy": "sequential"},
    "sequential_tuned": {**TUNED, "site_col": CROSSED, "multibatch_strategy": "sequential"},
    "sequential_all_skipped": {
        **LONG, **NUIS, **SKIP_ALL, "site_col": CROSSED, "multibatch_strategy": "sequential",
    },
    "longitudinal_blup": LONG,
    "longitudinal_reml": {**LONG, "lme_solver": "reml"},
    "longitudinal_slopes": {**LONG, "random_slope_col": "visit"},
    "longitudinal_slopes_reml": {**LONG, "random_slope_col": "visit", "lme_solver": "reml"},
    "nuisance": {**BIO, **NUIS},
    "site_free": {**BIO, **NUIS, "site_col": None},
    "site_free_longitudinal": {**LONG, **NUIS, "site_col": None},
    "site_free_tuned": {**TUNED, "site_col": None},
    "heteroscedastic": {**BIO, "heteroscedastic": True},
    "quantile": {**BIO, "quantile_pre": True},
    "everything": EVERYTHING,
    "domain": {**BIO, "domain_mode": "auto"},
    "domain_crossed": {**BIO, "domain_mode": "auto", "site_col": CROSSED},
    "fit_only": {**BIO, **DX},
    "fit_only_hierarchical": {**BIO, **DX, "site_col": NESTED, "heteroscedastic": True},
    "fit_only_crossed": {**BIO, **DX, **NUIS, "site_col": CROSSED},
    "fit_only_longitudinal": {**LONG, **DX, **NUIS},
    "fit_only_site_free": {**BIO, **DX, **NUIS, "site_col": None},
    "small_sites": BIO,
    "small_sites_reference": {**BIO, "reference_site": "S5"},
    "small_sites_everything": EVERYTHING,
    "small_sites_auto_quantile": {**BIO, "quantile_auto_min_skew": 0.0},
    "small_sites_hierarchical": {**BIO, "site_col": NESTED},
    "small_sites_crossed": {**BIO, "site_col": CROSSED},
    "small_sites_sequential": {**BIO, "site_col": CROSSED, "multibatch_strategy": "sequential"},
    "federated": BIO,
    "federated_quantile": {**BIO, "quantile_pre": True},
}  # fmt: skip


def _capture(fn: Callable[[], Any], messages: list[str]) -> Any:
    """Call `fn`, record its warnings and any error, and return its result (None after an error)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = fn()
        except Exception as exc:  # the message is part of the comparison
            out = None
            messages.append(f"raised {type(exc).__name__}: {exc}")
    # The file shows whether the warning points to the caller or into the package
    messages.extend(f"{w.category.__name__} at {Path(w.filename).name}: {w.message}" for w in caught)
    return out


def _apply(model: TohoHarmonizer, mode: str) -> tuple[dict[str, np.ndarray], list[str]]:
    """Run every public row operation of a fitted model on seen, unseen and incomplete tables."""
    arrays: dict[str, np.ndarray] = {}
    messages: list[str] = []
    train = training_table(mode)
    other = make_table(seed=12, positive=mode.startswith("domain"))
    other.loc[:40, ["site_id", "vendor", "coil", "software"]] = [NEW_SITE, "V0", "C0", "v9"]
    tables = {"train": train, "other": other, "no_subject": other.drop(columns="subject_id")}

    def run(label: str, fitted: TohoHarmonizer) -> None:
        for name, table in tables.items():
            for method in ("transform", "inverse_transform"):
                out = _capture(lambda m=method, t=table: getattr(fitted, m)(t), messages)
                if out is not None:
                    arrays[f"{label}__{name}__{method}"] = np.asarray(out[FEATURES], dtype=np.float64)

    run("fitted", model)
    calibration = other.iloc[:41]
    for col in (None, "site_id", "coil"):
        adapted = _capture(
            lambda c=col: model.adapt_unseen_site(calibration, batch_col=c), messages
        )
        if adapted is not None:
            run(f"adapted_{col}", adapted)
    named = _capture(
        lambda: model.adapt_unseen_site(calibration, site_name="named", batch_col="coil"), messages
    )
    if named is not None:
        run("named", named)
    # New rows of known sites. Each site has enough rows for the quantile stage.
    again = other[other["site_id"].isin(["S1", "S2"])]
    for col in (None, "site_id", "coil"):
        replaced = _capture(
            lambda c=col: model.adapt_unseen_site(again, batch_col=c, overwrite=True), messages
        )
        if replaced is not None:
            run(f"replaced_{col}", replaced)
    export = _capture(lambda: extract_site_harmonizer(model, "S1"), messages)
    if export is not None:
        run("export", export)
    return (arrays, messages)


def _fit(mode: str, messages: list[str]) -> TohoHarmonizer:
    table = training_table(mode)
    params = MODES[mode]
    if mode.startswith("federated"):
        sites = {str(s): t for s, t in table.groupby("site_id")}
        fitted = _capture(lambda: fit_federated(sites, feature_cols=FEATURES, **params)[0], messages)
    else:
        fitted = _capture(lambda: TohoHarmonizer(feature_cols=FEATURES, **params).fit(table), messages)
    if fitted is None:
        raise RuntimeError(f"{mode}: fit failed: {messages[-1]}")
    assert isinstance(fitted, TohoHarmonizer)
    return fitted


def _max_diff(old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> float:
    """Return the largest absolute difference, or infinity when keys, shapes or non-finite values differ."""
    if old.keys() != new.keys():
        return float("inf")
    worst = 0.0
    for key, a in old.items():
        b = new[key]
        finite = np.isfinite(a)
        if a.shape != b.shape or not np.array_equal(finite, np.isfinite(b)):
            return float("inf")
        if not np.array_equal(a[~finite], b[~finite], equal_nan=True):
            return float("inf")
        worst = max(worst, float(np.max(np.abs(a[finite] - b[finite]), initial=0.0)))
    return worst


def _diff_paths(old: Any, new: Any, path: str = "") -> list[str]:
    """List the paths at which two JSON values differ. Numbers may differ by the tolerance."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = [f"{path}: keys or key order"] if list(old) != list(new) else []
        return out + [p for k in old if k in new for p in _diff_paths(old[k], new[k], f"{path}/{k}")]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [p for i, (a, b) in enumerate(zip(old, new, strict=True)) for p in _diff_paths(a, b, f"{path}/{i}")]
    if type(old) is float and type(new) is float:
        return [] if abs(old - new) <= TOLERANCE else [f"{path}: {old} != {new}"]
    return [] if type(old) is type(new) and old == new else [f"{path}: {old!r} != {new!r}"]


def _has_subjects(mode: str) -> bool:
    return MODES[mode].get("subject_col") is not None


def _read_file(path: Path) -> tuple[Any, dict[str, np.ndarray]]:
    """Return the metadata and the arrays of a `.toho` file."""
    with np.load(path) as data:
        arrays = dict(data)
    return (json.loads(arrays.pop("__toho_meta_json__").tobytes()), arrays)


def _load_and_apply(path: Path, mode: str) -> tuple[dict[str, np.ndarray], list[str]]:
    """Load a saved model and run it. The messages include those of the loading."""
    messages: list[str] = []
    model = _capture(lambda: TohoHarmonizer.load(path), messages)
    if model is None:
        return ({}, messages)
    arrays, applied = _apply(model, mode)
    return (arrays, messages + applied)


def record(out: Path) -> None:
    """Write the reference files of every mode to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        messages: list[str] = []
        model = _fit(mode, messages)
        # Revisions without this option always write the subjects
        options = {"include_subjects": True} if "include_subjects" in inspect.signature(model.save).parameters else {}
        model.save(out / f"{mode}.toho", **options)
        model.save(out / f"{mode}.joblib", **options)
        if _has_subjects(mode):
            model.save(out / f"{mode}.anonymous.toho")
            anonymous, loaded = _load_and_apply(out / f"{mode}.anonymous.toho", mode)
            np.savez(out / f"{mode}.anonymous.npz", **anonymous)  # type: ignore[arg-type]
            (out / f"{mode}.anonymous.json").write_text(json.dumps(loaded))
        arrays, applied = _apply(model, mode)
        np.savez(out / f"{mode}.npz", **arrays)  # type: ignore[arg-type]
        info = {"messages": messages + applied, "applied": applied}
        (out / f"{mode}.json").write_text(json.dumps(info))
        print(f"{mode}: {len(arrays)} arrays, {len(messages) + len(applied)} messages")


def check(ref: Path) -> int:
    """Compare the current code with the reference files. Return the number of modes that differ.

    Differences in saved metadata are listed but not counted, because they can be intended.
    """
    n_bad = n_meta = 0
    for mode in MODES:
        info = json.loads((ref / f"{mode}.json").read_text())
        with np.load(ref / f"{mode}.npz") as data:
            old = dict(data)
        messages: list[str] = []
        model = _fit(mode, messages)
        arrays, applied = _apply(model, mode)
        old_meta, old_state = _read_file(ref / f"{mode}.toho")
        with tempfile.TemporaryDirectory() as tmp:
            meta, state = _read_file(model.save(Path(tmp) / "new.toho", include_subjects=True))
        diffs = {"refit": _max_diff(old, arrays), "state": _max_diff(old_state, state)}
        meta_diffs = _diff_paths(old_meta, meta)
        problems: list[str] = []
        if messages + applied != info["messages"]:
            problems.append("messages differ after refit")
        for suffix in ("toho", "joblib"):
            loaded, loaded_applied = _load_and_apply(ref / f"{mode}.{suffix}", mode)
            diffs[suffix] = _max_diff(old, loaded)
            if loaded_applied != info["applied"]:
                problems.append(f"messages differ after loading .{suffix}")
        if _has_subjects(mode):
            with np.load(ref / f"{mode}.anonymous.npz") as data:
                old_anonymous = dict(data)
            loaded, loaded_applied = _load_and_apply(ref / f"{mode}.anonymous.toho", mode)
            diffs["anonymous"] = _max_diff(old_anonymous, loaded)
            if loaded_applied != json.loads((ref / f"{mode}.anonymous.json").read_text()):
                problems.append("messages differ after loading the file without subjects")
        bad = bool(problems) or max(diffs.values()) > TOLERANCE
        n_bad += bad
        n_meta += bool(meta_diffs)
        print(f"{'DIFF' if bad else 'ok  '} {mode}: " + ", ".join(f"{k}={v:.1e}" for k, v in diffs.items()))
        for problem in problems:
            print(f"       {problem}")
        for path in meta_diffs:
            print(f"       metadata {path}")
    print(f"{len(MODES) - n_bad} of {len(MODES)} modes give the same output and messages")
    print(f"{n_meta} modes save different metadata")
    return n_bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["record", "check"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(f"toho from {Path(toho.__file__).parent}")
    if args.command == "record":
        record(args.directory)
        return 0
    return 1 if check(args.directory) else 0


if __name__ == "__main__":
    sys.exit(main())
