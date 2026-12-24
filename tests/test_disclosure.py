"""What federated statistics, saved models and site exports reveal about people and other sites."""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from toho import (
    TohoHarmonizer,
    compute_site_quantile_stats,
    compute_site_round1_stats,
    compute_site_schema_stats,
    extract_site_harmonizer,
    fit_federated,
)
from toho.cli import main
from toho.estimator import TohoRegimeWarning
from toho.federated import (
    SiteQuantileStats,
    SiteRound1Stats,
    SiteSchemaStats,
    _quantile_probs,
    _round_outward,
)
from toho.serialization import model_from_state, model_to_state

FEATURES = [f"f{j}" for j in range(4)]
SITES = {"Hosp_A": "GE", "Hosp_B": "GE", "Hosp_C": "Philips", "Hosp_D": "Siemens"}


def _site(n: int = 40, seed: int = 0, **columns: Any) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(size=(n, 4)), columns=FEATURES)
    return table.assign(age=rng.uniform(20.0, 60.0, size=n), sex=np.tile(["F", "M"], n)[:n], **columns)


def _count_payloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each payload that is serialized."""
    sent: list[str] = []
    for cls in (SiteSchemaStats, SiteRound1Stats, SiteQuantileStats):
        original: Callable[[Any], bytes] = cls.to_bytes

        def record(self: Any, _original: Callable[[Any], bytes] = original) -> bytes:
            sent.append(type(self).__name__)
            return _original(self)

        monkeypatch.setattr(cls, "to_bytes", record)
    return sent


# --- Rare categories and other small cells ---


def test_a_rare_category_exposes_a_row_and_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _site(dx=["Rare"] + ["PT"] * 19 + ["HC"] * 20)
    x = table[FEATURES].to_numpy()
    design = pd.get_dummies(table["dx"])[["PT", "Rare"]].to_numpy(dtype=float)  # HC is the reference
    stats = compute_site_round1_stats("A", x, design, min_cell_n=0)
    assert stats.ctx_centered is not None and stats.mean_c is not None
    recovered = (stats.ctx_centered + np.outer(stats.mean_c, stats.sum_x))[1]
    np.testing.assert_allclose(recovered, x[0])  # the attack works without the limit

    with pytest.raises(ValueError, match=r"'dx' singles out 1 row"):
        compute_site_round1_stats("A", x, design, sources=["dx", "dx"])
    sent = _count_payloads(monkeypatch)
    with pytest.raises(ValueError, match=r"category 'Rare' of covariate 'dx' singles out 1 row"):
        fit_federated({"A": table}, feature_cols=FEATURES, covar_cols=["dx"])
    assert sent == []


@pytest.mark.parametrize("n_rare", [1, 4])
def test_rare_reference_category_is_refused(n_rare: int) -> None:
    # The first category in sorted order has no design column of its own
    table = _site(dx=["AA"] * n_rare + ["PT"] * (40 - n_rare))
    with pytest.raises(ValueError, match=r"category 'AA'"):
        compute_site_schema_stats("A", table, feature_cols=FEATURES, covar_cols=["dx"])
    design = np.column_stack([np.repeat([0.0, 1.0, 0.0], [n_rare, 20, 20 - n_rare]), np.zeros(40)])
    design[n_rare + 20 :, 1] = 1.0
    with pytest.raises(ValueError, match="singles out"):
        compute_site_round1_stats("A", table[FEATURES].to_numpy(), design, sources=["dx", "dx"])


@pytest.mark.parametrize("n_rare", [5, 40])
def test_category_at_the_limit_is_accepted(n_rare: int) -> None:
    table = _site(dx=["AA"] * n_rare + ["PT"] * (40 - n_rare))
    stats = compute_site_schema_stats("A", table, feature_cols=FEATURES, covar_cols=["dx"])
    assert stats.cat_values["dx"][0] == "AA"


@pytest.mark.parametrize("values", [[1.0] + [0.0] * 39, [7.0, 3.0, 2.0] + [0.0] * 37, [1e6 + 1] + [1e6] * 39])
def test_numeric_column_that_singles_out_rows_is_refused(values: list[float]) -> None:
    table = _site(score=values)
    with pytest.raises(ValueError, match="'score' singles out"):
        fit_federated({"A": table}, feature_cols=FEATURES, covar_cols=["score"])
    fit_federated({"A": table}, feature_cols=FEATURES, covar_cols=["score"], min_cell_n=0)


def test_spline_segment_with_one_person_is_refused() -> None:
    tables = {"A": _site(seed=1), "B": _site(seed=2)}
    tables["A"].loc[0, "age"] = 95.0
    kwargs: dict[str, Any] = {"feature_cols": FEATURES, "covar_cols": ["age"]}
    with pytest.raises(ValueError, match="site 'A': covariate 'age' singles out 1 row"):
        fit_federated(tables, spline_cols=["age"], **kwargs)
    # The remedy in the message works
    fit_federated(tables, **kwargs)
    # Bounds with one person outside do not help, because the spline continues linearly to that person
    with pytest.raises(ValueError, match="covariate 'age' singles out 1 row"):
        fit_federated(tables, spline_cols=["age"], spline_bounds={"age": (20.0, 60.0)}, **kwargs)


def test_bounds_with_several_people_outside_are_a_remedy() -> None:
    table = _site(n=100).assign(age=np.random.default_rng(0).normal(45.0, 15.0, size=100))
    table.loc[0, "age"] = 95.0
    kwargs: dict[str, Any] = {"feature_cols": FEATURES, "covar_cols": ["age"], "spline_cols": ["age"]}
    with pytest.raises(ValueError, match="covariate 'age' singles out"):
        fit_federated({"A": table}, **kwargs)
    fit_federated({"A": table}, spline_bounds={"age": (25.0, 65.0)}, **kwargs)


def test_person_who_dominates_a_column_is_refused() -> None:
    table = _site(n=60)
    x = table[FEATURES].to_numpy()
    score = table["age"].to_numpy().copy()
    score[0] = 999.0
    stats = compute_site_round1_stats("A", x, score[:, None], min_cell_n=0)
    assert stats.ctx_centered is not None
    far = score[0] - score.mean()
    # The attack without the limit estimates the features of this person
    np.testing.assert_allclose(stats.ctx_centered[0] / far + x.mean(axis=0), x[0], atol=0.3)
    with pytest.raises(ValueError, match="singles out 1 row"):
        compute_site_round1_stats("A", x, score[:, None])


def test_common_value_of_a_very_small_site_is_refused() -> None:
    x = np.random.default_rng(7).normal(size=(7, 3))
    with pytest.raises(ValueError, match=r"singles out 4 row"):
        compute_site_round1_stats("A", x, np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]]).T)


def test_small_site_with_distinct_values_is_accepted() -> None:
    table = _site(n=6)
    compute_site_round1_stats("A", table[FEATURES].to_numpy(), table[["age"]].to_numpy())


# --- Quantiles ---


def _recovered_values(x: np.ndarray, stats: SiteQuantileStats) -> int:
    """Count the sorted values of one feature that follow from its quantiles."""
    n = len(x)
    position = stats.probs * (n - 1)
    low = np.minimum(position.astype(int), n - 2)
    weights = np.zeros((len(position), n))
    weights[np.arange(len(position)), low] = 1.0 - (position - low)
    weights[np.arange(len(position)), low + 1] = position - low
    guess = np.linalg.lstsq(weights, stats.knots[:, 0], rcond=None)[0]
    return int(np.sum(np.abs(guess - np.sort(x[:, 0])) < 1e-9))


def test_quantiles_do_not_give_the_values_of_a_small_site() -> None:
    x = np.random.default_rng(3).normal(size=(30, 2))
    assert _recovered_values(x, compute_site_quantile_stats("A", x, min_cell_n=0)) >= 28
    limited = compute_site_quantile_stats("A", x)
    assert len(limited.probs) == 5
    assert _recovered_values(x, limited) == 0
    assert np.min(np.abs(limited.knots[:, :, None] - x.T[None])) > 1e-4


@pytest.mark.parametrize("min_cell_n", [1, 3, 5, 10])
def test_enough_rows_lie_between_two_quantiles(min_cell_n: int) -> None:
    for n in [*range(5, 1200), 5000]:
        probs = _quantile_probs(n, 101, min_cell_n)
        if len(probs) == 0:
            assert n < 4 * min_cell_n
            continue
        edges = np.concatenate([[-1.0], probs * (n - 1), [float(n)]])
        ranks = np.arange(n)
        # A rank that coincides with a quantile counts for the interval on its left
        inside = [np.sum((ranks > a + 1e-9) & (ranks <= b + 1e-9)) for a, b in zip(edges, edges[1:], strict=False)]
        assert min(inside) >= min_cell_n, (n, inside)


def test_sites_too_small_for_quantiles_skip_the_stage() -> None:
    tables = {s: np.exp(_site(n, seed=n)[FEATURES]) for s, n in {"A": 80, "B": 60, "C": 15}.items()}
    with pytest.warns(TohoRegimeWarning, match=r"\['C'\] have too few rows to send quantiles"):
        fed, _ = fit_federated(tables, feature_cols=FEATURES, quantile_pre=True)
    assert fed.quantile_map_ is not None and fed.quantile_map_.skipped_sites_ == ["C"]
    out = fed.transform(tables["C"], sites=np.full(15, "C"))
    back = fed.inverse_transform(out, sites=np.full(15, "C"))
    np.testing.assert_allclose(back, tables["C"], atol=1e-9)
    with pytest.raises(ValueError, match="reference_site='C' sent no quantiles"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_federated(tables, feature_cols=FEATURES, quantile_pre=True, reference_site="C")


def test_auto_rule_leaves_the_stage_out_if_the_reference_sent_no_quantiles() -> None:
    tables = {s: _site(n, seed=n)[FEATURES] for s, n in {"A": 80, "B": 60, "C": 15}.items()}
    with pytest.warns(TohoRegimeWarning, match="The quantile stage is off"):
        fed, _ = fit_federated(tables, feature_cols=FEATURES, quantile_pre="auto", reference_site="C")
    assert not fed.quantile_active_


def test_one_site_with_quantiles_leaves_the_stage_out() -> None:
    tables = {s: _site(n, seed=n)[FEATURES] for s, n in {"A": 80, "B": 12, "C": 13, "D": 14}.items()}
    with pytest.warns(TohoRegimeWarning, match="The quantile stage is off"):
        fed, _ = fit_federated(tables, feature_cols=FEATURES, quantile_pre=True)
    assert not fed.quantile_active_ and fed.bw_map_ is not None
    assert fed.bw_map_.tau2_ is not None  # the shrinkage of the site means stays on


def test_no_site_with_quantiles_leaves_the_stage_out() -> None:
    tables = {s: _site(12, seed=i)[FEATURES] for i, s in enumerate("AB")}
    with pytest.warns(TohoRegimeWarning, match="too few rows to send quantiles"):
        fed, report = fit_federated(tables, feature_cols=FEATURES, quantile_pre=True)
    assert not fed.quantile_active_ and report.n_rounds == 2


@pytest.mark.parametrize("sizes", [[540, 520, 530, 12], [540, 12, 14, 16], [40, 30, 12, 9]])
@pytest.mark.parametrize("quantile_pre", ["auto", True, False])
def test_pooled_and_federated_use_the_same_quantile_rule(sizes: list[int], quantile_pre: Any) -> None:
    rng = np.random.default_rng(4)
    df = pd.concat(
        [
            pd.DataFrame(np.exp(0.6 * rng.normal(size=(n, 4)) + 0.3 * i), columns=FEATURES).assign(site_id=f"S{i}")
            for i, n in enumerate(sizes)
        ],
        ignore_index=True,
    )
    tables = {str(s): g for s, g in df.groupby("site_id")}
    kwargs: dict[str, Any] = {"feature_cols": FEATURES, "quantile_pre": quantile_pre}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pooled = TohoHarmonizer(robust=False, **kwargs).fit(df)
        fed, _ = fit_federated(tables, min_cell_n=0, **kwargs)
        limited, _ = fit_federated(tables, **kwargs)
    assert fed.quantile_active_ == pooled.quantile_active_
    # With the limits, the stage also needs two sites that can send quantiles
    one_sender = quantile_pre is True and sizes == [540, 12, 14, 16]
    assert limited.quantile_active_ == (pooled.quantile_active_ and not one_sender)
    assert fed.quantile_skew_excess_ == pytest.approx(pooled.quantile_skew_excess_, abs=1e-9)
    assert fed.fit_warnings_ == pooled.fit_warnings_
    np.testing.assert_allclose(fed.transform(df)[FEATURES], pooled.transform(df)[FEATURES], atol=1e-6)
    if quantile_pre == "auto" and sizes[1] > 500:
        # The large sites send all quantiles, and the rule skips the small one
        np.testing.assert_allclose(limited.transform(df)[FEATURES], pooled.transform(df)[FEATURES], atol=1e-6)


# --- Spline bounds ---


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [(18.3, 81.2, (10.0, 90.0)), (20.0, 60.0, (20.0, 60.0)), (-0.13, 0.42, (-0.2, 0.5)), (40.0, 40.0, (40.0, 45.0))],
)
def test_bounds_are_rounded_outward(low: float, high: float, expected: tuple[float, float]) -> None:
    assert _round_outward(low, high) == pytest.approx(expected)


def test_rounded_bounds_always_contain_the_data() -> None:
    rng = np.random.default_rng(5)
    for scale in 10.0 ** rng.uniform(-6, 6, size=500):
        low, high = np.sort(rng.normal(size=2)) * scale
        lo, hi = _round_outward(low, high)
        assert lo <= low < high <= hi and hi - lo <= 1.5 * (high - low)


def test_sites_do_not_send_the_exact_age_range() -> None:
    table = _site(seed=6)
    kwargs: dict[str, Any] = {"feature_cols": FEATURES, "spline_cols": ["age"]}
    stats = compute_site_schema_stats("A", table, **kwargs)
    assert stats.spline_min is not None and stats.spline_max is not None
    assert stats.spline_min[0] < table["age"].min() and stats.spline_max[0] > table["age"].max()
    given = compute_site_schema_stats("A", table, spline_bounds={"age": (0.0, 100.0)}, **kwargs)
    assert given.spline_min is not None and given.spline_min[0] == 0.0
    for bad in ({"iq": (0.0, 1.0)}, {"age": (5.0, 5.0)}, {"age": (0.0, float("inf"))}):
        with pytest.raises(ValueError, match="spline_bounds"):
            compute_site_schema_stats("A", table, spline_bounds=bad, **kwargs)


# --- Saved models ---


def _cohort(*, crossed: bool = False, seed: int = 0) -> pd.DataFrame:
    """Return 3 visits per subject. If `crossed`, each subject visits two sites."""
    rng = np.random.default_rng(seed)
    names = list(SITES)
    offsets = {s: rng.normal(size=4) for s in names}
    rows = []
    for i in range(160):
        level, age = rng.normal(size=4), rng.uniform(20.0, 80.0)
        for visit in range(3):
            site = names[(i + (visit == 2 and crossed)) % 4]
            values = level + offsets[site] + 0.3 * rng.normal(size=4) + 0.01 * age
            row = dict(zip(FEATURES, values, strict=True))
            rows.append({**row, "site_id": site, "vendor": SITES[site], "subject_id": f"sub-{i:03d}", "age": age})
    return pd.DataFrame(rows).assign(visit=np.tile([0.0, 1.0, 2.0], 160), coil=rng.choice(["c8", "c32"], 480))


def _model(**kwargs: Any) -> TohoHarmonizer:
    base: dict[str, Any] = {"feature_cols": FEATURES, "covar_cols": ["age"], "subject_col": "subject_id"}
    return TohoHarmonizer(**{**base, **kwargs})


@pytest.mark.parametrize("suffix", ["toho", "joblib"])
@pytest.mark.parametrize("site_col", ["site_id", ["vendor", "site_id"], ["site_id", "coil"]])
def test_saved_file_has_no_subject_ids(site_col: Any, suffix: str, tmp_path: Path) -> None:
    df = _cohort()
    harm = _model(site_col=site_col, random_slope_col="visit").fit(df)
    path = tmp_path / f"m.{suffix}"
    harm.save(path)
    content = path.read_bytes()
    if suffix == "toho":
        with np.load(path) as data:
            content = b"".join(k.encode() + data[k].tobytes() for k in data.files)
            effects = [data[k] for k in data.files if k.endswith(("lme_u_hat", "lme_u_slope"))]
        assert effects and all(len(e) == 0 for e in effects)
    assert b"sub-" not in content
    with pytest.warns(TohoRegimeWarning, match="saved without subject IDs"):
        loaded = TohoHarmonizer.load(path)
    # All training rows of a subject give the stored effect. Output for some of the rows is not restored.
    out = harm.transform(df)
    np.testing.assert_allclose(loaded.transform(df)[FEATURES], out[FEATURES], atol=1e-10)
    np.testing.assert_allclose(loaded.inverse_transform(out)[FEATURES], df[FEATURES], atol=1e-8)
    assert harm.transform(df[df["visit"] == 0]) is not None  # the saved model is unchanged

    # A second save keeps the notice
    loaded.save(tmp_path / f"again.{suffix}", include_subjects=True)
    with pytest.warns(TohoRegimeWarning, match="saved without subject IDs"):
        TohoHarmonizer.load(tmp_path / f"again.{suffix}")


@pytest.mark.parametrize("suffix", ["toho", "joblib"])
def test_subjects_are_kept_on_request(suffix: str, tmp_path: Path) -> None:
    df = _cohort()
    harm = _model().fit(df)
    harm.save(tmp_path / f"m.{suffix}", include_subjects=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = TohoHarmonizer.load(tmp_path / f"m.{suffix}")
    first = df[df["visit"] == 0]
    np.testing.assert_array_equal(loaded.transform(first)[FEATURES], harm.transform(first)[FEATURES])
    assert loaded.lme_ is not None and loaded.lme_.subject_sites_ is not None
    assert loaded.lme_.subject_sites_["sub-001"] == ["Hosp_B"]


def test_cross_sectional_model_loads_without_a_warning(tmp_path: Path) -> None:
    _model(subject_col=None).fit(_cohort()).save(tmp_path / "m.toho")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TohoHarmonizer.load(tmp_path / "m.toho")


def _as_earlier_version(harm: TohoHarmonizer) -> None:
    assert harm.lme_ is not None
    harm.lme_.psi_ = None


def test_model_that_needs_stored_effects_is_not_saved_without_them(tmp_path: Path) -> None:
    harm = _model().fit(_cohort())
    _as_earlier_version(harm)
    with pytest.raises(ValueError, match="include_subjects=True"):
        harm.save(tmp_path / "m.toho")
    assert not (tmp_path / "m.toho").exists()
    harm.save(tmp_path / "m.toho", include_subjects=True)


@pytest.mark.parametrize("include", [True, False])
def test_cli_writes_subjects_only_on_request(include: bool, tmp_path: Path) -> None:
    _cohort().to_csv(tmp_path / "in.csv", index=False)
    args = ["fit-transform", "--input", str(tmp_path / "in.csv"), "--out", str(tmp_path / "out.csv")]
    args += ["--features", ",".join(FEATURES), "--site-col", "site_id", "--subject-col", "subject_id"]
    args += ["--save-model", str(tmp_path / "m.toho"), *(["--include-subjects"] if include else [])]
    assert main(args) == 0
    with np.load(tmp_path / "m.toho") as data:
        assert (b"sub-001" in data["__toho_meta_json__"].tobytes()) == include


# --- Site exports ---

EXPORTS: dict[str, dict[str, Any]] = {
    "nested": {"site_col": ["vendor", "site_id"], "subject_col": None},
    "nested_reference": {
        "site_col": ["vendor", "site_id"], "subject_col": None, "reference_site": {"site_id": "Hosp_B"},
    },
    "longitudinal": {},
    "longitudinal_slope": {"random_slope_col": "visit", "lme_solver": "reml"},
    "nested_longitudinal": {"site_col": ["vendor", "site_id"], "quantile_pre": True, "heteroscedastic": True},
}  # fmt: skip


@pytest.mark.parametrize("crossed", [False, True])
@pytest.mark.parametrize("mode", EXPORTS)
def test_site_export_names_nothing_from_elsewhere(mode: str, crossed: bool, tmp_path: Path) -> None:
    df = _cohort(crossed=crossed)
    harm = _model(**EXPORTS[mode]).fit(df)
    longitudinal = harm.lme_ is not None
    for site, vendor in SITES.items():
        rows = df[df["site_id"] == site]
        own = set(rows["subject_id"]) if longitudinal else set()
        foreign = {*SITES, *SITES.values(), *df["subject_id"]} - {site, vendor} - own
        scoped = extract_site_harmonizer(harm, site)
        assert scoped.lme_ is None or set(scoped.lme_.subject_to_idx_) == own
        scoped.save(tmp_path / "s.toho", include_subjects=True)
        with np.load(tmp_path / "s.toho") as data:
            meta = data["__toho_meta_json__"].tobytes()
        for payload in (pickle.dumps(scoped), meta):
            assert [name for name in foreign if name.encode() in payload] == []
        want = harm.transform(rows)
        for model in (scoped, TohoHarmonizer.load(tmp_path / "s.toho")):
            got = model.transform(rows)
            np.testing.assert_allclose(got[FEATURES], want[FEATURES], atol=1e-12)
            np.testing.assert_allclose(model.inverse_transform(got)[FEATURES], rows[FEATURES], atol=1e-8)
    assert harm.bw_map_ is not None and set(harm.bw_map_.site_maps_) == set(SITES)  # the original is unchanged
    assert harm.lme_ is None or len(harm.lme_.subject_to_idx_) == 160


def test_export_of_an_adapted_nested_site() -> None:
    df = _cohort()
    harm = _model(site_col=["vendor", "site_id"]).fit(df[df["site_id"] != "Hosp_D"])
    # Siemens is an unknown vendor, so the new site has no parent statistics
    rows = df[df["site_id"] == "Hosp_D"]
    adapted = harm.adapt_unseen_site(rows)
    scoped = extract_site_harmonizer(adapted, "Hosp_D")
    np.testing.assert_allclose(scoped.transform(rows)[FEATURES], adapted.transform(rows)[FEATURES], atol=1e-12)
    meta, arrays = model_to_state(scoped)
    assert "GE" not in str(meta) and "Hosp_A" not in str(meta)
    restored = model_from_state(TohoHarmonizer, meta, arrays)
    np.testing.assert_allclose(restored.transform(rows)[FEATURES], scoped.transform(rows)[FEATURES], atol=1e-12)


def test_export_keeps_a_training_subject_who_was_calibrated_at_the_site() -> None:
    df = _cohort()
    harm = _model().fit(df)
    moved = df.assign(site_id="New")[:60]
    adapted = harm.adapt_unseen_site(moved)
    scoped = extract_site_harmonizer(adapted, "New")
    first = moved[moved["visit"] == 0]
    np.testing.assert_allclose(scoped.transform(first)[FEATURES], adapted.transform(first)[FEATURES], atol=1e-12)


def test_export_rejects_unsupported_models() -> None:
    df = _cohort()
    with pytest.raises(ValueError, match="nested site columns"):
        extract_site_harmonizer(_model(site_col=["site_id", "coil"]).fit(df), "Hosp_A")
    old_nested = _model(site_col=["vendor", "site_id"], subject_col=None).fit(df)
    assert old_nested.bw_map_ is not None
    old_nested.bw_map_.site_parents_ = {}
    old_longitudinal = _model().fit(df)
    assert old_longitudinal.lme_ is not None
    old_longitudinal.lme_.subject_sites_ = None
    for harm in (old_nested, old_longitudinal):
        with pytest.raises(ValueError, match="earlier version.*Refit"):
            extract_site_harmonizer(harm, "Hosp_A")
