"""Tests for the within-site pooled covariance and the empirical-Bayes site means."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from toho import TohoHarmonizer
from toho.estimator import TohoRegimeWarning
from toho.federated import extract_site_harmonizer, fit_federated
from toho.serialization import model_from_state, model_to_state
from toho.transport import (
    BuresWassersteinMap,
    estimate_between_site_variance,
    shrink_site_mean,
)

P = 20


def _sample(rng: np.random.Generator, mu: np.ndarray, sizes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    idx = np.repeat(np.arange(len(sizes)), sizes)
    return (mu[idx] + rng.normal(size=(len(idx), mu.shape[1])), np.array([f"S{i}" for i in idx]))


def _fit(x: np.ndarray, sites: np.ndarray, **params: Any) -> TohoHarmonizer:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        return TohoHarmonizer(quantile_pre=False, **params).fit(x, sites=sites)


def test_maps_keep_the_within_site_variance_when_site_offsets_are_large() -> None:
    sizes = [200, 200, 200, 20, 10, 4]
    ratios = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        mu = rng.normal(0.0, 3.0, size=(6, P))
        harm = _fit(*_sample(rng, mu, sizes), robust=False)
        x_te, s_te = _sample(rng, mu, [400] * 6)
        out = harm.transform(x_te, sites=s_te)
        ratios.append([np.var(out[s_te == f"S{i}"], axis=0).mean() for i in range(6)])
    per_site = np.mean(ratios, axis=0)
    assert np.all((per_site > 0.95) & (per_site < 1.06)), per_site


@pytest.mark.parametrize(("offset_sd", "n_small", "max_ratio"), [(0.0, 1, 0.1), (0.3, 3, 0.5), (1.0, 1, 0.8), (3.0, 1, 1.02)])
def test_shrunk_means_lower_the_error_of_a_small_site(offset_sd: float, n_small: int, max_ratio: float) -> None:
    errors: dict[str, list[float]] = {"eb": [], "none": []}
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        mu = rng.normal(0.0, offset_sd, size=(6, P))
        x, s = _sample(rng, mu, [200] * 5 + [n_small])
        noise = rng.normal(size=(200, P))
        for mode, errs in errors.items():
            out = _fit(x, s, robust=False, mean_shrinkage=mode).transform(mu[5] + noise, sites=np.full(200, "S5"))
            errs.append(float(np.mean((out - noise - mu[:5].mean(axis=0)) ** 2)))
    assert np.mean(errors["eb"]) < max_ratio * np.mean(errors["none"])


def test_between_site_variance_is_unbiased_and_needs_replication() -> None:
    rng = np.random.default_rng(0)
    sizes = [40, 10, 25, 5, 60, 30, 8, 15]
    counts = {f"S{i}": n for i, n in enumerate(sizes)}
    sigma2 = np.full(4000, 2.0)
    means = {f"S{i}": rng.normal(0.0, np.sqrt(3.0 + 2.0 / n), size=4000) for i, n in enumerate(sizes)}
    tau2 = estimate_between_site_variance(means, counts, sigma2)
    assert tau2 is not None and np.mean(tau2) == pytest.approx(3.0, rel=0.05)

    def first(k: int, groups: dict[str, str] | None = None) -> np.ndarray | None:
        kept = {s: means[s] for s in list(means)[:k]}
        return estimate_between_site_variance(kept, counts, sigma2, groups)

    assert first(2) is None
    assert first(4, {"S0": "a", "S1": "a", "S2": "b", "S3": "c"}) is None
    for k in (3, 4):
        pooled = first(k)
        assert pooled is not None and np.ptp(pooled) == 0.0
    own = first(5)
    assert own is not None and np.ptp(own) > 0.0


def test_shrink_site_mean_limits() -> None:
    mean, prior = np.array([1.5, 1.5, 4.0, -40.0, 0.0]), np.zeros(5)
    tau2, sigma2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0]), np.array([2.0, 2.0, 0.0, 2.0, 2.0])
    # The last large offset is 40 standard errors from the prior, so it moves by 4 / 40 only
    np.testing.assert_allclose(shrink_site_mean(mean, 2, prior, tau2, sigma2), [0.0, 0.75, 4.0, -39.9, 0.0])


@pytest.mark.parametrize("robust", [False, True])
def test_reference_site_is_not_shrunk_and_inverse_is_exact(robust: bool) -> None:
    rng = np.random.default_rng(1)
    x, s = _sample(rng, rng.normal(0.0, 1.0, size=(6, 5)), [40, 40, 40, 40, 6, 1])
    harm = _fit(x, s, reference_site="S4", robust=robust)
    out = harm.transform(x, sites=s)
    np.testing.assert_allclose(out[s == "S4"], x[s == "S4"], atol=1e-10)
    np.testing.assert_allclose(harm.inverse_transform(out, sites=s), x, atol=1e-9)


def test_single_row_sites_only() -> None:
    rng = np.random.default_rng(2)
    x, s = _sample(rng, np.zeros((8, 3)), [1] * 8)
    harm = _fit(x, s, robust=False)
    assert harm.bw_map_ is not None and harm.bw_map_.tau2_ is None
    assert np.all(np.isfinite(harm.transform(x, sites=s)))


def test_nested_site_shrinks_toward_its_parent() -> None:
    rng = np.random.default_rng(3)
    sizes = [60] * 9 + [1]
    vendor_of = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    mu = np.array([-4.0, 0.0, 4.0])[vendor_of][:, None] + rng.normal(0.0, 0.05, size=(10, 6))
    x, s = _sample(rng, mu, sizes)
    vendor = np.array([f"V{vendor_of[int(name[1:])]}" for name in s])
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    fitted = {
        mode: BuresWassersteinMap(mean_shrinkage=mode).fit(z, s, parent_levels=[vendor]) for mode in ("eb", "none")
    }
    parent = fitted["eb"].parent_means_[-1]["V2"]
    raw_gap, gap = (np.linalg.norm(fitted[m].site_means_["S9"] - parent) for m in ("none", "eb"))
    assert gap < 0.35 * raw_gap

    # A calibration row of a known parent gets the same treatment; an unknown parent has no prior
    row = z[s == "S9"]
    known = fitted["eb"].adapt_site(row, "new", parent_keys=["V2"]).site_means_["new"]
    np.testing.assert_allclose(known, fitted["eb"].site_means_["S9"])
    unknown = fitted["eb"].adapt_site(row, "other", parent_keys=["V9"]).site_means_["other"]
    np.testing.assert_allclose(unknown, row[0])


def test_adapted_site_uses_the_fitted_variances(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    x, s = _sample(rng, rng.normal(0.0, 0.3, size=(6, 5)), [80] * 6)
    harm = _fit(x, s, robust=False)
    harm.save(tmp_path / "m.toho")
    cal = rng.normal(size=(2, 5))
    with pytest.warns(TohoRegimeWarning, match=r"'N' \(n=2\)"):
        adapted = TohoHarmonizer.load(tmp_path / "m.toho").adapt_unseen_site(cal, site_name="N")
    assert harm.bw_map_ is not None and adapted.bw_map_ is not None
    bw = harm.bw_map_
    assert bw.prior_mean_ is not None and bw.tau2_ is not None and bw.sigma2_ is not None
    raw = ((cal - harm.resid_mean_) / harm.resid_scale_).mean(axis=0)
    expected = shrink_site_mean(raw, 2, bw.prior_mean_, bw.tau2_, bw.sigma2_)
    np.testing.assert_allclose(adapted.bw_map_.site_means_["N"], expected)


@pytest.mark.parametrize("params", [{}, {"reference_site": "S1"}, {"mean_shrinkage": "none"}, {"cov_shrinkage": "none"}])
@pytest.mark.parametrize("sizes", [[50, 30, 40, 12, 7, 5], [50, 30, 12], [30, 20], [40, 30, 20, 2, 1]])
def test_federated_fit_matches_pooled_fit(params: dict[str, Any], sizes: list[int]) -> None:
    rng = np.random.default_rng(5)
    cols = [f"f{j}" for j in range(4)]
    x, s = _sample(rng, rng.normal(0.0, 1.5, size=(len(sizes), 4)), sizes)
    df = pd.DataFrame(x, columns=cols).assign(site_id=s, age=rng.uniform(20, 80, size=len(s)))
    kw: dict[str, Any] = {"feature_cols": cols, "covar_cols": ["age"], "quantile_pre": False, **params}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        pooled = TohoHarmonizer(robust=False, **kw).fit(df)
        fed, _ = fit_federated({str(k): g for k, g in df.groupby("site_id")}, min_site_n=1, min_cell_n=0, **kw)
    assert fed.fit_warnings_ == pooled.fit_warnings_
    np.testing.assert_allclose(
        fed.transform(df)[cols].to_numpy(), pooled.transform(df)[cols].to_numpy(), atol=1e-6, rtol=0
    )
    exported = extract_site_harmonizer(fed, "S1")
    own = df[df["site_id"] == "S1"]
    pd.testing.assert_frame_equal(exported.transform(own), fed.transform(own))


def test_small_sites_are_named_in_one_warning() -> None:
    rng = np.random.default_rng(6)
    x, s = _sample(rng, np.zeros((9, 3)), [40, 40, 4, 3, 3, 3, 3, 3, 5])
    with pytest.warns(TohoRegimeWarning) as caught:
        TohoHarmonizer(quantile_pre=False).fit(x, sites=s)
    (msg,) = [str(w.message) for w in caught]
    assert msg.startswith("6 site(s) have fewer than 5 rows: 'S2' (n=4)") and "and 1 more" in msg


def test_file_of_an_earlier_version_keeps_its_unshrunk_means(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x, s = _sample(rng, rng.normal(0.0, 1.0, size=(6, 3)), [30] * 5 + [3])
    harm = _fit(x, s, robust=False, mean_shrinkage="none")
    meta, arrays = model_to_state(harm)
    del meta["params"]["mean_shrinkage"], meta["bw_map"]["mean_shrinkage"]
    assert not {"bw_tau2", "bw_sigma2", "bw_prior_mean"} & set(arrays)
    old = model_from_state(TohoHarmonizer, meta, arrays)
    assert old.mean_shrinkage == "none" and old.bw_map_ is not None and old.bw_map_.mean_shrinkage == "none"
    np.testing.assert_array_equal(old.transform(x, sites=s), harm.transform(x, sites=s))


def test_invalid_mean_shrinkage() -> None:
    with pytest.raises(ValueError, match="mean_shrinkage"):
        TohoHarmonizer(mean_shrinkage="yes").fit(np.eye(4), sites=["a", "a", "b", "b"])  # type: ignore[arg-type]


def _left(harm: TohoHarmonizer, x: np.ndarray, sites: Any, ref: np.ndarray) -> np.ndarray:
    """Return the absolute feature means that are left after harmonization, relative to `ref`."""
    return np.asarray(np.abs(np.asarray(harm.transform(x, sites=sites)).mean(axis=0) - ref))


@pytest.mark.parametrize("sizes", [[200, 200, 10], [200, 200, 200, 20], [200, 200, 50]])
def test_a_large_offset_in_one_feature_is_removed(sizes: list[int]) -> None:
    rng = np.random.default_rng(8)
    mu = np.zeros((len(sizes), P))
    mu[-1, 0] = 3.0
    x, s = _sample(rng, mu, sizes)
    harm = _fit(x, s, robust=False)
    last = s == f"S{len(sizes) - 1}"
    target = np.average([x[s == k].mean(axis=0) for k in np.unique(s)], axis=0, weights=sizes)
    assert _left(harm, x[last], s[last], target)[0] < 0.3


def test_the_only_site_of_a_vendor_loses_its_large_offset() -> None:
    rng = np.random.default_rng(9)
    mu = np.zeros((5, 6))
    mu[4] = 3.0
    x, s = _sample(rng, mu, [250] * 4 + [10])
    vendor = np.where(s == "S4", "B", "A")
    harm = TohoHarmonizer(quantile_pre=False, robust=False, site_col=["vendor", "site_id"])
    out = harm.fit(x, sites={"vendor": vendor, "site_id": s}).transform(x, sites={"vendor": vendor, "site_id": s})
    assert np.max(np.abs(out[vendor == "B"].mean(axis=0) - out[vendor == "A"].mean(axis=0))) < 0.4


def test_crossed_model_removes_the_offset_of_an_adapted_site() -> None:
    rng = np.random.default_rng(10)
    n_sites = 6
    mu = rng.normal(0.0, 2.0, size=(n_sites, 5))
    x, s = _sample(rng, np.zeros((n_sites, 5)), [150] * n_sites)
    idx = np.array([int(name[1:]) for name in s])
    # Scales that differ by site keep the site column in the covariance stages
    x = mu[idx] + x * np.linspace(0.5, 2.0, n_sites)[idx][:, None]
    coil = rng.choice(["c1", "c2"], size=len(s))
    x[coil == "c2"] += 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        harm = TohoHarmonizer(quantile_pre=False, robust=False, site_col=["site", "coil"])
        harm.fit(x, sites={"site": s, "coil": coil})
        assert harm.multibatch_topology_ == "crossed_joint_mean" and "site" in harm.batch_stage_cols_
        cal_coil = rng.choice(["c1", "c2"], size=300)
        cal = 4.0 + rng.normal(size=(300, 5)) + (cal_coil == "c2")[:, None]
        cal_sites = {"site": np.full(300, "N"), "coil": cal_coil}
        out = harm.adapt_unseen_site(cal, batch_col="site", sites=cal_sites).transform(cal, sites=cal_sites)
    assert np.max(np.abs(np.asarray(out).mean(axis=0) - x.mean(axis=0))) < 0.3


@pytest.mark.parametrize("params", [{"quantile_pre": True}, {"heteroscedastic": True, "quantile_pre": False}])
def test_no_mean_shrinkage_after_a_stage_that_removes_site_means(params: dict[str, Any]) -> None:
    rng = np.random.default_rng(11)
    x, s = _sample(rng, rng.normal(0.0, 3.0, size=(6, 5)), [100] * 5 + [4])
    age = rng.uniform(20, 80, size=(len(s), 1))
    with pytest.warns(TohoRegimeWarning, match="mean_shrinkage='eb' is not applied"):
        harm = TohoHarmonizer(robust=False, **params).fit(x, sites=s, covars=age)
    assert harm.bw_map_ is not None and harm.bw_map_.tau2_ is None and harm.mean_shrinkage == "eb"


def test_small_site_that_the_quantile_stage_skips_loses_its_offset() -> None:
    rng = np.random.default_rng(12)
    mu = rng.normal(0.0, 3.0, size=(6, 5))
    idx = np.repeat(np.arange(6), [200] * 5 + [10])
    x = mu[idx] + rng.exponential(size=(len(idx), 5)) ** 1.5
    s = np.array([f"S{i}" for i in idx])
    rms = {}
    for mode in ("eb", "none"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TohoRegimeWarning)
            harm = TohoHarmonizer(robust=False, mean_shrinkage=mode).fit(x, sites=s)  # type: ignore[arg-type]
        assert harm.quantile_active_
        rms[mode] = harm.transform(x, sites=s)
    np.testing.assert_allclose(rms["eb"], rms["none"])


def test_feature_that_is_constant_within_sites_does_not_disable_shrinkage() -> None:
    rng = np.random.default_rng(13)
    x, s = _sample(rng, np.zeros((6, 8)), [50] * 5 + [2])
    per_site = {k: v for k, v in zip(np.unique(s), rng.normal(size=6), strict=True)}
    x = np.column_stack([x, [per_site[k] / 3.0 for k in s]])
    harm = _fit(x, s, robust=False)
    assert harm.bw_map_ is not None and harm.bw_map_.tau2_ is not None
    assert np.max(harm.bw_map_.tau2_[:8]) < 0.2


def test_pooled_covariance_from_two_rows_does_not_destroy_an_adapted_site() -> None:
    rng = np.random.default_rng(14)
    x, s = _sample(rng, np.zeros((21, P)), [1] * 20 + [2])
    cols = [f"f{j}" for j in range(P)]
    df = pd.DataFrame(x, columns=cols).assign(site_id=s)
    cal = rng.normal(size=(40, P))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        fed, _ = fit_federated(
            {str(k): g for k, g in df.groupby("site_id")}, min_site_n=1, feature_cols=cols, quantile_pre=False
        )
    for harm in (_fit(x, s, robust=False), fed):
        out = harm.adapt_unseen_site(cal, site_name="N").transform(cal, sites=np.full(40, "N"))
        assert np.median([np.corrcoef(cal[:, j], np.asarray(out)[:, j])[0, 1] for j in range(P)]) > 0.9


def test_site_export_has_no_variance_components() -> None:
    rng = np.random.default_rng(15)
    x, s = _sample(rng, rng.normal(size=(3, 4)), [30, 40, 50])
    harm = _fit(x, s, robust=False)
    assert harm.bw_map_ is not None and harm.bw_map_.sigma2_ is not None
    bw = extract_site_harmonizer(harm, "S0").bw_map_
    assert bw is not None and bw.sigma2_ is None and bw.tau2_ is None and bw.prior_mean_ is None
