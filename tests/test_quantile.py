"""Unit tests for QuantileBarycenterMap (monotonicity, exact inverse, EB shrinkage, reference_site)."""

from __future__ import annotations

import numpy as np

from toho.quantile import QuantileBarycenterMap


def test_quantile_map_monotonicity_and_exact_inverse_with_tails() -> None:
    rng = np.random.default_rng(42)
    # Skewed site A vs Gaussian site B
    x_a = rng.exponential(scale=1.5, size=(120, 3)) + 2.0
    x_b = rng.normal(loc=-1.0, scale=0.8, size=(120, 3))
    x = np.vstack([x_a, x_b])
    sites = np.array(["A"] * 120 + ["B"] * 120)

    qm = QuantileBarycenterMap(n_quantiles=101, shrinkage_n0=25.0).fit(x, sites)

    # Strict monotonicity along a dense sorted grid including extreme tails
    grid = np.linspace(-10.0, 25.0, 200)[:, None] * np.ones((1, 3))
    g_sites = np.full(200, "A")
    mapped = qm.transform(grid, g_sites)
    diffs = np.diff(mapped, axis=0)
    assert np.all(diffs > 0.0)

    # Exact inverse across both interior points and extreme out-of-range tails
    recovered = qm.inverse_transform(mapped, g_sites)
    assert np.allclose(recovered, grid, atol=1e-10)


def test_shrinkage_n0_small_n_collapses_toward_affine_and_reference_site_invariant() -> None:
    rng = np.random.default_rng(9)
    x_a = rng.exponential(scale=1.0, size=(80, 2))
    x_b = rng.normal(loc=5.0, scale=2.0, size=(80, 2))
    x = np.vstack([x_a, x_b])
    sites = np.array(["A"] * 80 + ["B"] * 80)

    qm_raw = QuantileBarycenterMap(shrinkage_n0=0.0).fit(x, sites)
    qm_shrunk = QuantileBarycenterMap(shrinkage_n0=1000.0).fit(x, sites)

    assert qm_raw.effective_shrinkage_weights_["A"] == 1.0
    assert qm_shrunk.effective_shrinkage_weights_["A"] < 0.1

    # With very strong shrinkage, standardized site knot shape approaches barycenter shape
    assert qm_shrunk.target_knots_ is not None
    b = qm_shrunk.target_knots_[:, 0]
    s = qm_shrunk.site_knots_["A"][:, 0]
    corr = float(np.corrcoef(b, s)[0, 1])
    assert corr > 0.999

    # Reference site mode leaves reference site strictly invariant
    qm_ref = QuantileBarycenterMap(shrinkage_n0=25.0, reference_site="B").fit(x, sites)
    out = qm_ref.transform(x, sites)
    assert np.allclose(out[sites == "B"], x_b, atol=1e-10)


def test_a_new_site_gets_the_same_knots_as_in_fit() -> None:
    rng = np.random.default_rng(3)
    x = np.vstack([rng.exponential(size=(30, 2)), rng.normal(5.0, 4.0, size=(80, 2))])
    sites = np.array(["A"] * 30 + ["B"] * 80)
    qm = QuantileBarycenterMap(shrinkage_n0=25.0).fit(x, sites)

    # Same rows and same weight: only the time of registration differs
    assert qm.adapt_site(x[sites == "A"], "A_later")
    np.testing.assert_allclose(qm.site_knots_["A_later"], qm.site_knots_["A"], atol=1e-12)
    assert qm.effective_shrinkage_weights_["A_later"] == qm.effective_shrinkage_weights_["A"]
