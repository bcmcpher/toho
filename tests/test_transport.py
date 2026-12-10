"""Unit tests for Bures-Wasserstein barycenter and Monge-Brenier optimal transport primitives."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from toho.transport import (
    BuresWassersteinMap,
    compute_bures_wasserstein_barycenter,
    monge_brenier_map,
    sym_psd_inv,
    sym_psd_sqrt,
)


def _random_spd(rng: np.random.Generator, dim: int, scale: float = 1.0) -> np.ndarray:
    mat = rng.normal(size=(dim, dim))
    spd = mat @ mat.T / dim + 0.5 * np.eye(dim)
    return scale * (0.5 * (spd + spd.T))


def test_sym_psd_sqrt_and_inv() -> None:
    rng = np.random.default_rng(0)
    spd = _random_spd(rng, 6)
    sq, inv_sq = sym_psd_sqrt(spd)
    inv_m = sym_psd_inv(spd)

    assert np.allclose(sq, sq.T, atol=1e-12)
    assert np.allclose(sq @ sq, spd, atol=1e-10)
    assert np.allclose(sq @ inv_sq, np.eye(6), atol=1e-10)
    assert np.allclose(spd @ inv_m, np.eye(6), atol=1e-10)


def test_monge_brenier_pushforward_and_minimum_displacement() -> None:
    rng = np.random.default_rng(1)
    sigma_s = _random_spd(rng, 5, scale=1.2)
    sigma_t = _random_spd(rng, 5, scale=0.8)

    a_ot = monge_brenier_map(sigma_s, sigma_t)
    # Must be symmetric positive-definite and satisfy A Sigma_s A = Sigma_t
    assert np.allclose(a_ot, a_ot.T, atol=1e-11)
    assert np.min(linalg.eigvalsh(a_ot)) > 0.0
    assert np.allclose(a_ot @ sigma_s @ a_ot, sigma_t, atol=1e-10)

    # Compare expected squared transport cost E[||Z - M Z||^2] vs Cholesky pushforward M_chol = L_t L_s^{-1}
    l_s = linalg.cholesky(sigma_s, lower=True)
    l_t = linalg.cholesky(sigma_t, lower=True)
    m_chol = l_t @ linalg.inv(l_s)
    assert np.allclose(m_chol @ sigma_s @ m_chol.T, sigma_t, atol=1e-10)

    def _expected_sq_cost(m: np.ndarray) -> float:
        diff = np.eye(5) - m
        return float(np.trace(diff @ sigma_s @ diff.T))

    assert _expected_sq_cost(a_ot) < _expected_sq_cost(m_chol)


def test_barycenter_fixed_point_optimality() -> None:
    rng = np.random.default_rng(2)
    covs = {f"S{i}": _random_spd(rng, 5, scale=0.7 + 0.3 * i) for i in range(4)}
    weights = {f"S{i}": 0.25 for i in range(4)}

    bary, delta = compute_bures_wasserstein_barycenter(covs, weights, n_iter=20)
    assert delta < 1e-8

    # Fixed-point condition: sum_s w_s (B^{1/2} Sigma_s B^{1/2})^{1/2} == B
    b_sq, _ = sym_psd_sqrt(bary)
    rhs = np.zeros_like(bary)
    for s, cov_s in covs.items():
        p_sq, _ = sym_psd_sqrt(b_sq @ cov_s @ b_sq)
        rhs += weights[s] * p_sq
    assert np.allclose(rhs, bary, atol=1e-6)


def test_double_shrinkage_stabilizes_small_n_regime() -> None:
    rng = np.random.default_rng(7)
    n_p = 15
    n_train_per_site = 8
    n_test_per_site = 40
    sites_list = ["A", "B", "C"]

    z_tr_parts, s_tr_parts = [], []
    z_te_parts, s_te_parts = [], []
    true_te_parts = []
    for idx, s in enumerate(sites_list):
        shift = (idx - 1) * 0.8 * np.ones(n_p)
        scale = 1.0 + 0.2 * idx
        base_tr = rng.normal(size=(n_train_per_site, n_p))
        base_te = rng.normal(size=(n_test_per_site, n_p))
        z_tr_parts.append(base_tr * scale + shift)
        z_te_parts.append(base_te * scale + shift)
        true_te_parts.append(base_te)
        s_tr_parts.append(np.full(n_train_per_site, s))
        s_te_parts.append(np.full(n_test_per_site, s))

    z_tr = np.vstack(z_tr_parts)
    s_tr = np.concatenate(s_tr_parts)
    z_te = np.vstack(z_te_parts)
    s_te = np.concatenate(s_te_parts)
    true_te = np.vstack(true_te_parts)

    bw_double = BuresWassersteinMap(cov_shrinkage="double").fit(z_tr, s_tr)
    bw_none = BuresWassersteinMap(cov_shrinkage="none").fit(z_tr, s_tr)

    err_double = float(np.mean((bw_double.transform(z_te, s_te) - true_te) ** 2))
    err_none = float(np.mean((bw_none.transform(z_te, s_te) - true_te) ** 2))
    assert err_double < err_none * 0.5


def test_reference_site_and_exact_inverse() -> None:
    rng = np.random.default_rng(11)
    n_per = 60
    z_a = rng.normal(0.0, 1.0, size=(n_per, 4))
    z_b = rng.normal(2.0, 1.8, size=(n_per, 4))
    z = np.vstack([z_a, z_b])
    sites = np.array(["A"] * n_per + ["B"] * n_per)

    bw = BuresWassersteinMap(reference_site="A").fit(z, sites)
    z_h = bw.transform(z, sites)

    # Reference site A must be identically unchanged
    assert np.allclose(z_h[sites == "A"], z_a, atol=1e-12)
    assert np.allclose(bw.site_maps_["A"], np.eye(4), atol=1e-12)

    # Site B mean and covariance should move to site A's regularized moments
    assert np.allclose(np.mean(z_h[sites == "B"], axis=0), np.mean(z_a, axis=0), atol=1e-10)

    # Exact inverse_transform across both sites
    z_rec = bw.inverse_transform(z_h, sites)
    assert np.allclose(z_rec, z, atol=1e-10)

    with pytest.raises(ValueError, match="reference_site"):
        BuresWassersteinMap(reference_site="MISSING").fit(z, sites)


def test_barycenter_early_stopping_and_degenerate_regimes() -> None:
    rng = np.random.default_rng(17)
    covs = {f"S{i}": _random_spd(rng, 4, scale=0.8 + 0.2 * i) for i in range(3)}
    weights = {f"S{i}": 1.0 / 3.0 for i in range(3)}

    bary_tol, delta_tol = compute_bures_wasserstein_barycenter(covs, weights, n_iter=50, tol=1e-9)
    bary_full, delta_full = compute_bures_wasserstein_barycenter(covs, weights, n_iter=50, tol=0.0)
    assert delta_tol <= 1e-9
    assert delta_full <= 1e-9
    assert np.allclose(bary_tol, bary_full, atol=1e-8)

    # Single-feature (P=1) + ultra-small site (n_s=2 < 5) falls back to global cov with alpha=0.0
    z_1d = np.concatenate([rng.normal(0.0, 1.0, (20, 1)), rng.normal(3.0, 0.5, (2, 1))], axis=0)
    sites_1d = np.array(["A"] * 20 + ["Tiny"] * 2)
    bw = BuresWassersteinMap(cov_shrinkage="double", tol=1e-10).fit(z_1d, sites_1d)
    assert bw.site_blend_alphas_["Tiny"] == 0.0
    assert bw.global_cov_ is not None
    assert np.allclose(bw.site_covs_["Tiny"], bw.global_cov_, atol=1e-12)
    z_h = bw.transform(z_1d, sites_1d)
    assert np.allclose(bw.inverse_transform(z_h, sites_1d), z_1d, atol=1e-10)

    # Single-site fit is exact identity
    bw_single = BuresWassersteinMap().fit(z_1d[:20], sites_1d[:20])
    assert np.allclose(bw_single.transform(z_1d[:20], sites_1d[:20]), z_1d[:20], atol=1e-12)
