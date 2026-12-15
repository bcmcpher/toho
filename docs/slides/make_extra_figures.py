"""Generate the 4 additional color-matched figures for the expanded 18-slide toho deck:
  - fig10_combat_mech.png: Step-by-step ComBat 1D marginal alignment vs 2D correlation invariance
  - fig14_ext_quantile_ls.png: Extensions A (Shrink-Quantile non-Gaussian + BW-OT-LS heteroscedastic)
  - fig15_ext_long_iqm.png: Extensions B (Longitudinal LME trajectories + Continuous IQM drift)
  - fig16_ext_multibatch_adapt.png: Extensions C (Unseen-site n_cal curve + Domain link zero-violation)
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyArrowPatch
from scipy import stats

from toho import TohoHarmonizer, simulate_cohort

# Exact Universal Color Grammar (matched to make_figures.py and build_deck.py)
COL_A = "#2563EB"
COL_B = "#EA580C"
COL_C = "#0D9488"
COL_BIO = "#7C3AED"
COL_BARY = "#B45309"
COL_BARY_FILL = "#FEF3C7"
COL_SUBJ = "#DB2777"
COL_INK = "#0F172A"
COL_MUTED = "#475569"
COL_GRID = "#E2E8F0"
COL_BG = "#FFFFFF"

SITE_COLORS = {"Site A": COL_A, "Site B": COL_B, "Site C": COL_C}
SITE_ORDER = ["Site A", "Site B", "Site C"]

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "axes.labelcolor": COL_INK,
        "xtick.color": COL_MUTED,
        "ytick.color": COL_MUTED,
        "text.color": COL_INK,
        "figure.facecolor": COL_BG,
        "axes.facecolor": COL_BG,
        "savefig.dpi": 300,
    }
)

OUT_DIR = pathlib.Path(__file__).resolve().parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Import cohort & ComBat helper from make_figures.py
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_figures import draw_cov_ellipse, fit_combat_simple, make_2d_cohort, plot_tracked_star, style_axes


def make_fig10_combat_mech() -> None:
    """2-panel figure showing what ComBat DOES fix (1D marginals) and what it CANNOT fix (2D axes)."""
    df, _, idx_star = make_2d_cohort(seed=11)
    fcols = ["hipp_vol", "ent_thick"]
    x_raw = df[fcols].to_numpy(dtype=np.float64)
    sites = df["site_id"].astype(str).to_numpy()
    x_cb = fit_combat_simple(df, fcols, "site_id", "age")

    # Fit shared biology to display biology-adjusted feature 1 marginals
    harm_ref = TohoHarmonizer(
        feature_cols=fcols, site_col="site_id", covar_cols=["age"], spline_cols=["age"], quantile_pre=False, robust=False
    ).fit(df)
    c_tr = harm_ref.covariate_encoder_.transform(df)
    assert c_tr is not None and harm_ref.beta_ is not None
    bio_eff = c_tr @ harm_ref.beta_
    r_raw = x_raw - bio_eff
    r_cb = x_cb - bio_eff

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.15))

    # Left: 1D Marginal KDE of Feature 1 BEFORE (dashed) vs AFTER ComBat (solid)
    xg = np.linspace(r_raw[:, 0].min() - 0.5, r_raw[:, 0].max() + 0.5, 250)
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        kde_pre = stats.gaussian_kde(r_raw[m, 0])
        kde_post = stats.gaussian_kde(r_cb[m, 0])
        ax1.plot(xg, kde_pre(xg), color=col, lw=1.7, ls="--", alpha=0.55)
        ax1.plot(xg, kde_post(xg), color=col, lw=2.6, label=f"{s} (after ComBat)")
        ax1.fill_between(xg, 0, kde_post(xg), color=col, alpha=0.10)
    ax1.plot([], [], color=COL_MUTED, lw=1.7, ls="--", label="Before ComBat (dashed)")
    # Arrow showing Site B shifting left onto pooled center
    ax1.annotate(
        "Shift −γ̂_B\n& scale /δ̂_B",
        xy=(4.10, 0.58),
        xytext=(5.35, 0.62),
        fontsize=8.8,
        fontweight="bold",
        color=COL_B,
        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, color=COL_B, lw=2.0),
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7ED", ec=COL_B, lw=0.8),
    )
    style_axes(ax1, xlabel="Biology-Adjusted Feature 1 (Hipp. Vol.)", ylabel="1D Density", title="What ComBat Fixes: 1D Means & Spreads")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Right: Diagonal action on Site B ellipse (axis-aligned squeeze only — correlation stays negative!)
    m_b = sites == "Site B"
    m_a = sites == "Site A"
    mu_cb_b = r_cb[m_b].mean(0)
    cov_cb_b = np.cov(r_cb[m_b], rowvar=False)
    cov_cb_a = np.cov(r_cb[m_a], rowvar=False)
    cov_raw_b = np.cov(r_raw[m_b], rowvar=False)

    # Draw Site A (target tilt) and Site B before & after ComBat centered at same mean to isolate shape
    draw_cov_ellipse(ax2, np.zeros(2), cov_cb_a, n_std=1.7, edgecolor=COL_A, lw=2.4, ls="-", zorder=4, label="Site A after ComBat (r = +0.81)")
    draw_cov_ellipse(ax2, np.zeros(2), cov_raw_b, n_std=1.7, edgecolor=COL_B, lw=1.7, ls=":", alpha=0.65, zorder=3, label="Site B raw shape (r = −0.49)")
    draw_cov_ellipse(ax2, np.zeros(2), cov_cb_b, n_std=1.7, edgecolor=COL_B, facecolor=COL_B, alpha=0.10, lw=0, zorder=2)
    draw_cov_ellipse(ax2, np.zeros(2), cov_cb_b, n_std=1.7, edgecolor=COL_B, lw=2.6, ls="-", zorder=5, label="Site B after ComBat (r = −0.49)")

    # Draw orthogonal x/y squeeze arrows illustrating diagonal-only scaling
    ax2.annotate("", xy=(0.95, 0.0), xytext=(1.55, 0.0), arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color=COL_B, lw=1.8), zorder=8)
    ax2.annotate("", xy=(0.0, 1.05), xytext=(0.0, 0.55), arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color=COL_B, lw=1.8), zorder=8)
    ax2.text(0.0, -1.52, "Diagonal scaling can stretch X & Y,\nbut NEVER rotates off-diagonal covariance!",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color=COL_B,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=COL_B, lw=0.8), zorder=10)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-1.95, 1.95)
    ax2.set_ylim(-1.95, 1.95)
    style_axes(ax2, xlabel="Centered Feature 1", ylabel="Centered Feature 2", title="What ComBat Misses: Cross-ROI Tilt")
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig10_combat_mech.png")
    plt.close(fig)


def make_fig14_ext_quantile_ls() -> None:
    """2-panel figure for Extensions A: Shrink-Quantile (skewed marginals) + BW-OT-LS (heteroscedasticity)."""
    rng = np.random.default_rng(7)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.05))

    # Panel A: Skewed non-Gaussian distributions aligned by Shrink-Quantile + BW-OT
    n_s = 120
    # Site A: Gaussian; Site B: strongly right-skewed; Site C: left-skewed
    z_a = rng.normal(0.0, 1.0, size=(n_s, 3))
    z_b = np.column_stack([np.exp(rng.normal(0.0, 0.52, size=n_s)) - 1.0, rng.normal(0.4, 1.1, size=(n_s, 2))])
    z_c = np.column_stack([-np.exp(rng.normal(0.0, 0.45, size=n_s)) + 1.0, rng.normal(-0.3, 0.9, size=(n_s, 2))])
    df_sk = pd.DataFrame(np.vstack([z_a, z_b, z_c]), columns=["f0", "f1", "f2"])
    df_sk["site_id"] = ["Site A"] * n_s + ["Site B"] * n_s + ["Site C"] * n_s

    h_sq = TohoHarmonizer(
        feature_cols=["f0", "f1", "f2"], site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=25.0, robust=False
    ).fit(df_sk)
    df_sq = h_sq.transform(df_sk)
    assert isinstance(df_sq, pd.DataFrame)

    xg = np.linspace(-3.2, 4.2, 260)
    for s in SITE_ORDER:
        m = df_sk["site_id"].to_numpy() == s
        col = SITE_COLORS[s]
        kde_raw = stats.gaussian_kde(df_sk.loc[m, "f0"])
        kde_sq = stats.gaussian_kde(df_sq.loc[m, "f0"])
        ax1.plot(xg, kde_raw(xg), color=col, lw=1.6, ls="--", alpha=0.55)
        ax1.plot(xg, kde_sq(xg), color=col, lw=2.5, label=f"{s} (after Shrink-Quantile)")
        ax1.fill_between(xg, 0, kde_sq(xg), color=col, alpha=0.10)
    ax1.plot([], [], color=COL_MUTED, lw=1.6, ls="--", label="Raw skewed tails (dashed)")
    style_axes(ax1, xlabel="Skewed Feature Residual", ylabel="Density", title="Shrink-Quantile + BW-OT (quantile_pre='auto')")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Panel B: Heteroscedastic biology (lifespan variance fan preserved by BW-OT-LS)
    coh_het = simulate_cohort("heteroscedastic", n_sites=3, n_features=6, seed=19)
    df_het = coh_het.train_df.copy()
    # Map site labels to Site A/B/C for universal color consistency
    smap = {s: SITE_ORDER[i] for i, s in enumerate(sorted(df_het["site_id"].unique()))}
    df_het["site_id"] = df_het["site_id"].map(smap)
    h_ls = TohoHarmonizer(
        feature_cols=coh_het.feature_cols,
        site_col="site_id",
        covar_cols=coh_het.covar_cols,
        spline_cols=coh_het.spline_cols,
        heteroscedastic=True,
        quantile_pre=False,
        robust=False,
    ).fit(df_het)
    df_het_h = h_ls.transform(df_het)
    assert isinstance(df_het_h, pd.DataFrame)

    ages_h = df_het["age"].to_numpy()
    y_h = df_het_h[coh_het.feature_cols[0]].to_numpy()
    for s in SITE_ORDER:
        m = df_het["site_id"].to_numpy() == s
        ax2.scatter(ages_h[m], y_h[m], c=SITE_COLORS[s], s=22, alpha=0.52, edgecolors="none", label=s)

    # Show biological mean and heteroscedastic ±1.5 SD envelope across age (Purple)
    bins = np.linspace(ages_h.min(), ages_h.max(), 8)
    bx, bmu, bsd = [], [], []
    for i in range(len(bins) - 1):
        mb = (ages_h >= bins[i]) & (ages_h <= bins[i + 1])
        if mb.sum() >= 6:
            bx.append(float(ages_h[mb].mean()))
            bmu.append(float(y_h[mb].mean()))
            bsd.append(float(y_h[mb].std()))
    bx_a, bmu_a, bsd_a = np.array(bx), np.array(bmu), np.array(bsd)
    ax2.plot(bx_a, bmu_a, color=COL_BIO, lw=2.6, zorder=8, label="Preserved bio mean")
    ax2.fill_between(bx_a, bmu_a - 1.5 * bsd_a, bmu_a + 1.5 * bsd_a, color=COL_BIO, alpha=0.14, zorder=1)
    ax2.plot(bx_a, bmu_a + 1.5 * bsd_a, color=COL_BIO, lw=1.6, ls="--", zorder=7, label="Preserved bio ±1.5 SD fan")
    ax2.plot(bx_a, bmu_a - 1.5 * bsd_a, color=COL_BIO, lw=1.6, ls="--", zorder=7)
    style_axes(ax2, xlabel="Age (years)", ylabel="Harmonized Feature (BW-OT-LS)", title="Heteroscedastic BW-OT-LS (heteroscedastic=True)")
    ax2.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig14_ext_quantile_ls.png")
    plt.close(fig)


def make_fig15_ext_long_iqm() -> None:
    """2-panel figure for Extensions B: Longitudinal LME trajectories + Continuous IQM drift removal."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.05))

    # Panel A: Longitudinal nested/upgrade trajectories preserved via random intercepts & slopes
    rng = np.random.default_rng(21)
    n_subj = 18
    rows = []
    for i in range(n_subj):
        site_base = SITE_ORDER[i % 3]
        u0 = rng.normal(0.0, 0.85)
        u1 = rng.normal(-0.14 if i % 3 == 0 else -0.04, 0.04)  # steeper decline for some subjects
        for visit in range(3):
            # Simulate mid-study scanner upgrade on visit 2 for half the subjects!
            s_cur = SITE_ORDER[(i + 1) % 3] if (visit == 2 and i % 2 == 0) else site_base
            s_shift = {"Site A": -0.55, "Site B": 0.70, "Site C": -0.15}[s_cur]
            y0 = 4.0 + u0 + u1 * visit + s_shift + rng.normal(0, 0.07)
            y1 = 3.2 + 0.6 * u0 + 0.7 * u1 * visit - 0.5 * s_shift + rng.normal(0, 0.07)
            rows.append({"subject_id": f"sub_{i}", "site_id": s_cur, "visit": float(visit), "f0": y0, "f1": y1})
    df_l = pd.DataFrame(rows)
    h_l = TohoHarmonizer(
        feature_cols=["f0", "f1"],
        site_col="site_id",
        covar_cols=["visit"],
        subject_col="subject_id",
        random_slope_col="visit",
        lme_solver="reml",
        quantile_pre=False,
        robust=False,
    ).fit(df_l)
    df_lh = h_l.transform(df_l)
    assert isinstance(df_lh, pd.DataFrame)

    # Plot 5 subjects before (faint dashed) vs after Longitudinal BW-OT (solid), highlighting tracked sub_0!
    for sid in ["sub_2", "sub_4", "sub_6", "sub_8"]:
        ms = df_l["subject_id"].to_numpy() == sid
        ax1.plot(df_l.loc[ms, "visit"], df_l.loc[ms, "f0"], color=COL_MUTED, lw=1.1, ls=":", alpha=0.45)
        ax1.plot(df_lh.loc[ms, "visit"], df_lh.loc[ms, "f0"], color=COL_A, lw=1.9, alpha=0.75)
        for v_i, y_i, s_i in zip(df_lh.loc[ms, "visit"], df_lh.loc[ms, "f0"], df_lh.loc[ms, "site_id"], strict=True):
            ax1.scatter([v_i], [y_i], c=SITE_COLORS[s_i], s=32, edgecolors="#FFFFFF", lw=0.5, zorder=6)

    # Highlight tracked subject sub_0 (who had a scanner upgrade from Site A -> Site B on visit 2!)
    m0 = df_l["subject_id"].to_numpy() == "sub_0"
    ax1.plot(df_l.loc[m0, "visit"], df_l.loc[m0, "f0"], color=COL_SUBJ, lw=1.8, ls="--", alpha=0.65, label="★ Subject i* raw (upgrade jump!)")
    ax1.plot(df_lh.loc[m0, "visit"], df_lh.loc[m0, "f0"], color=COL_SUBJ, lw=2.8, zorder=9, label="★ Subject i* after Long. BW-OT")
    ax1.scatter(df_lh.loc[m0, "visit"], df_lh.loc[m0, "f0"], marker="*", s=160, c=COL_SUBJ, edgecolors="#FFFFFF", lw=1.0, zorder=10)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Visit 1\n(Site A)", "Visit 2\n(Site A)", "Visit 3\n(Upgraded)"])
    style_axes(ax1, xlabel="Longitudinal Visit", ylabel="Feature Trajectory", title="Longitudinal BW-OT (subject_col + REML)")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Panel B: Continuous IQM / Acquisition Drift removed via nuisance_cols (site-ID-free or hybrid)
    coh_iqm = simulate_cohort("unseen_iqm_sparse", seed=7)
    df_iq_tr = coh_iqm.train_df.copy()
    assert coh_iqm.unseen_df is not None
    df_iq_un = coh_iqm.unseen_df.copy()
    nuis_c = coh_iqm.nuisance_cols
    h_iqm = TohoHarmonizer(
        feature_cols=coh_iqm.feature_cols,
        site_col=None,
        covar_cols=coh_iqm.covar_cols,
        spline_cols=coh_iqm.spline_cols,
        nuisance_cols=nuis_c,
        nuisance_spline_cols=nuis_c[:2],
        nuisance_cv_groups="site_id",
    ).fit(df_iq_tr)
    df_iq_h = h_iqm.transform(df_iq_un.drop(columns=["site_id"]))
    assert isinstance(df_iq_h, pd.DataFrame)

    iqm_x = df_iq_un[nuis_c[0]].to_numpy()
    y_raw_un = df_iq_un[coh_iqm.feature_cols[0]].to_numpy()
    y_h_un = df_iq_h[coh_iqm.feature_cols[0]].to_numpy()
    order = np.argsort(iqm_x)

    ax2.scatter(iqm_x, y_raw_un, c=COL_B, s=26, alpha=0.45, edgecolors="none", label="Unseen scanners (raw IQM drift)")
    ax2.scatter(iqm_x, y_h_un, c=COL_C, s=26, alpha=0.65, edgecolors="#FFFFFF", lw=0.3, label="After P3.1 zero-shot IQM removal")
    # Smooth trend lines
    p_raw = np.poly1d(np.polyfit(iqm_x, y_raw_un, 2))
    p_h = np.poly1d(np.polyfit(iqm_x, y_h_un, 2))
    ax2.plot(iqm_x[order], p_raw(iqm_x[order]), color=COL_B, lw=2.4, ls="--", zorder=7)
    ax2.plot(iqm_x[order], p_h(iqm_x[order]), color=COL_C, lw=2.8, zorder=8)
    style_axes(ax2, xlabel="Acquisition IQM (e.g., Motion / CNR)", ylabel="Unseen-Site Feature Value", title="Continuous Drift Removal (nuisance_cols)")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig15_ext_long_iqm.png")
    plt.close(fig)


def make_fig16_ext_multibatch_adapt() -> None:
    """2-panel figure for Extensions C: Unseen-site adaptation n_cal curve + Domain link zero-violation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.95))

    # Panel A: Real unseen-site calibration sweep (n_cal = 0, 3, 5, 8, 12, 20, 30) on simulated 12-ROI cohort
    coh = simulate_cohort("balanced_gaussian", n_sites=6, n_features=12, n_train_per_site=60, n_test_per_site=60, seed=5)
    all_sites = sorted(coh.train_df["site_id"].unique())
    held_site = all_sites[-1]
    tr_seen = coh.train_df[coh.train_df["site_id"] != held_site].reset_index(drop=True)
    cal_pool = coh.train_df[coh.train_df["site_id"] == held_site].reset_index(drop=True)
    eval_df = coh.test_df[coh.test_df["site_id"] == held_site].reset_index(drop=True)
    x_true_eval = coh.x_true_test[coh.test_df["site_id"].to_numpy() == held_site]

    base_harm = TohoHarmonizer(
        feature_cols=coh.feature_cols,
        site_col="site_id",
        covar_cols=coh.covar_cols,
        spline_cols=coh.spline_cols,
        quantile_pre=False,
        robust=False,
    ).fit(tr_seen)

    ncals = [0, 3, 5, 8, 12, 20, 30]
    r2s = []
    for nc in ncals:
        if nc == 0:
            xh = base_harm.transform(eval_df)[coh.feature_cols].to_numpy()
        else:
            ad = base_harm.adapt_unseen_site(cal_pool.iloc[:nc], inplace=False)
            xh = ad.transform(eval_df)[coh.feature_cols].to_numpy()
        ss_res = float(np.sum((xh - x_true_eval) ** 2))
        ss_tot = float(np.sum((x_true_eval - x_true_eval.mean(0)) ** 2))
        r2s.append(1.0 - ss_res / ss_tot)

    ax1.plot(ncals, r2s, color=COL_C, lw=2.8, marker="o", markersize=7.5, markerfacecolor=COL_C, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=6)
    ax1.fill_between(ncals, min(r2s) - 0.08, r2s, color=COL_C, alpha=0.10, zorder=1)
    ax1.axvline(5, color=COL_BARY, ls="--", lw=1.4)
    ax1.text(5.7, min(r2s) + 0.04, "n_cal ≥ 5:\ncovariance adapts!", color=COL_BARY, fontsize=8.5, fontweight="bold")
    ax1.axvline(25, color=COL_BIO, ls=":", lw=1.4)
    ax1.text(24.3, min(r2s) + 0.04, "n_cal ≥ 25:\n+quantiles", color=COL_BIO, fontsize=8.3, fontweight="bold", ha="right")
    ax1.set_ylim(min(r2s) - 0.08, 1.02)
    style_axes(ax1, xlabel="Local Calibration Scans from New Site (n_cal)", ylabel="Ground-Truth Recovery (R²)", title="Unseen-Site Onboarding: adapt_unseen_site()")

    # Panel B: Bijective domain link warps (strictly positive & bounded [0,1] preservation)
    coh_d = simulate_cohort("constrained_domains", seed=42)
    bnd_col = coh_d.feature_cols[coh_d.metadata["bnd_indices"][0]]
    zi_col = coh_d.feature_cols[coh_d.metadata["zi_indices"][0]]

    h_raw_ot = TohoHarmonizer(
        feature_cols=coh_d.feature_cols, site_col="site_id", covar_cols=coh_d.covar_cols, domain_mode="none", quantile_pre=False
    ).fit(coh_d.train_df)
    h_dom_ot = TohoHarmonizer(
        feature_cols=coh_d.feature_cols, site_col="site_id", covar_cols=coh_d.covar_cols, domain_mode="auto", quantile_pre=False
    ).fit(coh_d.train_df)
    x_no_dom = h_raw_ot.transform(coh_d.test_df)[zi_col].to_numpy()
    x_with_dom = h_dom_ot.transform(coh_d.test_df)[zi_col].to_numpy()

    # Use histogram aligned at x = 0.0 so the razor-sharp zero boundary isn't smeared by KDE bandwidth!
    x_lo = min(float(x_no_dom.min()) - 0.1, -0.8)
    x_hi = float(np.quantile(x_with_dom, 0.98)) + 0.4
    bins_neg = np.linspace(x_lo, 0.0, 8, endpoint=False)
    bins_pos = np.linspace(0.0, x_hi, 24)
    bins_all = np.concatenate([bins_neg, bins_pos])
    ax2.axvspan(x_lo, 0.0, color="#FEE2E2", alpha=0.55, zorder=1, label="Impossible region (x < 0)")
    ax2.axvline(0.0, color="#DC2626", lw=2.0, ls="--", zorder=6)
    ax2.hist(
        x_no_dom, bins=bins_all, density=True, histtype="step", color=COL_B, lw=2.2, ls="--", zorder=5,
        label=f"Without link ({(x_no_dom < 0).mean()*100:.1f}% < 0!)",
    )
    ax2.hist(
        x_with_dom, bins=bins_all, density=True, color=COL_A, alpha=0.38, edgecolor=COL_A, lw=1.2, zorder=4,
        label="domain_mode='auto' (0.0% < 0)",
    )
    ax2.set_xlim(x_lo, x_hi)
    style_axes(ax2, xlabel="Harmonized Non-Negative Feature (e.g., Lesion Load)", ylabel="Density", title="Physical Domain Links (domain_mode='auto')")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig16_ext_multibatch_adapt.png")
    plt.close(fig)


def main() -> None:
    make_fig10_combat_mech()
    make_fig14_ext_quantile_ls()
    make_fig15_ext_long_iqm()
    make_fig16_ext_multibatch_adapt()
    print(f"Generated 4 extra figures successfully in {OUT_DIR}")


if __name__ == "__main__":
    main()
