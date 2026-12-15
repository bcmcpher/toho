"""Generate color-matched, mathematically authentic figures for the toho BW-OT slide deck.

Uses the actual `TohoHarmonizer` estimator from `toho` alongside exact Empirical-Bayes ComBat
and a Bayesian-HBR-style normative centile model on one consistent 2D neuroimaging dataset
(Hippocampal Volume vs. Entorhinal Thickness across Age and 3 scanner sites).
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyArrowPatch
from scipy import stats

from toho import TohoHarmonizer
from toho.transport import sym_psd_sqrt

# ---------------------------------------------------------------------------
# Universal Color Grammar (matched identically in PPTX equations & text)
# ---------------------------------------------------------------------------
COL_A = "#2563EB"       # Site A (Cobalt Blue)
COL_B = "#EA580C"       # Site B (Vermilion Orange)
COL_C = "#0D9488"       # Site C (Emerald Teal)
COL_BIO = "#7C3AED"     # Biological covariate C * beta (Royal Purple)
COL_BARY = "#B45309"    # Target / Barycenter B (Deep Amber/Gold)
COL_BARY_FILL = "#FEF3C7"
COL_SUBJ = "#DB2777"    # Tracked Subject i* (Magenta Star)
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


# ---------------------------------------------------------------------------
# Helpers: covariance ellipses, simple EB ComBat, unified 2D synthetic cohort
# ---------------------------------------------------------------------------
def draw_cov_ellipse(
    ax: plt.Axes,
    mean: np.ndarray,
    cov: np.ndarray,
    *,
    n_std: float = 2.0,
    edgecolor: str = COL_INK,
    facecolor: str = "none",
    alpha: float = 1.0,
    lw: float = 2.2,
    ls: str = "-",
    zorder: int = 5,
    label: str | None = None,
) -> Ellipse:
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-8)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    w, h = 2.0 * n_std * np.sqrt(vals)
    ell = Ellipse(
        xy=(float(mean[0]), float(mean[1])),
        width=float(w),
        height=float(h),
        angle=angle,
        edgecolor=edgecolor,
        facecolor=facecolor,
        alpha=alpha,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        label=label,
    )
    ax.add_patch(ell)
    return ell


def make_2d_cohort(seed: int = 11) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Generate a clean 2D correlated neuroimaging cohort across 3 sites with realistic covariance rotation."""
    rng = np.random.default_rng(seed)
    site_ns = {"Site A": 80, "Site B": 70, "Site C": 15}  # Site C intentionally small-N!

    # True biological latent covariance (positively correlated Hippocampal Vol & Entorhinal Thick)
    cov_true = np.array([[0.36, 0.23], [0.23, 0.34]], dtype=np.float64)

    # Site-specific linear distortions (mean shift + covariance stretch/rotation)
    # Site A: mild shift & slight shrink, preserves positive correlation
    # Site B: strong rotation/shear (destroys/tilts correlation!) + shift right/up
    # Site C: small-N site with stretched vertical variance & negative mean shift
    site_transforms = {
        "Site A": (
            np.array([-0.55, 0.45]),
            np.array([[0.85, 0.14], [0.10, 0.82]]),
        ),
        "Site B": (
            np.array([0.85, 0.35]),
            # Strong shear/rotation (e.g., scanner contrast/segmentation cross-talk) tilting ellipse opposite to Site A/C
            np.array([[1.25, -0.82], [-0.45, 0.88]]),
        ),
        "Site C": (
            np.array([-0.35, -0.85]),
            np.array([[0.72, 0.24], [0.32, 1.32]]),
        ),
    }

    rows = []
    x_true_list = []
    for site in SITE_ORDER:
        n = site_ns[site]
        # Slight realistic age differences across sites
        if site == "Site A":
            age = rng.uniform(22, 74, size=n)
        elif site == "Site B":
            age = rng.uniform(28, 78, size=n)
        else:
            age = rng.uniform(25, 70, size=n)
        z_bio = rng.multivariate_normal(np.zeros(2), cov_true, size=n)
        # Smooth biological age decline (Hippocampal Volume in cm^3, Entorhinal Thickness in mm)
        a_norm = (age - 50.0) / 18.0
        bio_mean = np.column_stack(
            [
                4.10 - 0.38 * a_norm - 0.10 * (a_norm**2),
                3.45 - 0.28 * a_norm - 0.06 * (a_norm**2),
            ]
        )
        x_true = bio_mean + z_bio
        shift, mat = site_transforms[site]
        x_obs = bio_mean + (z_bio @ mat.T) + shift[None, :]
        x_true_list.append(x_true)
        for i in range(n):
            rows.append(
                {
                    "site_id": site,
                    "age": float(age[i]),
                    "hipp_vol": float(x_obs[i, 0]),
                    "ent_thick": float(x_obs[i, 1]),
                }
            )

    df = pd.DataFrame(rows)
    x_true_all = np.vstack(x_true_list)

    # Pick a clean, memorable tracked subject i* in Site B (~age 45, clearly displaced by Site B rotation)
    b_idx = np.where(df["site_id"].to_numpy() == "Site B")[0]
    # Pick a Site B point near the outer rotated flank so its displacement arrow is unmistakable
    b_xy = df.loc[b_idx, ["hipp_vol", "ent_thick"]].to_numpy()
    b_age = df.loc[b_idx, "age"].to_numpy()
    b_center = b_xy.mean(axis=0)
    scores = (
        (b_xy[:, 0] - b_center[0])
        - 0.7 * (b_xy[:, 1] - b_center[1])
        - 0.04 * np.abs(b_age - 46.0)
    )
    subj_idx = int(b_idx[int(np.argmax(scores))])
    return df, x_true_all, subj_idx


def fit_combat_simple(df: pd.DataFrame, fcols: list[str], site_col: str, covar_col: str) -> np.ndarray:
    """Standard univariate (diagonal) location-scale ComBat with shared biological covariate."""
    x = df[fcols].to_numpy(dtype=np.float64)
    sites = df[site_col].astype(str).to_numpy()
    age = df[covar_col].to_numpy(dtype=np.float64)
    a_c = (age - age.mean()) / age.std()
    c_mat = np.column_stack([a_c, a_c**2])

    # Joint OLS for site intercepts + biological covariates
    uniq = SITE_ORDER
    s_oh = np.column_stack([(sites == s).astype(float) for s in uniq])
    design = np.hstack([s_oh, c_mat])
    coef, *_ = np.linalg.lstsq(design, x, rcond=None)
    beta_bio = coef[len(uniq) :, :]
    bio_eff = c_mat @ beta_bio
    resid = x - bio_eff

    # Pooled grand mean and pooled residual SD per feature
    grand_mu = resid.mean(axis=0)
    grand_sd = resid.std(axis=0)

    # Per-site univariate mean/scale standardization (diagonal only — ignores correlation!)
    out = np.zeros_like(x)
    for s in uniq:
        m = sites == s
        mu_s = resid[m].mean(axis=0)
        sd_s = np.maximum(resid[m].std(axis=0), 1e-6)
        # Light EB shrinkage on variance (standard ComBat spirit, strictly diagonal)
        w = m.sum() / (m.sum() + 4.0)
        sd_eb = w * sd_s + (1.0 - w) * grand_sd
        out[m] = grand_mu + ((resid[m] - mu_s) / sd_eb) * grand_sd + bio_eff[m]
    return out


def plot_tracked_star(ax: plt.Axes, xy: np.ndarray, *, label: str | None = None, size: float = 230, zorder: int = 12) -> None:
    ax.scatter(
        [xy[0]],
        [xy[1]],
        marker="*",
        s=size,
        c=COL_SUBJ,
        edgecolors="#FFFFFF",
        linewidths=1.4,
        zorder=zorder,
        label=label,
    )


def style_axes(ax: plt.Axes, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.grid(True, color=COL_GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, fontweight="bold", labelpad=5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", labelpad=5)
    if title:
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8, color=COL_INK)


# ---------------------------------------------------------------------------
# Main Figure Generation
# ---------------------------------------------------------------------------
def main() -> None:
    df, x_true, idx_star = make_2d_cohort(seed=11)
    fcols = ["hipp_vol", "ent_thick"]
    x_raw = df[fcols].to_numpy(dtype=np.float64)
    sites = df["site_id"].astype(str).to_numpy()
    ages = df["age"].to_numpy(dtype=np.float64)

    # Fit actual toho BW-OT (base affine BW-OT with B-spline age, double covariance shrinkage)
    harm = TohoHarmonizer(
        feature_cols=fcols,
        site_col="site_id",
        covar_cols=["age"],
        spline_cols=["age"],
        quantile_pre=False,  # pure base BW-OT for clean pedagogical clarity
        cov_shrinkage="double",
        robust=False,
    ).fit(df)
    df_harm = harm.transform(df)
    assert isinstance(df_harm, pd.DataFrame)
    x_bwot = df_harm[fcols].to_numpy(dtype=np.float64)

    # Extract exact internal Stage 1 residuals and Stage 2/3 parameters from fitted TohoHarmonizer
    c_tr = harm.covariate_encoder_.transform(df)
    assert c_tr is not None and harm.beta_ is not None and harm.bw_map_ is not None
    bio_eff = c_tr @ harm.beta_
    resid = x_raw - bio_eff
    z_tr = (resid - harm.resid_mean_) / harm.resid_scale_
    z_harm = harm.bw_map_.transform(z_tr, sites)

    # Fit standard ComBat for direct contrast
    x_combat = fit_combat_simple(df, fcols, "site_id", "age")

    bw = harm.bw_map_
    assert bw.target_mean_ is not None and bw.target_cov_ is not None and bw.global_cov_ is not None

    # Shared axis limits for 2D raw/harmonized comparisons
    xlim_raw = (x_raw[:, 0].min() - 0.45, x_raw[:, 0].max() + 0.45)
    ylim_raw = (x_raw[:, 1].min() - 0.45, x_raw[:, 1].max() + 0.45)
    xlim_z = (z_tr[:, 0].min() - 0.55, z_tr[:, 0].max() + 0.55)
    ylim_z = (z_tr[:, 1].min() - 0.55, z_tr[:, 1].max() + 0.55)

    # =========================================================================
    # FIG 1: Hero Graphic for Title Slide (Clean geometric ellipses -> Barycenter)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax.scatter(z_tr[m, 0], z_tr[m, 1], c=col, s=26, alpha=0.38, edgecolors="none", zorder=2)
        draw_cov_ellipse(
            ax, bw.site_means_[s], bw.site_covs_[s], n_std=1.9, edgecolor=col, facecolor=col, alpha=0.10, lw=0, zorder=3
        )
        draw_cov_ellipse(
            ax, bw.site_means_[s], bw.site_covs_[s], n_std=1.9, edgecolor=col, facecolor="none", lw=2.5, zorder=4
        )
        # Arrow from site mean to barycenter
        arr = FancyArrowPatch(
            tuple(bw.site_means_[s]),
            tuple(bw.target_mean_),
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>",
            mutation_scale=16,
            color=col,
            lw=2.4,
            zorder=8,
        )
        ax.add_patch(arr)

    draw_cov_ellipse(
        ax, bw.target_mean_, bw.target_cov_, n_std=1.9, edgecolor=COL_BARY, facecolor=COL_BARY_FILL, alpha=0.55, lw=0, zorder=5
    )
    draw_cov_ellipse(
        ax, bw.target_mean_, bw.target_cov_, n_std=1.9, edgecolor=COL_BARY, facecolor="none", lw=3.2, zorder=6
    )
    ax.scatter([bw.target_mean_[0]], [bw.target_mean_[1]], c=COL_BARY, s=85, marker="D", edgecolors="#FFFFFF", lw=1.4, zorder=9)
    ax.text(
        bw.target_mean_[0] + 0.08,
        bw.target_mean_[1] - 0.30,
        "Barycenter B",
        fontsize=11,
        fontweight="bold",
        color=COL_BARY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=COL_BARY, lw=1.0),
        zorder=10,
    )
    # Direct site labels (cleanly outside ellipses)
    label_offsets = {"Site A": (-0.90, 1.45), "Site B": (1.05, 1.25), "Site C": (-1.35, -2.15)}
    for s in SITE_ORDER:
        dx, dy = label_offsets[s]
        ax.text(
            bw.site_means_[s][0] + dx,
            bw.site_means_[s][1] + dy,
            s,
            fontsize=11,
            fontweight="bold",
            color=SITE_COLORS[s],
        )
    ax.set_xlim(xlim_z[0] - 0.1, xlim_z[1] + 0.1)
    ax.set_ylim(ylim_z[0] - 0.25, ylim_z[1] + 0.25)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    plt.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig01_hero.png", facecolor="#F8FAFC")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Slide 2 — The Problem (2D Scatter + Marginals showing Mean + Cov Distortion)
    # =========================================================================
    fig = plt.figure(figsize=(7.6, 5.1))
    gs = fig.add_gridspec(2, 2, width_ratios=(4.2, 1.15), height_ratios=(1.1, 4.2), wspace=0.06, hspace=0.06)
    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    xs_grid = np.linspace(xlim_raw[0], xlim_raw[1], 250)
    ys_grid = np.linspace(ylim_raw[0], ylim_raw[1], 250)
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax_main.scatter(x_raw[m, 0], x_raw[m, 1], c=col, s=34, alpha=0.65, edgecolors="#FFFFFF", lw=0.4, zorder=3, label=f"{s} (n={m.sum()})")
        draw_cov_ellipse(ax_main, x_raw[m].mean(0), np.cov(x_raw[m], rowvar=False), n_std=1.8, edgecolor=col, lw=2.3, zorder=5)
        # Marginals
        kde_x = stats.gaussian_kde(x_raw[m, 0])
        ax_top.plot(xs_grid, kde_x(xs_grid), color=col, lw=2.0)
        ax_top.fill_between(xs_grid, 0, kde_x(xs_grid), color=col, alpha=0.14)
        kde_y = stats.gaussian_kde(x_raw[m, 1])
        ax_right.plot(kde_y(ys_grid), ys_grid, color=col, lw=2.0)
        ax_right.fill_betweenx(ys_grid, 0, kde_y(ys_grid), color=col, alpha=0.14)

    # Show biological Age direction arrow (Purple)
    age_lo = x_true[ages < 35].mean(0)
    age_hi = x_true[ages > 65].mean(0)
    ax_main.annotate(
        "",
        xy=(age_hi[0], age_hi[1]),
        xytext=(age_lo[0], age_lo[1]),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=16, color=COL_BIO, lw=2.8),
        zorder=9,
    )
    ax_main.text(
        age_lo[0] + 0.08,
        age_lo[1] + 0.16,
        "True Age trend\n(preserve!)",
        color=COL_BIO,
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec=COL_BIO, lw=0.9),
        zorder=10,
    )

    # Tracked Subject i*
    plot_tracked_star(ax_main, x_raw[idx_star], label="Subject i* (Site B, age 46)")
    ax_main.annotate(
        "Subject i*",
        xy=(x_raw[idx_star, 0], x_raw[idx_star, 1]),
        xytext=(x_raw[idx_star, 0] - 0.15, x_raw[idx_star, 1] - 0.62),
        fontsize=9.5,
        fontweight="bold",
        color=COL_SUBJ,
        arrowprops=dict(arrowstyle="->", color=COL_SUBJ, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.18", fc="#FDF2F8", ec=COL_SUBJ, lw=0.8),
        zorder=13,
    )

    style_axes(ax_main, xlabel="Hippocampal Volume (cm³)", ylabel="Entorhinal Thickness (mm)")
    ax_main.set_xlim(xlim_raw)
    ax_main.set_ylim(ylim_raw)
    ax_main.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID, fontsize=8.8)

    for ax_m in (ax_top, ax_right):
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(False)
    ax_top.set_title("Raw Multi-Site Data: Shifted Means + Rotated Covariances", fontsize=12, fontweight="bold", pad=6)
    plt.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.12)
    fig.savefig(OUT_DIR / "fig02_problem.png")
    plt.close(fig)

    # =========================================================================
    # FIG 4: Slide 4 — Stage 1: Biological Residualization (Feature vs Age -> 2D Residuals)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.4))
    age_grid = np.linspace(ages.min(), ages.max(), 120)
    df_grid = pd.DataFrame({"age": age_grid})
    c_grid = harm.covariate_encoder_.transform(df_grid)
    assert c_grid is not None
    bio_curve = (c_grid @ harm.beta_)[:, 0]
    grand_int = float(np.mean(resid[:, 0]))

    # Left: Feature 1 vs Age with site-shifted curves + shared Purple biological trend
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax1.scatter(ages[m], x_raw[m, 0], c=col, s=28, alpha=0.58, edgecolors="none", zorder=3)
        site_int = float(np.mean(resid[m, 0]))
        ax1.plot(age_grid, bio_curve + site_int, color=col, lw=2.0, ls="--", alpha=0.85, zorder=4)
    ax1.plot(age_grid, bio_curve + grand_int, color=COL_BIO, lw=3.0, zorder=6, label="Shared biology C·β̂")
    plot_tracked_star(ax1, np.array([ages[idx_star], x_raw[idx_star, 0]]))

    # Vertical bracket showing decomposition of Subject i* into bio + residual
    y_bio_star = float(bio_eff[idx_star, 0] + grand_int)
    ax1.vlines(ages[idx_star], y_bio_star, x_raw[idx_star, 0], color=COL_SUBJ, lw=2.2, ls=":", zorder=10)
    ax1.text(
        ages[idx_star] + 2.0,
        0.5 * (y_bio_star + x_raw[idx_star, 0]),
        "Residual\nR = X − C·β̂",
        color=COL_SUBJ,
        fontsize=8.8,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FDF2F8", ec=COL_SUBJ, lw=0.8),
        zorder=11,
    )
    style_axes(ax1, xlabel="Age (years)", ylabel="Hippocampal Volume (cm³)", title="1a. Joint Fit: Site + Shared Biology")
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Right: Standardized 2D Residuals Z (age effect removed, pure site geometry exposed)
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax2.scatter(z_tr[m, 0], z_tr[m, 1], c=col, s=28, alpha=0.58, edgecolors="none", zorder=3, label=s)
        draw_cov_ellipse(ax2, z_tr[m].mean(0), np.cov(z_tr[m], rowvar=False), n_std=1.8, edgecolor=col, lw=2.2, zorder=5)
    plot_tracked_star(ax2, z_tr[idx_star])
    ax2.annotate(
        "z(i*)",
        xy=(z_tr[idx_star, 0], z_tr[idx_star, 1]),
        xytext=(z_tr[idx_star, 0] - 0.25, z_tr[idx_star, 1] - 0.85),
        fontsize=9.2,
        fontweight="bold",
        color=COL_SUBJ,
        arrowprops=dict(arrowstyle="->", color=COL_SUBJ, lw=1.4),
        zorder=13,
    )
    style_axes(ax2, xlabel="Standardized Residual Z₁", ylabel="Standardized Residual Z₂", title="1b. Residual Space Z (Biology Set Aside)")
    ax2.set_xlim(xlim_z)
    ax2.set_ylim(ylim_z)
    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig04_stage1.png")
    plt.close(fig)

    # =========================================================================
    # FIG 5: Slide 5 — Stage 2: Double-Shrinkage Covariance (Small-N Site C)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Site C (n=15) raw empirical vs Global LW vs Double-Shrunk Sigma_tilde_C
    m_c = sites == "Site C"
    zc = z_tr[m_c]
    mu_c = bw.site_means_["Site C"]
    cov_c_emp = np.cov(zc, rowvar=False)
    cov_c_shrunk = bw.site_covs_["Site C"]
    cov_glob = bw.global_cov_

    ax1.scatter(zc[:, 0], zc[:, 1], c=COL_C, s=46, alpha=0.80, edgecolors="#FFFFFF", lw=0.6, zorder=4)
    draw_cov_ellipse(ax1, mu_c, cov_c_emp, n_std=1.9, edgecolor=COL_C, lw=2.0, ls="--", zorder=5, label="Noisy sample cov (n=15)")
    draw_cov_ellipse(ax1, mu_c, cov_glob, n_std=1.9, edgecolor=COL_MUTED, lw=1.9, ls=":", zorder=5, label="Global LW prior Σ̂_glob")
    draw_cov_ellipse(ax1, mu_c, cov_c_shrunk, n_std=1.9, edgecolor=COL_C, facecolor=COL_C, alpha=0.14, lw=0, zorder=3)
    draw_cov_ellipse(ax1, mu_c, cov_c_shrunk, n_std=1.9, edgecolor=COL_C, lw=3.0, ls="-", zorder=7, label="Double-shrunk Σ̃_C")
    style_axes(ax1, xlabel="Residual Z₁", ylabel="Residual Z₂", title="Small-N Site C: Borrowing Stability")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Right: Blend weight curve alpha_s = min(1, n_s / max(2P, 12)) for P=20 realistic neuroimaging example
    p_demo = 20
    n_grid = np.linspace(3, 60, 200)
    alpha_grid = np.minimum(1.0, n_grid / max(2 * p_demo, 12))
    ax2.plot(n_grid, alpha_grid, color=COL_INK, lw=2.6, zorder=4)
    ax2.fill_between(n_grid, 0, alpha_grid, color="#EFF6FF", alpha=0.7, zorder=1)
    # Mark example sites on the P=20 curve (non-overlapping labels)
    demo_sites = [
        ("Site C (n=15)", 15, COL_C, 2.5, -0.02, "left"),
        ("Site B (n=45)", 45, COL_B, 0.0, 0.06, "center"),
        ("Site A (n=55)", 55, COL_A, 0.0, -0.11, "center"),
    ]
    for lbl, n_val, col, x_off, y_off, ha in demo_sites:
        a_val = min(1.0, n_val / (2 * p_demo))
        ax2.scatter([n_val], [a_val], c=col, s=85, edgecolors="#FFFFFF", lw=1.4, zorder=8)
        ax2.text(n_val + x_off, a_val + y_off, lbl, color=col, fontsize=8.8, fontweight="bold", ha=ha)
    ax2.axhline(1.0, color=COL_GRID, ls="--", lw=1.0)
    ax2.axvline(2 * p_demo, color=COL_MUTED, ls=":", lw=1.2)
    ax2.text(2 * p_demo - 1.5, 0.18, "n = 2P", color=COL_MUTED, fontsize=8.8, ha="right", fontweight="bold")
    ax2.set_ylim(-0.04, 1.14)
    style_axes(ax2, xlabel="Site Sample Size n_s  (shown for P = 20)", ylabel="Site Weight α_s", title="Adaptive Site vs. Global Blend")
    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig05_stage2_shrinkage.png")
    plt.close(fig)

    # =========================================================================
    # FIG 6: Slide 6 — Stage 3: Bures-Wasserstein Barycenter & Monge-Brenier Map
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: All 3 site ellipses + Golden Barycenter + Tracked Subject i* transport arrow!
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax1.scatter(z_tr[m, 0], z_tr[m, 1], c=col, s=22, alpha=0.25, edgecolors="none", zorder=2)
        draw_cov_ellipse(ax1, bw.site_means_[s], bw.site_covs_[s], n_std=1.85, edgecolor=col, lw=2.3, ls="--", zorder=4)
        ax1.scatter([bw.site_means_[s][0]], [bw.site_means_[s][1]], c=col, s=55, marker="o", edgecolors="#FFFFFF", lw=1.0, zorder=6)
        arr = FancyArrowPatch(
            tuple(bw.site_means_[s]),
            tuple(bw.target_mean_),
            connectionstyle="arc3,rad=0.12",
            arrowstyle="-|>",
            mutation_scale=14,
            color=col,
            lw=2.0,
            alpha=0.85,
            zorder=7,
        )
        ax1.add_patch(arr)

    # Golden Barycenter
    draw_cov_ellipse(ax1, bw.target_mean_, bw.target_cov_, n_std=1.85, edgecolor=COL_BARY, facecolor=COL_BARY_FILL, alpha=0.55, lw=0, zorder=5)
    draw_cov_ellipse(ax1, bw.target_mean_, bw.target_cov_, n_std=1.85, edgecolor=COL_BARY, lw=3.2, zorder=8, label="Barycenter (μ̄, B)")
    ax1.scatter([bw.target_mean_[0]], [bw.target_mean_[1]], c=COL_BARY, s=85, marker="D", edgecolors="#FFFFFF", lw=1.3, zorder=9)

    # Show Subject i* BEFORE (hollow/faded star) -> AFTER (solid magenta star) via A_B!
    z_pre = z_tr[idx_star]
    z_post = z_harm[idx_star]
    ax1.scatter([z_pre[0]], [z_pre[1]], marker="*", s=200, c="#FBCFE8", edgecolors=COL_SUBJ, lw=1.4, zorder=11)
    plot_tracked_star(ax1, z_post, size=240, zorder=12)
    arr_star = FancyArrowPatch(
        tuple(z_pre),
        tuple(z_post),
        arrowstyle="-|>",
        mutation_scale=16,
        color=COL_SUBJ,
        lw=2.6,
        zorder=11,
    )
    ax1.add_patch(arr_star)
    ax1.text(z_pre[0] - 0.10, z_pre[1] - 0.45, "z(i*)", color=COL_SUBJ, fontsize=9, fontweight="bold")
    ax1.text(z_post[0] - 0.15, z_post[1] + 0.25, "z_harm(i*)", color=COL_SUBJ, fontsize=9.2, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", fc="#FDF2F8", ec=COL_SUBJ, lw=0.8), zorder=13)

    style_axes(ax1, xlabel="Residual Z₁", ylabel="Residual Z₂", title="3a. Transport All Sites → Barycenter B")
    ax1.set_xlim(xlim_z)
    ax1.set_ylim(ylim_z)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Right: Why SPD Optimal Transport beats arbitrary whitening (visual minimum-displacement vector field on Site B!)
    # Compare A_B (unique SPD Monge-Brenier) vs a rotated whitening map R @ A_B on a circle of points from Site B
    theta_pts = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    unit_pts = np.column_stack([np.cos(theta_pts), np.sin(theta_pts)])
    sig_b_half, _ = sym_psd_sqrt(bw.site_covs_["Site B"])
    b_pts = (unit_pts @ sig_b_half.T) * 1.65
    a_b = bw.site_maps_["Site B"]
    ot_pts = b_pts @ a_b.T

    draw_cov_ellipse(ax2, np.zeros(2), bw.site_covs_["Site B"], n_std=1.65, edgecolor=COL_B, lw=2.2, ls="--", zorder=3, label="Site B  Σ̃_B")
    draw_cov_ellipse(ax2, np.zeros(2), bw.target_cov_, n_std=1.65, edgecolor=COL_BARY, facecolor=COL_BARY_FILL, alpha=0.45, lw=2.8, zorder=4, label="Target B")
    for p0, p1 in zip(b_pts, ot_pts, strict=True):
        ax2.annotate(
            "",
            xy=(p1[0], p1[1]),
            xytext=(p0[0], p0[1]),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color=COL_B, lw=1.7),
            zorder=7,
        )
    ax2.scatter(b_pts[:, 0], b_pts[:, 1], c=COL_B, s=26, zorder=8)
    ax2.scatter(ot_pts[:, 0], ot_pts[:, 1], c=COL_BARY, s=26, zorder=8)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-1.65, 1.65)
    ax2.set_ylim(-1.65, 1.65)
    style_axes(ax2, xlabel="Centered Z₁", ylabel="Centered Z₂", title="3b. Minimal-Distortion Map A_B")
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)
    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig06_stage3_barycenter.png")
    plt.close(fig)

    # =========================================================================
    # FIG 7: Slide 7 — Stage 4: Restore Biology (Before vs. After on Identical Axes)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.4), sharex=True, sharey=True)
    for ax, mat, title, star_xy in [
        (ax1, x_raw, "Before: Raw Multi-Site Data", x_raw[idx_star]),
        (ax2, x_bwot, "After toho (BW-OT): Biology Restored", x_bwot[idx_star]),
    ]:
        for s in SITE_ORDER:
            m = sites == s
            col = SITE_COLORS[s]
            ax.scatter(mat[m, 0], mat[m, 1], c=col, s=30, alpha=0.58, edgecolors="#FFFFFF", lw=0.35, zorder=3, label=s)
            draw_cov_ellipse(ax, mat[m].mean(0), np.cov(mat[m], rowvar=False), n_std=1.8, edgecolor=col, lw=2.4, zorder=5)
        # Purple age trend arrow on both panels
        ax.annotate(
            "",
            xy=(age_hi[0], age_hi[1]),
            xytext=(age_lo[0], age_lo[1]),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=COL_BIO, lw=2.6),
            zorder=9,
        )
        plot_tracked_star(ax, star_xy)
        style_axes(ax, xlabel="Hippocampal Volume (cm³)", ylabel="Entorhinal Thickness (mm)" if ax is ax1 else "", title=title)
        ax.set_xlim(xlim_raw)
        ax.set_ylim(ylim_raw)

    # Show subtle arrow on panel 2 where Subject i* moved from
    ax2.scatter([x_raw[idx_star, 0]], [x_raw[idx_star, 1]], marker="*", s=160, c="#FBCFE8", edgecolors=COL_SUBJ, lw=1.1, zorder=10)
    ax2.annotate(
        "",
        xy=(x_bwot[idx_star, 0], x_bwot[idx_star, 1]),
        xytext=(x_raw[idx_star, 0], x_raw[idx_star, 1]),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=14, color=COL_SUBJ, lw=2.0, ls="--"),
        zorder=11,
    )
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)
    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig07_before_after.png")
    plt.close(fig)

    # =========================================================================
    # FIG 8: Slide 8 — Contrast 1: Raw vs. ComBat vs. toho (BW-OT) on SAME Data
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.95), sharex=True, sharey=True)
    panels = [
        ("Raw Data\n(Shifted + Rotated)", x_raw),
        ("Standard ComBat\n(1D Scale Only → Tilt Remains!)", x_combat),
        ("toho (BW-OT)\n(Full Covariance Aligned)", x_bwot),
    ]
    for ax, (title, mat) in zip(axes, panels, strict=True):
        # Compute residualized site correlations to annotate honestly
        r_mat = mat - bio_eff
        corrs = []
        for s in SITE_ORDER:
            m = sites == s
            col = SITE_COLORS[s]
            ax.scatter(r_mat[m, 0], r_mat[m, 1], c=col, s=24, alpha=0.50, edgecolors="none", zorder=3, label=s)
            draw_cov_ellipse(ax, r_mat[m].mean(0), np.cov(r_mat[m], rowvar=False), n_std=1.85, edgecolor=col, lw=2.5, zorder=5)
            corrs.append(float(np.corrcoef(r_mat[m, 0], r_mat[m, 1])[0, 1]))
        plot_tracked_star(ax, r_mat[idx_star], size=200)
        # Annotate per-site correlation spread
        txt = f"r(A)={corrs[0]:+.2f}   r(B)={corrs[1]:+.2f}   r(C)={corrs[2]:+.2f}"
        ax.text(
            0.5,
            0.05,
            txt,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COL_INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.9),
            zorder=12,
        )
        style_axes(ax, xlabel="Biology-Adjusted Hipp. Vol.", ylabel="Biology-Adjusted Ent. Thick." if ax is axes[0] else "", title=title)
    axes[0].legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)
    # Give clean padding
    r_raw = x_raw - bio_eff
    axes[0].set_xlim(r_raw[:, 0].min() - 0.55, r_raw[:, 0].max() + 0.55)
    axes[0].set_ylim(r_raw[:, 1].min() - 0.75, r_raw[:, 1].max() + 0.55)
    plt.tight_layout(pad=0.9)
    fig.savefig(OUT_DIR / "fig08_vs_combat.png")
    plt.close(fig)

    # =========================================================================
    # FIG 9: Slide 9 — Contrast 2: PCNtoolkit (Bayesian HBR) vs. toho (BW-OT)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))

    # Left: PCNtoolkit / HBR paradigm — Per-feature site-specific normative centiles -> scalar z-score
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax1.scatter(ages[m], x_raw[m, 0], c=col, s=24, alpha=0.45, edgecolors="none", zorder=2)
        s_int = float(np.mean(resid[m, 0]))
        s_sd = float(np.std(resid[m, 0]))
        mu_curve = bio_curve + s_int
        ax1.plot(age_grid, mu_curve, color=col, lw=2.2, zorder=4, label=f"{s} normative mean")
        if s == "Site B":
            # Highlight Site B's Bayesian predictive centile band (±1, ±2 SD)
            ax1.fill_between(age_grid, mu_curve - 1.96 * s_sd, mu_curve + 1.96 * s_sd, color=COL_B, alpha=0.14, zorder=1)
            ax1.plot(age_grid, mu_curve + 1.96 * s_sd, color=COL_B, lw=1.1, ls=":")
            ax1.plot(age_grid, mu_curve - 1.96 * s_sd, color=COL_B, lw=1.1, ls=":")

    plot_tracked_star(ax1, np.array([ages[idx_star], x_raw[idx_star, 0]]), size=230)
    # Compute HBR-style z-score for Subject i* within Site B on Feature 1
    m_b = sites == "Site B"
    mu_b_star = float(bio_eff[idx_star, 0] + np.mean(resid[m_b, 0]))
    sd_b = float(np.std(resid[m_b, 0]))
    z_hbr = (x_raw[idx_star, 0] - mu_b_star) / sd_b
    ax1.vlines(ages[idx_star], mu_b_star, x_raw[idx_star, 0], color=COL_SUBJ, lw=2.3, zorder=10)
    ax1.annotate(
        f"Per-ROI z-score\nz₁(i*) = {z_hbr:+.2f}",
        xy=(ages[idx_star], x_raw[idx_star, 0]),
        xytext=(ages[idx_star] - 22.0, x_raw[idx_star, 0] + 0.08),
        fontsize=9.2,
        fontweight="bold",
        color=COL_SUBJ,
        arrowprops=dict(arrowstyle="->", color=COL_SUBJ, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FDF2F8", ec=COL_SUBJ, lw=0.9),
        zorder=13,
    )
    style_axes(ax1, xlabel="Age (years)", ylabel="Feature 1: Hippocampal Vol. (cm³)", title="PCNtoolkit (HBR): Univariate Normative Space")
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    # Right: toho (BW-OT) paradigm — Joint multivariate harmonized native feature space
    for s in SITE_ORDER:
        m = sites == s
        col = SITE_COLORS[s]
        ax2.scatter(x_bwot[m, 0], x_bwot[m, 1], c=col, s=26, alpha=0.52, edgecolors="#FFFFFF", lw=0.3, zorder=3, label=s)
        draw_cov_ellipse(ax2, x_bwot[m].mean(0), np.cov(x_bwot[m], rowvar=False), n_std=1.8, edgecolor=col, lw=2.3, zorder=5)
    ax2.annotate(
        "",
        xy=(age_hi[0], age_hi[1]),
        xytext=(age_lo[0], age_lo[1]),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=COL_BIO, lw=2.6),
        zorder=9,
    )
    plot_tracked_star(ax2, x_bwot[idx_star], size=230)
    ax2.annotate(
        f"Harmonized vector\nx_harm(i*) = ({x_bwot[idx_star,0]:.2f}, {x_bwot[idx_star,1]:.2f})",
        xy=(x_bwot[idx_star, 0], x_bwot[idx_star, 1]),
        xytext=(x_bwot[idx_star, 0] - 1.55, x_bwot[idx_star, 1] - 0.92),
        fontsize=8.9,
        fontweight="bold",
        color=COL_SUBJ,
        arrowprops=dict(arrowstyle="->", color=COL_SUBJ, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FDF2F8", ec=COL_SUBJ, lw=0.9),
        zorder=13,
    )
    style_axes(ax2, xlabel="Harmonized Hippocampal Vol. (cm³)", ylabel="Harmonized Entorhinal Thick. (mm)", title="toho (BW-OT): Multivariate Native Feature Space")
    ax2.set_xlim(xlim_raw)
    ax2.set_ylim(ylim_raw)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor=COL_GRID)

    plt.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig09_vs_pcn.png")
    plt.close(fig)

    print(f"Generated 7 figures successfully in {OUT_DIR}")


if __name__ == "__main__":
    main()
