"""Diagnostic visualization suite for inspecting `toho` harmonization impact on real and simulated data.

Requires the optional `matplotlib` dependency (`pip install "toho[plot]"`). All scatter- and
trajectory-based plots share a flexible aesthetic mapper supporting arbitrary `color_by`,
`shape_by`, and `size_by` mappings (either DataFrame column names or external 1D arrays such as
ground-truth patient outlier flags, Mahalanobis distances, or per-row transport displacements)
and optional ground-truth `x_true` comparison panels for `SimulatedCohort` data.

Public Plotting Functions
-------------------------
- `plot_pca_alignment`: Raw vs. harmonized (vs. optional ground truth) PC1–PC2 scatter with
  per-site 1-SD covariance ellipses.
- `plot_feature_impact`: Per-feature site `eta^2` dumbbell reduction and transport displacement
  vs. site-removal / ground-truth `R^2` scatter.
- `plot_covariance_and_maps`: Pairwise site covariance Frobenius distance heatmaps (raw vs.
  harmonized) and Monge-Brenier transport map `A_s - I` visualization.
- `plot_covariate_trajectory`: Raw vs. harmonized feature vs. biological covariate scatter with
  smooth mean and `+/- 1 SD` heteroscedastic envelopes.
- `plot_longitudinal_trajectories`: Raw vs. harmonized repeated-measures spaghetti plot
  highlighting scanner switches/upgrades and individual slope preservation.
- `plot_harmonization_report`: Multi-panel visual audit dashboard combining the key diagnostics.
- `plot_simulated_cohort_comparison`: One-line helper taking a `SimulatedCohort` directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from toho.covariates import CovariateDesignEncoder, fit_covariate_effects
from toho.diagnostics import _EPS

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from toho.estimator import TohoHarmonizer
    from toho.simulation import SimulatedCohort

_DEFAULT_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">")
_DEFAULT_PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#e377c2",
    "#8c564b",
    "#bcbd22",
    "#393b79",
)


def _import_matplotlib() -> tuple[Any, Any, Any]:
    """Lazily import `matplotlib.pyplot`, `Ellipse`, and `Line2D` with a clear install hint."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Ellipse
    except ImportError as exc:
        raise ImportError(
            "toho.plotting requires matplotlib. Install it with `pip install 'toho[plot]'`."
        ) from exc
    return (plt, Ellipse, Line2D)


def _resolve_aesthetic_vector(
    spec: str | Sequence[Any] | np.ndarray | pd.Series | None,
    df: pd.DataFrame,
    n_expected: int,
    name: str,
) -> tuple[np.ndarray | None, str | None]:
    """Resolve a column name or external 1D array into `(values_ndarray, label)`."""
    if spec is None:
        return (None, None)
    if isinstance(spec, str):
        if spec not in df.columns:
            raise ValueError(f"{name}={spec!r} was not found in DataFrame columns.")
        return (df[spec].to_numpy(), spec)
    arr = np.asarray(spec)
    if arr.ndim != 1 or len(arr) != n_expected:
        raise ValueError(
            f"{name} array must be 1D of length {n_expected}; got shape {arr.shape}."
        )
    label = spec.name if isinstance(spec, pd.Series) and spec.name is not None else name
    return (arr, str(label))


def _is_categorical_values(arr: np.ndarray, *, max_int_categories: int = 12) -> bool:
    """Return True if an aesthetic array should be mapped discretely rather than continuously."""
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        return True
    if arr.dtype.kind in ("U", "S", "O"):
        return True
    if np.issubdtype(arr.dtype, np.integer):
        return len(np.unique(arr)) <= max_int_categories
    return False


def _prepare_color_mapping(
    values: np.ndarray | None,
    *,
    palette: Sequence[Any] | Mapping[Any, Any] | None = None,
    cmap: str = "viridis",
) -> dict[str, Any]:
    """Build discrete or continuous color encoding metadata shared across panels."""
    plt, _, _ = _import_matplotlib()
    if values is None:
        return {"mode": "fixed", "color": _DEFAULT_PALETTE[0]}

    if _is_categorical_values(values):
        cats = sorted({str(v) for v in values})
        if isinstance(palette, Mapping):
            color_map = {c: palette.get(c, _DEFAULT_PALETTE[i % len(_DEFAULT_PALETTE)]) for i, c in enumerate(cats)}
        else:
            pal = list(palette) if palette is not None else list(_DEFAULT_PALETTE)
            color_map = {c: pal[i % len(pal)] for i, c in enumerate(cats)}
        return {"mode": "categorical", "categories": cats, "color_map": color_map, "str_vals": values.astype(str)}

    num = np.asarray(values, dtype=np.float64)
    vmin = float(np.nanmin(num)) if len(num) > 0 else 0.0
    vmax = float(np.nanmax(num)) if len(num) > 0 else 1.0
    if vmax - vmin <= _EPS:
        vmax = vmin + 1.0
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)
    return {"mode": "continuous", "values": num, "norm": norm, "cmap": cmap_obj, "vmin": vmin, "vmax": vmax}


def _prepare_shape_mapping(
    values: np.ndarray | None,
    *,
    markers: Sequence[str] | Mapping[Any, str] | None = None,
) -> dict[str, Any]:
    """Build discrete marker shape mapping shared across panels."""
    if values is None:
        return {"mode": "fixed", "marker": "o"}
    str_vals = values.astype(str)
    cats = sorted(set(str_vals.tolist()))
    if isinstance(markers, Mapping):
        marker_map = {c: markers.get(c, _DEFAULT_MARKERS[i % len(_DEFAULT_MARKERS)]) for i, c in enumerate(cats)}
    else:
        mk_list = list(markers) if markers is not None else list(_DEFAULT_MARKERS)
        marker_map = {c: mk_list[i % len(mk_list)] for i, c in enumerate(cats)}
    return {"mode": "categorical", "categories": cats, "marker_map": marker_map, "str_vals": str_vals}


def _prepare_size_mapping(
    spec: str | Sequence[Any] | np.ndarray | pd.Series | float | None,
    df: pd.DataFrame,
    n_expected: int,
    *,
    point_size: float = 36.0,
    size_range: tuple[float, float] = (20.0, 120.0),
) -> tuple[np.ndarray, dict[str, Any], str | None]:
    """Build per-point marker area array and legend metadata for `size_by`."""
    if spec is None:
        return (np.full(n_expected, float(point_size), dtype=np.float64), {"mode": "fixed"}, None)
    if isinstance(spec, bool):
        raise TypeError("size_by cannot be a scalar boolean; pass a column name, numeric scalar, or 1D array.")
    if isinstance(spec, (int, float, np.number)):
        return (np.full(n_expected, float(spec), dtype=np.float64), {"mode": "fixed"}, None)

    vals, label = _resolve_aesthetic_vector(spec, df, n_expected, "size_by")
    assert vals is not None
    lo_s, hi_s = float(size_range[0]), float(size_range[1])

    if _is_categorical_values(vals):
        str_vals = vals.astype(str)
        cats = sorted(set(str_vals.tolist()))
        levels = np.linspace(lo_s, hi_s, max(len(cats), 1))
        s_map = {c: float(levels[i]) for i, c in enumerate(cats)}
        sizes = np.array([s_map[v] for v in str_vals], dtype=np.float64)
        return (sizes, {"mode": "categorical", "categories": cats, "size_map": s_map}, label)

    num = np.asarray(vals, dtype=np.float64)
    vmin = float(np.nanmin(num)) if len(num) > 0 else 0.0
    vmax = float(np.nanmax(num)) if len(num) > 0 else 1.0
    if vmax - vmin <= _EPS:
        sizes = np.full(n_expected, 0.5 * (lo_s + hi_s), dtype=np.float64)
        ticks = [vmin]
        tick_sizes = [0.5 * (lo_s + hi_s)]
    else:
        scaled = np.clip((num - vmin) / (vmax - vmin), 0.0, 1.0)
        sizes = lo_s + scaled * (hi_s - lo_s)
        ticks = [vmin, 0.5 * (vmin + vmax), vmax]
        tick_sizes = [lo_s, 0.5 * (lo_s + hi_s), hi_s]
    return (sizes, {"mode": "continuous", "ticks": ticks, "tick_sizes": tick_sizes}, label)


def _scatter_with_aesthetics(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    color_info: dict[str, Any],
    shape_info: dict[str, Any],
    sizes: np.ndarray,
    alpha: float = 0.78,
    edgecolors: str = "white",
    linewidths: float = 0.4,
) -> Any:
    """Render a scatter plot supporting arbitrary combined color, marker shape, and size mappings."""
    last_mappable: Any = None
    if shape_info["mode"] == "fixed":
        marker_groups: list[tuple[str, np.ndarray]] = [
            (str(shape_info["marker"]), np.ones(len(x), dtype=bool))
        ]
    else:
        marker_groups = [
            (str(shape_info["marker_map"][c]), shape_info["str_vals"] == c)
            for c in shape_info["categories"]
        ]

    for mk, mask in marker_groups:
        if not np.any(mask):
            continue
        if color_info["mode"] == "fixed":
            ax.scatter(
                x[mask],
                y[mask],
                s=sizes[mask],
                c=color_info["color"],
                marker=mk,
                alpha=alpha,
                edgecolors=edgecolors,
                linewidths=linewidths,
            )
        elif color_info["mode"] == "categorical":
            cols = [color_info["color_map"][v] for v in color_info["str_vals"][mask]]
            ax.scatter(
                x[mask],
                y[mask],
                s=sizes[mask],
                c=cols,
                marker=mk,
                alpha=alpha,
                edgecolors=edgecolors,
                linewidths=linewidths,
            )
        else:
            last_mappable = ax.scatter(
                x[mask],
                y[mask],
                s=sizes[mask],
                c=color_info["values"][mask],
                cmap=color_info["cmap"],
                norm=color_info["norm"],
                marker=mk,
                alpha=alpha,
                edgecolors=edgecolors,
                linewidths=linewidths,
            )
    return last_mappable


def _attach_aesthetic_legends(
    fig: Figure,
    ax_anchor: Axes,
    *,
    color_info: dict[str, Any],
    color_label: str | None,
    shape_info: dict[str, Any],
    shape_label: str | None,
    size_info: dict[str, Any],
    size_label: str | None,
    mappable: Any = None,
) -> None:
    """Attach non-overlapping color, shape, and size legends (or colorbar) to the right of `ax_anchor`."""
    _, _, Line2D = _import_matplotlib()

    if color_info["mode"] == "continuous" and mappable is not None:
        cbar = fig.colorbar(mappable, ax=ax_anchor, fraction=0.046, pad=0.04)
        if color_label:
            cbar.set_label(color_label, fontsize=9)

    handles: list[Any] = []
    if color_info["mode"] == "categorical":
        if color_label:
            handles.append(Line2D([], [], linestyle="none", marker="", label=f"[{color_label}]"))
        for c in color_info["categories"]:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markersize=6.5,
                    markerfacecolor=color_info["color_map"][c],
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    label=str(c),
                )
            )

    if shape_info["mode"] == "categorical":
        if shape_label:
            handles.append(Line2D([], [], linestyle="none", marker="", label=f"[{shape_label}]"))
        for c in shape_info["categories"]:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker=shape_info["marker_map"][c],
                    markersize=6.5,
                    markerfacecolor="#555555",
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    label=str(c),
                )
            )

    if size_info["mode"] == "categorical":
        if size_label:
            handles.append(Line2D([], [], linestyle="none", marker="", label=f"[{size_label}]"))
        for c in size_info["categories"]:
            ms = float(np.sqrt(size_info["size_map"][c]))
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markersize=ms,
                    markerfacecolor="#777777",
                    markeredgecolor="white",
                    label=str(c),
                )
            )
    elif size_info["mode"] == "continuous":
        if size_label:
            handles.append(Line2D([], [], linestyle="none", marker="", label=f"[{size_label}]"))
        for val, s_area in zip(size_info["ticks"], size_info["tick_sizes"], strict=True):
            ms = float(np.sqrt(s_area))
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markersize=ms,
                    markerfacecolor="#777777",
                    markeredgecolor="white",
                    label=f"{val:.2g}",
                )
            )

    if handles:
        pad_x = 1.24 if color_info["mode"] == "continuous" else 1.03
        ax_anchor.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(pad_x, 1.0),
            frameon=True,
            framealpha=0.92,
            fontsize=8,
            borderpad=0.5,
            handletextpad=0.5,
        )


def _draw_cov_ellipse(
    ax: Axes,
    pts_2d: np.ndarray,
    *,
    color: Any,
    n_std: float = 1.5,
    linewidth: float = 1.6,
) -> None:
    """Draw a 2D covariance confidence ellipse for a site cluster on `ax`."""
    if pts_2d.shape[0] < 3:
        return
    _, Ellipse, _ = _import_matplotlib()
    mean = np.mean(pts_2d, axis=0)
    cov = np.cov(pts_2d, rowvar=False)
    evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
    evals = np.maximum(evals, 1e-8)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    angle = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    width = 2.0 * n_std * float(np.sqrt(evals[0]))
    height = 2.0 * n_std * float(np.sqrt(evals[1]))
    ell = Ellipse(
        xy=(float(mean[0]), float(mean[1])),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=linewidth,
        linestyle="-",
        alpha=0.85,
    )
    ax.add_patch(ell)


def _per_feature_site_eta2(x: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Return one-way ANOVA site `eta^2` per feature (length `P`)."""
    grand_mean = np.mean(x, axis=0)
    ss_tot = np.sum((x - grand_mean) ** 2, axis=0)
    ss_bet = np.zeros(x.shape[1], dtype=np.float64)
    for s in np.unique(sites):
        m = sites == s
        n_s = int(np.sum(m))
        if n_s > 0:
            mu_s = np.mean(x[m], axis=0)
            ss_bet += float(n_s) * (mu_s - grand_mean) ** 2
    out = np.zeros(x.shape[1], dtype=np.float64)
    valid = ss_tot > _EPS
    out[valid] = ss_bet[valid] / ss_tot[valid]
    return out


def _pairwise_site_cov_frob_matrix(
    x: np.ndarray,
    sites: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Return `(sorted_site_names, S x S pairwise covariance Frobenius distance matrix)`."""
    uniq = sorted(np.unique(sites).tolist())
    centered = [x[sites == s] - np.mean(x[sites == s], axis=0, keepdims=True) for s in uniq if int(np.sum(sites == s)) >= 2]
    if centered:
        sd_w = np.std(np.vstack(centered), axis=0)
        sd_w = np.where(sd_w > _EPS, sd_w, 1.0)
    else:
        sd_w = np.ones(x.shape[1], dtype=np.float64)
    z = x / sd_w

    covs: dict[str, np.ndarray | None] = {}
    for s in uniq:
        xs = z[sites == s]
        covs[s] = np.atleast_2d(np.cov(xs, rowvar=False)) if xs.shape[0] >= 3 else None

    mat = np.zeros((len(uniq), len(uniq)), dtype=np.float64)
    for i, si in enumerate(uniq):
        for j, sj in enumerate(uniq):
            ci, cj = covs[si], covs[sj]
            if i != j and ci is not None and cj is not None:
                mat[i, j] = float(np.linalg.norm(ci - cj, ord="fro"))
    return (uniq, mat)


def _save_if_requested(fig: Any, save_path: str | Path | None, dpi: int = 160) -> Figure:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return cast("Figure", fig)


def plot_pca_alignment(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    color_by: str | Sequence[Any] | np.ndarray | None = None,
    shape_by: str | Sequence[Any] | np.ndarray | None = None,
    size_by: str | Sequence[Any] | np.ndarray | float | None = None,
    color_label: str | None = None,
    shape_label: str | None = None,
    size_label: str | None = None,
    x_true: np.ndarray | None = None,
    show_ellipses: bool = True,
    shared_basis: bool = True,
    palette: Sequence[Any] | Mapping[Any, Any] | None = None,
    cmap: str = "viridis",
    markers: Sequence[str] | Mapping[Any, str] | None = None,
    point_size: float = 36.0,
    size_range: tuple[float, float] = (20.0, 120.0),
    alpha: float = 0.78,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot Raw vs. Harmonized (vs. optional Ground Truth) PC1–PC2 projections with site ellipses.

    Parameters
    ----------
    raw_df : DataFrame
        Un-harmonized input DataFrame containing `feature_cols`, `site_col`, and metadata columns.
    harm_df : DataFrame
        Harmonized DataFrame aligned row-for-row with `raw_df`.
    feature_cols : Sequence[str]
        Feature columns used to compute the 2D PCA projection.
    site_col : str, default="site_id"
        Column identifying site / batch membership (used for default coloring and ellipses).
    color_by : str or 1D array-like, optional
        Column name in `raw_df` or arbitrary 1D array controlling point colors (defaults to
        `site_col`). Supports both categorical (discrete legend) and continuous (colorbar) values.
    shape_by : str or 1D array-like, optional
        Column name or arbitrary 1D categorical array controlling point marker shapes.
    size_by : str, 1D array-like, or float, optional
        Column name, arbitrary 1D array, or scalar controlling marker areas.
    x_true : ndarray of shape (n_samples, n_features), optional
        Optional biological ground-truth feature matrix (e.g., `SimulatedCohort.x_true_test`);
        when provided, renders a 3rd Ground Truth reference panel.
    show_ellipses : bool, default=True
        Draw 1.5-SD per-site covariance ellipses on each panel.
    shared_basis : bool, default=True
        Project all panels onto the same standardized PCA basis (fitted on `harm_df`) so shifts
        and rotations are directly comparable in one coordinate system.
    save_path : str or Path, optional
        Optional output path (`.png`, `.pdf`, `.svg`) to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated figure object.
    """
    plt, _, _ = _import_matplotlib()
    fcols = list(feature_cols)
    x_raw = raw_df[fcols].to_numpy(dtype=np.float64)
    x_harm = harm_df[fcols].to_numpy(dtype=np.float64)
    n_rows = len(raw_df)

    color_spec = site_col if color_by is None else color_by
    c_vals, c_label = _resolve_aesthetic_vector(color_spec, raw_df, n_rows, "color_by")
    s_vals, s_label = _resolve_aesthetic_vector(shape_by, raw_df, n_rows, "shape_by")
    sizes, sz_info, sz_label = _prepare_size_mapping(
        size_by, raw_df, n_rows, point_size=point_size, size_range=size_range
    )
    c_info = _prepare_color_mapping(c_vals, palette=palette, cmap=cmap)
    sh_info = _prepare_shape_mapping(s_vals, markers=markers)
    sites_arr = raw_df[site_col].astype(str).to_numpy()
    site_c_info = (
        c_info
        if (color_spec == site_col and c_info["mode"] == "categorical")
        else _prepare_color_mapping(sites_arr, palette=palette)
    )

    panels: list[tuple[str, np.ndarray]] = [("Raw", x_raw), ("Harmonized (toho)", x_harm)]
    if x_true is not None:
        xt = np.asarray(x_true, dtype=np.float64)
        if xt.shape != x_raw.shape:
            raise ValueError(f"x_true shape {xt.shape} must match feature matrix shape {x_raw.shape}.")
        panels.append(("Ground Truth", xt))

    # Compute 2D PCA coordinates
    def _fit_pca_2d(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu = np.mean(mat, axis=0)
        sd = np.std(mat, axis=0)
        sd = np.where(sd > _EPS, sd, 1.0)
        z = (mat - mu) / sd
        _, svals, vt = np.linalg.svd(z, full_matrices=False)
        k = min(2, vt.shape[0])
        comps = vt[:k].T  # (P, k)
        var_tot = float(np.sum(svals**2))
        var_ratio = (svals[:k] ** 2) / max(var_tot, _EPS)
        return (mu, sd, comps, var_ratio)

    def _proj_2d(mat: np.ndarray, mu: np.ndarray, sd: np.ndarray, comps: np.ndarray) -> np.ndarray:
        pts = ((mat - mu) / sd) @ comps
        if pts.shape[1] == 1:
            pts = np.column_stack([pts[:, 0], np.zeros(len(pts), dtype=np.float64)])
        return np.asarray(pts, dtype=np.float64)

    ref_mu, ref_sd, ref_comps, ref_vr = _fit_pca_2d(x_harm)
    n_panels = len(panels)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=figsize or (5.2 * n_panels + 1.6, 4.4),
        squeeze=False,
    )
    ax_list = list(axes[0])
    last_map: Any = None

    for idx, (panel_name, mat) in enumerate(panels):
        ax = ax_list[idx]
        if shared_basis:
            pts = _proj_2d(mat, ref_mu, ref_sd, ref_comps)
            vr = ref_vr
        else:
            mu_p, sd_p, comps_p, vr = _fit_pca_2d(mat)
            pts = _proj_2d(mat, mu_p, sd_p, comps_p)

        mappable = _scatter_with_aesthetics(
            ax,
            pts[:, 0],
            pts[:, 1],
            color_info=c_info,
            shape_info=sh_info,
            sizes=sizes,
            alpha=alpha,
        )
        if mappable is not None:
            last_map = mappable

        if show_ellipses:
            for s in sorted(np.unique(sites_arr).tolist()):
                m = sites_arr == s
                _draw_cov_ellipse(ax, pts[m], color=site_c_info["color_map"][s])

        ax.set_title(panel_name, fontsize=11, fontweight="bold")
        pc1_pct = f"{100.0 * vr[0]:.1f}%" if len(vr) >= 1 else "0.0%"
        pc2_pct = f"{100.0 * vr[1]:.1f}%" if len(vr) >= 2 else "0.0%"
        ax.set_xlabel(f"PC1 ({pc1_pct})")
        ax.set_ylabel(f"PC2 ({pc2_pct})" if idx == 0 else "")
        ax.grid(True, linestyle=":", alpha=0.45)

    _attach_aesthetic_legends(
        fig,
        ax_list[-1],
        color_info=c_info,
        color_label=color_label if color_label is not None else c_label,
        shape_info=sh_info,
        shape_label=shape_label if shape_label is not None else s_label,
        size_info=sz_info,
        size_label=size_label if size_label is not None else sz_label,
        mappable=last_map,
    )
    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_if_requested(fig, save_path)


def plot_feature_impact(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    top_n: int = 25,
    color_by: Sequence[Any] | np.ndarray | None = None,
    shape_by: Sequence[Any] | np.ndarray | None = None,
    size_by: Sequence[Any] | np.ndarray | float | None = None,
    color_label: str | None = None,
    shape_label: str | None = None,
    size_label: str | None = None,
    x_true: np.ndarray | None = None,
    palette: Sequence[Any] | Mapping[Any, Any] | None = None,
    cmap: str = "viridis",
    markers: Sequence[str] | Mapping[Any, str] | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot per-feature site `eta^2` reduction dumbbells and transport displacement diagnostics.

    Left panel ranks up to `top_n` features by raw (or covariate-adjusted) site `eta^2`, showing
    the shift from raw to harmonized. Right panel plots per-feature standardized transport
    displacement `mean(|x_harm - x_raw|) / SD_raw` against `eta^2` reduction (or against
    ground-truth recovery `R^2` when `x_true` is supplied), with arbitrary per-feature
    `color_by`, `shape_by`, and `size_by` mappings (length `P`).

    Parameters
    ----------
    raw_df, harm_df : DataFrame
        Raw and harmonized tables aligned row-for-row.
    feature_cols : Sequence[str]
        Feature columns to inspect.
    site_col : str, default="site_id"
        Site / batch column in `raw_df`.
    covar_cols, spline_cols : Sequence[str], optional
        If provided, computes covariate-adjusted residual site `eta^2` via joint `[Site | C]`.
    top_n : int, default=25
        Maximum features displayed in the ranked dumbbell panel.
    color_by, shape_by, size_by : 1D array-like of length `P`, optional
        Arbitrary per-feature aesthetics for the right-hand scatter (e.g., affected vs. clean
        feature labels, ROI lobe/network groups, or feature variance).
    x_true : ndarray of shape (n_samples, P), optional
        Optional biological ground truth; when provided, the right panel y-axis shows per-feature
        centered ground-truth recovery `R^2` instead of `Delta eta^2`.
    save_path : str or Path, optional
        Optional file path to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated figure object.
    """
    plt, _, _ = _import_matplotlib()
    fcols = list(feature_cols)
    n_p = len(fcols)
    x_raw = raw_df[fcols].to_numpy(dtype=np.float64)
    x_harm = harm_df[fcols].to_numpy(dtype=np.float64)
    sites = raw_df[site_col].astype(str).to_numpy()

    use_adj = bool(covar_cols or spline_cols)
    if use_adj:
        c_mat = CovariateDesignEncoder(
            covar_cols=covar_cols, spline_cols=spline_cols
        ).fit_transform(raw_df)
        r_raw, _ = fit_covariate_effects(x_raw, sites, c_mat)
        r_harm, _ = fit_covariate_effects(x_harm, sites, c_mat)
        eta_raw = _per_feature_site_eta2(r_raw, sites)
        eta_harm = _per_feature_site_eta2(r_harm, sites)
        eta_label = "Covariate-Adjusted Site $\\eta^2$"
    else:
        eta_raw = _per_feature_site_eta2(x_raw, sites)
        eta_harm = _per_feature_site_eta2(x_harm, sites)
        eta_label = "Site $\\eta^2$"

    sd_raw = np.std(x_raw, axis=0)
    sd_raw = np.where(sd_raw > _EPS, sd_raw, 1.0)
    disp = np.mean(np.abs(x_harm - x_raw), axis=0) / sd_raw

    if x_true is not None:
        xt = np.asarray(x_true, dtype=np.float64)
        if xt.shape != x_raw.shape:
            raise ValueError(f"x_true shape {xt.shape} must match feature matrix shape {x_raw.shape}.")
        p_c = x_harm - np.mean(x_harm, axis=0, keepdims=True)
        t_c = xt - np.mean(xt, axis=0, keepdims=True)
        ss_tot = np.maximum(np.sum(t_c**2, axis=0), _EPS)
        y_right = 1.0 - np.sum((p_c - t_c) ** 2, axis=0) / ss_tot
        y_right_label = "Centered Ground-Truth $R^2$"
    else:
        y_right = eta_raw - eta_harm
        y_right_label = r"Site $\eta^2$ Reduction (Raw $-$ Harm)"

    order = np.argsort(eta_raw)[::-1][: min(n_p, max(1, int(top_n)))]
    order_plot = order[::-1]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=figsize or (12.8, max(4.2, 0.24 * len(order_plot) + 1.8))
    )

    y_pos = np.arange(len(order_plot))
    for i, feat_idx in enumerate(order_plot):
        ax_l.plot(
            [eta_raw[feat_idx], eta_harm[feat_idx]],
            [y_pos[i], y_pos[i]],
            color="#888888",
            linewidth=1.3,
            zorder=1,
        )
    ax_l.scatter(eta_raw[order_plot], y_pos, color="#d62728", s=40, label="Raw", zorder=3)
    ax_l.scatter(eta_harm[order_plot], y_pos, color="#1f77b4", s=40, label="Harmonized", zorder=4)
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([fcols[i] for i in order_plot], fontsize=8)
    ax_l.set_xlabel(eta_label)
    ax_l.set_title(f"Top {len(order_plot)} Features by Site Effect", fontsize=11, fontweight="bold")
    ax_l.legend(loc="lower right", fontsize=8.5)
    ax_l.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Right panel: per-feature displacement vs. improvement with flexible feature-level aesthetics
    feat_df = pd.DataFrame({"feature": fcols, "eta_raw": eta_raw, "eta_harm": eta_harm, "disp": disp})
    c_vals = np.asarray(color_by) if color_by is not None else eta_harm
    c_lbl = "feature_group" if color_by is not None else "Harmonized eta^2"
    sh_vals = np.asarray(shape_by) if shape_by is not None else None
    sizes, sz_info, sz_lbl = _prepare_size_mapping(
        size_by, feat_df, n_p, point_size=48.0, size_range=(28.0, 140.0)
    )
    c_info = _prepare_color_mapping(c_vals, palette=palette, cmap=cmap)
    sh_info = _prepare_shape_mapping(sh_vals, markers=markers)

    mappable = _scatter_with_aesthetics(
        ax_r,
        disp,
        y_right,
        color_info=c_info,
        shape_info=sh_info,
        sizes=sizes,
        alpha=0.85,
    )
    ax_r.set_xlabel("Standardized Displacement  mean(|x_harm - x_raw|) / SD_raw")
    ax_r.set_ylabel(y_right_label)
    ax_r.set_title("Per-Feature Correction Impact", fontsize=11, fontweight="bold")
    ax_r.grid(True, linestyle=":", alpha=0.5)
    _attach_aesthetic_legends(
        fig,
        ax_r,
        color_info=c_info,
        color_label=color_label if color_label is not None else c_lbl,
        shape_info=sh_info,
        shape_label=shape_label if shape_label is not None else ("shape" if shape_by is not None else None),
        size_info=sz_info,
        size_label=size_label if size_label is not None else sz_lbl,
        mappable=mappable,
    )

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_if_requested(fig, save_path)


def plot_covariance_and_maps(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    harmonizer: TohoHarmonizer | None = None,
    site_for_map: str | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot pairwise site covariance Frobenius distance heatmaps (Raw vs. Harmonized) and `A_s - I`.

    Parameters
    ----------
    raw_df, harm_df : DataFrame
        Raw and harmonized tables aligned row-for-row.
    feature_cols : Sequence[str]
        Feature columns to compare.
    site_col : str, default="site_id"
        Column identifying site / batch membership.
    covar_cols, spline_cols : Sequence[str], optional
        Optional biological covariates to residualize before computing pairwise site `CovFrob`,
        preventing covariate confounding (e.g. age-imbalanced sites) from masking site covariance
        alignment.
    harmonizer : TohoHarmonizer, optional
        Fitted harmonizer; when supplied, adds a 3rd heatmap displaying the SPD Monge-Brenier
        displacement operator `A_s - I` for `site_for_map` (or the largest-displacement site).
    site_for_map : str, optional
        Specific site whose `A_s - I` operator is plotted when `harmonizer` is provided.
    save_path : str or Path, optional
        Optional output path to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated figure object.
    """
    plt, _, _ = _import_matplotlib()
    fcols = list(feature_cols)
    x_raw = raw_df[fcols].to_numpy(dtype=np.float64)
    x_harm = harm_df[fcols].to_numpy(dtype=np.float64)
    sites = raw_df[site_col].astype(str).to_numpy()

    use_adj = bool(covar_cols or spline_cols)
    if use_adj:
        c_mat = CovariateDesignEncoder(
            covar_cols=covar_cols, spline_cols=spline_cols
        ).fit_transform(raw_df)
        x_raw_eval, _ = fit_covariate_effects(x_raw, sites, c_mat)
        x_harm_eval, _ = fit_covariate_effects(x_harm, sites, c_mat)
        panel_labels = ("Raw Covariate-Adj. CovFrob", "Harmonized Covariate-Adj. CovFrob")
    else:
        x_raw_eval, x_harm_eval = x_raw, x_harm
        panel_labels = ("Raw Pairwise CovFrob", "Harmonized Pairwise CovFrob")

    site_names, mat_raw = _pairwise_site_cov_frob_matrix(x_raw_eval, sites)
    _, mat_harm = _pairwise_site_cov_frob_matrix(x_harm_eval, sites)
    vmax = max(float(np.max(mat_raw)), float(np.max(mat_harm)), 1e-6)

    show_map = harmonizer is not None and getattr(harmonizer, "is_fitted_", False)
    n_panels = 3 if show_map else 2
    fig, axes = plt.subplots(1, n_panels, figsize=figsize or (4.8 * n_panels + 0.8, 4.3), squeeze=False)
    ax_list = list(axes[0])

    for idx, (label, mat) in enumerate([(panel_labels[0], mat_raw), (panel_labels[1], mat_harm)]):
        ax = ax_list[idx]
        im = ax.imshow(mat, cmap="magma_r", vmin=0.0, vmax=vmax)
        ax.set_xticks(range(len(site_names)))
        ax.set_yticks(range(len(site_names)))
        ax.set_xticklabels(site_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(site_names, fontsize=8)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if show_map:
        assert harmonizer is not None
        if harmonizer.bw_map_ is None:
            raise ValueError(
                "Monge-Brenier map visualization requires a single-site fitted TohoHarmonizer with bw_map_."
            )
        site_maps = harmonizer.bw_map_.site_maps_
        n_p = harmonizer.n_features_in_
        eye_p = np.eye(n_p, dtype=np.float64)
        if site_for_map is not None:
            if site_for_map not in site_maps:
                raise ValueError(f"site_for_map={site_for_map!r} not in fitted sites {sorted(site_maps)}.")
            chosen = site_for_map
        else:
            chosen = max(site_maps.keys(), key=lambda s: float(np.linalg.norm(site_maps[s] - eye_p, ord="fro")))
        delta_a = site_maps[chosen] - eye_p
        lim = max(float(np.max(np.abs(delta_a))), 1e-4)
        ax = ax_list[2]
        im_a = ax.imshow(delta_a, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"Monge-Brenier Map (A_s - I): {chosen}", fontsize=10.5, fontweight="bold")
        if n_p <= 20:
            ax.set_xticks(range(n_p))
            ax.set_yticks(range(n_p))
            ax.set_xticklabels(harmonizer.feature_cols_, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(harmonizer.feature_cols_, fontsize=7)
        else:
            ax.set_xlabel("Feature index")
            ax.set_ylabel("Feature index")
        fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_if_requested(fig, save_path)


def plot_covariate_trajectory(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    feature: str,
    *,
    x_col: str,
    site_col: str = "site_id",
    color_by: str | Sequence[Any] | np.ndarray | None = None,
    shape_by: str | Sequence[Any] | np.ndarray | None = None,
    size_by: str | Sequence[Any] | np.ndarray | float | None = None,
    color_label: str | None = None,
    shape_label: str | None = None,
    size_label: str | None = None,
    x_true: np.ndarray | None = None,
    feature_idx: int | None = None,
    show_bands: bool = True,
    n_bins: int = 8,
    palette: Sequence[Any] | Mapping[Any, Any] | None = None,
    cmap: str = "viridis",
    markers: Sequence[str] | Mapping[Any, str] | None = None,
    point_size: float = 34.0,
    size_range: tuple[float, float] = (18.0, 110.0),
    alpha: float = 0.72,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot Raw vs. Harmonized (vs. optional Ground Truth) feature vs. biological covariate curve.

    Draws flexible point scatter (`color_by`, `shape_by`, `size_by`) overlaid with a binned mean
    trajectory and shaded `+/- 1 SD` heteroscedastic band so both location alignment and
    biological variance preservation (`BW-OT-LS`) are directly visible.

    Parameters
    ----------
    raw_df, harm_df : DataFrame
        Raw and harmonized tables aligned row-for-row.
    feature : str
        Name of the feature column to plot on the y-axis.
    x_col : str
        Numeric biological covariate column (e.g., `"age"`) for the x-axis.
    site_col : str, default="site_id"
        Site / batch column (used as default `color_by`).
    color_by, shape_by, size_by : optional
        Column names or arbitrary 1D arrays controlling point color, marker shape, and size.
    x_true : ndarray, optional
        Optional ground-truth array (either 1D length `N` for `feature`, or 2D `(N, P)` paired
        with `feature_idx`).
    feature_idx : int, optional
        Column index into 2D `x_true` corresponding to `feature`.
    show_bands : bool, default=True
        Overlay quantile-binned mean curve and shaded `+/- 1 SD` band.
    save_path : str or Path, optional
        Optional path to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated figure object.
    """
    plt, _, _ = _import_matplotlib()
    n_rows = len(raw_df)
    if x_col not in raw_df.columns:
        raise ValueError(f"x_col={x_col!r} was not found in DataFrame columns.")
    if not pd.api.types.is_numeric_dtype(raw_df[x_col]):
        raise ValueError(f"x_col={x_col!r} must be numeric for covariate trajectory plots.")
    x_vals = raw_df[x_col].to_numpy(dtype=np.float64)
    y_raw = raw_df[feature].to_numpy(dtype=np.float64)
    y_harm = harm_df[feature].to_numpy(dtype=np.float64)

    color_spec = site_col if color_by is None else color_by
    c_vals, c_label = _resolve_aesthetic_vector(color_spec, raw_df, n_rows, "color_by")
    s_vals, s_label = _resolve_aesthetic_vector(shape_by, raw_df, n_rows, "shape_by")
    sizes, sz_info, sz_label = _prepare_size_mapping(
        size_by, raw_df, n_rows, point_size=point_size, size_range=size_range
    )
    c_info = _prepare_color_mapping(c_vals, palette=palette, cmap=cmap)
    sh_info = _prepare_shape_mapping(s_vals, markers=markers)

    panels: list[tuple[str, np.ndarray]] = [("Raw", y_raw), ("Harmonized (toho)", y_harm)]
    if x_true is not None:
        xt_arr = np.asarray(x_true, dtype=np.float64)
        if xt_arr.ndim == 1:
            y_true = xt_arr
        else:
            if feature_idx is None:
                raise ValueError("feature_idx must be provided when x_true is 2D.")
            y_true = xt_arr[:, feature_idx]
        panels.append(("Ground Truth", y_true))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=figsize or (5.0 * n_panels + 1.5, 4.2), sharey=True, squeeze=False)
    ax_list = list(axes[0])
    last_map: Any = None

    edges = np.quantile(x_vals, np.linspace(0.0, 1.0, max(3, int(n_bins)) + 1))

    for idx, (p_label, y_vec) in enumerate(panels):
        ax = ax_list[idx]
        mappable = _scatter_with_aesthetics(
            ax,
            x_vals,
            y_vec,
            color_info=c_info,
            shape_info=sh_info,
            sizes=sizes,
            alpha=alpha,
        )
        if mappable is not None:
            last_map = mappable

        if show_bands:
            bx, bmu, bsd = [], [], []
            for b in range(len(edges) - 1):
                m = (x_vals >= edges[b]) & (x_vals <= edges[b + 1] if b == len(edges) - 2 else x_vals < edges[b + 1])
                if int(np.sum(m)) >= 3:
                    bx.append(float(np.mean(x_vals[m])))
                    bmu.append(float(np.mean(y_vec[m])))
                    bsd.append(float(np.std(y_vec[m])))
            if len(bx) >= 2:
                bx_a = np.asarray(bx)
                bmu_a = np.asarray(bmu)
                bsd_a = np.asarray(bsd)
                ax.plot(bx_a, bmu_a, color="#111111", linewidth=2.0, zorder=5)
                ax.fill_between(bx_a, bmu_a - bsd_a, bmu_a + bsd_a, color="#111111", alpha=0.14, zorder=4)

        ax.set_title(p_label, fontsize=11, fontweight="bold")
        ax.set_xlabel(x_col)
        if idx == 0:
            ax.set_ylabel(feature)
        ax.grid(True, linestyle=":", alpha=0.45)

    _attach_aesthetic_legends(
        fig,
        ax_list[-1],
        color_info=c_info,
        color_label=color_label if color_label is not None else c_label,
        shape_info=sh_info,
        shape_label=shape_label if shape_label is not None else s_label,
        size_info=sz_info,
        size_label=size_label if size_label is not None else sz_label,
        mappable=last_map,
    )
    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_if_requested(fig, save_path)


def plot_longitudinal_trajectories(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    feature: str,
    *,
    time_col: str,
    subject_col: str,
    site_col: str = "site_id",
    color_by: str | Sequence[Any] | np.ndarray | None = None,
    shape_by: str | Sequence[Any] | np.ndarray | None = None,
    size_by: str | Sequence[Any] | np.ndarray | float | None = None,
    color_label: str | None = None,
    shape_label: str | None = None,
    size_label: str | None = None,
    max_subjects: int = 35,
    highlight_site_switches: bool = True,
    palette: Sequence[Any] | Mapping[Any, Any] | None = None,
    cmap: str = "viridis",
    markers: Sequence[str] | Mapping[Any, str] | None = None,
    point_size: float = 34.0,
    size_range: tuple[float, float] = (18.0, 110.0),
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot Raw vs. Harmonized longitudinal spaghetti trajectories over `time_col`.

    Connects repeated scans per subject and overlays flexible point aesthetics (`color_by`
    defaults to `site_col`, immediately surfacing scanner upgrades/switches).

    Parameters
    ----------
    raw_df, harm_df : DataFrame
        Raw and harmonized longitudinal tables aligned row-for-row.
    feature : str
        Feature column to plot along the y-axis.
    time_col : str
        Numeric time / visit column for the x-axis.
    subject_col : str
        Subject identifier column grouping repeated observations.
    site_col : str, default="site_id"
        Site / scanner column.
    color_by, shape_by, size_by : optional
        Column names or arbitrary 1D arrays controlling point color, marker shape, and size.
    max_subjects : int, default=35
        Maximum number of subjects drawn (prioritizing subjects that switch sites if present).
    highlight_site_switches : bool, default=True
        Draw subjects who switch sites/scanners with darker lines so upgrade removal stands out.
    save_path : str or Path, optional
        Optional output path to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated figure object.
    """
    plt, _, _ = _import_matplotlib()
    subjs_all = raw_df[subject_col].astype(str).to_numpy()
    sites_all = raw_df[site_col].astype(str).to_numpy()
    uniq_subjs = sorted(np.unique(subjs_all).tolist())

    # Prioritize subjects who changed sites when subsampling for readability
    switchers = [u for u in uniq_subjs if len(set(sites_all[subjs_all == u].tolist())) > 1]
    non_switchers = [u for u in uniq_subjs if u not in set(switchers)]
    chosen_subjs = (switchers + non_switchers)[: max(1, int(max_subjects))]
    keep_mask = np.isin(subjs_all, chosen_subjs)

    sub_raw = raw_df.loc[keep_mask].reset_index(drop=True)
    sub_harm = harm_df.loc[keep_mask].reset_index(drop=True)
    n_sub = len(sub_raw)

    def _subset_spec(spec: Any) -> Any:
        if spec is None or isinstance(spec, (str, int, float, np.number)):
            return spec
        return np.asarray(spec)[keep_mask]

    color_spec = site_col if color_by is None else _subset_spec(color_by)
    c_vals, c_label = _resolve_aesthetic_vector(color_spec, sub_raw, n_sub, "color_by")
    s_vals, s_label = _resolve_aesthetic_vector(_subset_spec(shape_by), sub_raw, n_sub, "shape_by")
    sizes, sz_info, sz_label = _prepare_size_mapping(
        _subset_spec(size_by), sub_raw, n_sub, point_size=point_size, size_range=size_range
    )
    c_info = _prepare_color_mapping(c_vals, palette=palette, cmap=cmap)
    sh_info = _prepare_shape_mapping(s_vals, markers=markers)

    t_vals = sub_raw[time_col].to_numpy(dtype=np.float64)
    sub_ids = sub_raw[subject_col].astype(str).to_numpy()
    switch_set = set(switchers)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=figsize or (11.8, 4.4), sharey=True)
    last_map: Any = None

    for ax, label, df_cur in [(ax_l, "Raw Trajectories", sub_raw), (ax_r, "Harmonized Trajectories", sub_harm)]:
        y_vals = df_cur[feature].to_numpy(dtype=np.float64)
        for u in chosen_subjs:
            m = sub_ids == u
            ord_t = np.argsort(t_vals[m])
            tx = t_vals[m][ord_t]
            ty = y_vals[m][ord_t]
            is_sw = highlight_site_switches and (u in switch_set)
            ax.plot(
                tx,
                ty,
                color="#222222" if is_sw else "#888888",
                linewidth=1.3 if is_sw else 0.85,
                alpha=0.72 if is_sw else 0.40,
                zorder=1,
            )
        mappable = _scatter_with_aesthetics(
            ax,
            t_vals,
            y_vals,
            color_info=c_info,
            shape_info=sh_info,
            sizes=sizes,
            alpha=0.88,
        )
        if mappable is not None:
            last_map = mappable
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel(time_col)
        ax.grid(True, linestyle=":", alpha=0.45)

    ax_l.set_ylabel(feature)
    _attach_aesthetic_legends(
        fig,
        ax_r,
        color_info=c_info,
        color_label=color_label if color_label is not None else c_label,
        shape_info=sh_info,
        shape_label=shape_label if shape_label is not None else s_label,
        size_info=sz_info,
        size_label=size_label if size_label is not None else sz_label,
        mappable=last_map,
    )
    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_if_requested(fig, save_path)


def plot_harmonization_report(
    raw_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    site_col: str = "site_id",
    covar_cols: Sequence[str] | None = None,
    spline_cols: Sequence[str] | None = None,
    subject_col: str | None = None,
    time_col: str | None = None,
    harmonizer: TohoHarmonizer | None = None,
    x_true: np.ndarray | None = None,
    color_by: str | Sequence[Any] | np.ndarray | None = None,
    shape_by: str | Sequence[Any] | np.ndarray | None = None,
    size_by: str | Sequence[Any] | np.ndarray | float | None = None,
    color_label: str | None = None,
    shape_label: str | None = None,
    size_label: str | None = None,
    figsize: tuple[float, float] = (14.5, 9.2),
    title: str = "toho Harmonization Visual Audit",
    save_path: str | Path | None = None,
) -> Figure:
    """Render a 2x2 multi-panel visual audit report summarizing harmonization impact.

    Panels:
      - **Top-left:** Raw PC1–PC2 scatter with site covariance ellipses.
      - **Top-right:** Harmonized PC1–PC2 scatter on the shared PCA basis (`color_by`, `shape_by`, `size_by`).
      - **Bottom-left:** Top-15 per-feature site `eta^2` dumbbell reduction (`Raw -> Harmonized`).
      - **Bottom-right:** Top-shifted feature vs. biological covariate trajectory (if a numeric
        covariate or `time_col` exists) OR pairwise site `CovFrob` drop summary.

    Parameters
    ----------
    raw_df, harm_df : DataFrame
        Raw and harmonized tables aligned row-for-row.
    feature_cols : Sequence[str]
        Harmonized feature columns.
    site_col : str, default="site_id"
        Site / batch column name.
    covar_cols, spline_cols : Sequence[str], optional
        Protected biological covariates (used for covariate-adjusted `eta^2` and bottom-right panel).
    subject_col, time_col : str, optional
        Optional longitudinal columns (when both are given, bottom-right overlays spaghetti trajectories).
    harmonizer : TohoHarmonizer, optional
        Optional fitted harmonizer (included in subtitle metadata).
    x_true : ndarray, optional
        Optional ground-truth feature matrix (annotated in subtitle with centered `R^2` improvement).
    color_by, shape_by, size_by : optional
        Flexible point aesthetics shared across the PCA and trajectory panels.
    save_path : str or Path, optional
        Optional file path to save the dashboard figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated 2x2 dashboard figure.
    """
    plt, _, _ = _import_matplotlib()
    fcols = list(feature_cols)
    x_raw = raw_df[fcols].to_numpy(dtype=np.float64)
    x_harm = harm_df[fcols].to_numpy(dtype=np.float64)
    sites = raw_df[site_col].astype(str).to_numpy()
    n_rows = len(raw_df)

    color_spec = site_col if color_by is None else color_by
    c_vals, c_label = _resolve_aesthetic_vector(color_spec, raw_df, n_rows, "color_by")
    s_vals, s_label = _resolve_aesthetic_vector(shape_by, raw_df, n_rows, "shape_by")
    sizes, sz_info, sz_label = _prepare_size_mapping(size_by, raw_df, n_rows)
    c_info = _prepare_color_mapping(c_vals)
    sh_info = _prepare_shape_mapping(s_vals)
    site_c_info = (
        c_info
        if (color_spec == site_col and c_info["mode"] == "categorical")
        else _prepare_color_mapping(sites)
    )

    # Shared PCA basis from harmonized data
    mu = np.mean(x_harm, axis=0)
    sd = np.std(x_harm, axis=0)
    sd = np.where(sd > _EPS, sd, 1.0)
    _, svals, vt = np.linalg.svd((x_harm - mu) / sd, full_matrices=False)
    k = min(2, vt.shape[0])
    comps = vt[:k].T
    vr = (svals[:k] ** 2) / max(float(np.sum(svals**2)), _EPS)

    def _proj(m: np.ndarray) -> np.ndarray:
        p2 = ((m - mu) / sd) @ comps
        return p2 if p2.shape[1] == 2 else np.column_stack([p2[:, 0], np.zeros(len(p2))])

    pts_raw = _proj(x_raw)
    pts_harm = _proj(x_harm)

    # Per-feature site eta^2
    if covar_cols or spline_cols:
        c_mat = CovariateDesignEncoder(covar_cols=covar_cols, spline_cols=spline_cols).fit_transform(raw_df)
        r_raw, _ = fit_covariate_effects(x_raw, sites, c_mat)
        r_harm, _ = fit_covariate_effects(x_harm, sites, c_mat)
        eta_raw = _per_feature_site_eta2(r_raw, sites)
        eta_harm = _per_feature_site_eta2(r_harm, sites)
        eta_lbl = "Covariate-Adjusted Site $\\eta^2$"
    else:
        eta_raw = _per_feature_site_eta2(x_raw, sites)
        eta_harm = _per_feature_site_eta2(x_harm, sites)
        eta_lbl = "Site $\\eta^2$"

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax_pca_r, ax_pca_h = axes[0, 0], axes[0, 1]
    ax_eta, ax_br = axes[1, 0], axes[1, 1]

    # Top-left & Top-right: PCA Raw vs Harmonized
    last_map: Any = None
    for ax, pts, lbl in [(ax_pca_r, pts_raw, "Raw (PCA)"), (ax_pca_h, pts_harm, "Harmonized (PCA)")]:
        mappable = _scatter_with_aesthetics(
            ax, pts[:, 0], pts[:, 1], color_info=c_info, shape_info=sh_info, sizes=sizes
        )
        if mappable is not None:
            last_map = mappable
        for s in sorted(np.unique(sites).tolist()):
            _draw_cov_ellipse(ax, pts[sites == s], color=site_c_info["color_map"][s])
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"PC1 ({100.0 * vr[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100.0 * vr[1]:.1f}%)" if len(vr) > 1 else "PC2")
        ax.grid(True, linestyle=":", alpha=0.45)

    _attach_aesthetic_legends(
        fig,
        ax_pca_h,
        color_info=c_info,
        color_label=color_label if color_label is not None else c_label,
        shape_info=sh_info,
        shape_label=shape_label if shape_label is not None else s_label,
        size_info=sz_info,
        size_label=size_label if size_label is not None else sz_label,
        mappable=last_map,
    )

    # Bottom-left: Top-15 per-feature site eta^2 dumbbell
    top_idx = np.argsort(eta_raw)[::-1][: min(15, len(fcols))][::-1]
    ypos = np.arange(len(top_idx))
    for i, fi in enumerate(top_idx):
        ax_eta.plot([eta_raw[fi], eta_harm[fi]], [ypos[i], ypos[i]], color="#888888", linewidth=1.2)
    ax_eta.scatter(eta_raw[top_idx], ypos, color="#d62728", s=36, label="Raw", zorder=3)
    ax_eta.scatter(eta_harm[top_idx], ypos, color="#1f77b4", s=36, label="Harmonized", zorder=4)
    ax_eta.set_yticks(ypos)
    ax_eta.set_yticklabels([fcols[i] for i in top_idx], fontsize=8)
    ax_eta.set_xlabel(eta_lbl)
    ax_eta.set_title(
        f"Mean {eta_lbl}: {float(np.mean(eta_raw)):.3f} -> {float(np.mean(eta_harm)):.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_eta.legend(loc="lower right", fontsize=8.5)
    ax_eta.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Bottom-right: top-shifted feature trajectory (if numeric covariate/time) else CovFrob comparison
    top_feat = fcols[int(np.argmax(eta_raw))]
    num_x_col: str | None = None
    if time_col is not None and time_col in raw_df.columns:
        num_x_col = time_col
    else:
        for col in list(spline_cols or []) + list(covar_cols or []):
            if col in raw_df.columns and pd.api.types.is_numeric_dtype(raw_df[col].dtype) and raw_df[col].nunique() > 3:
                num_x_col = col
                break

    if num_x_col is not None:
        xv = raw_df[num_x_col].to_numpy(dtype=np.float64)
        yh = harm_df[top_feat].to_numpy(dtype=np.float64)
        if subject_col is not None and subject_col in raw_df.columns:
            sub_ids = raw_df[subject_col].astype(str).to_numpy()
            for u in sorted(np.unique(sub_ids).tolist())[:30]:
                m = sub_ids == u
                ord_t = np.argsort(xv[m])
                ax_br.plot(xv[m][ord_t], yh[m][ord_t], color="#666666", linewidth=0.8, alpha=0.45, zorder=1)
        _scatter_with_aesthetics(
            ax_br, xv, yh, color_info=c_info, shape_info=sh_info, sizes=sizes, alpha=0.78
        )
        ax_br.set_xlabel(num_x_col)
        ax_br.set_ylabel(f"{top_feat} (Harmonized)")
        ax_br.set_title(f"Harmonized {top_feat} vs. {num_x_col}", fontsize=10.5, fontweight="bold")
        ax_br.grid(True, linestyle=":", alpha=0.45)
    else:
        snames, m_raw = _pairwise_site_cov_frob_matrix(x_raw, sites)
        _, m_harm = _pairwise_site_cov_frob_matrix(x_harm, sites)
        diff_mat = m_raw - m_harm
        lim = max(float(np.max(np.abs(diff_mat))), 1e-6)
        im = ax_br.imshow(diff_mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax_br.set_xticks(range(len(snames)))
        ax_br.set_yticks(range(len(snames)))
        ax_br.set_xticklabels(snames, rotation=45, ha="right", fontsize=8)
        ax_br.set_yticklabels(snames, fontsize=8)
        ax_br.set_title("CovFrob Reduction (Raw - Harm, + = Better)", fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax_br, fraction=0.046, pad=0.04)

    subtitle_parts: list[str] = [f"N={n_rows}, P={len(fcols)}, sites={len(np.unique(sites))}"]
    if harmonizer is not None and getattr(harmonizer, "is_fitted_", False):
        subtitle_parts.append(
            f"quantile={harmonizer.quantile_active_}, het={harmonizer.heteroscedastic_active_}"
        )
    if x_true is not None:
        xt = np.asarray(x_true, dtype=np.float64)
        t_c = xt - np.mean(xt, axis=0, keepdims=True)
        ss_tot = np.maximum(np.sum(t_c**2, axis=0), _EPS)
        r2_raw = float(np.mean(1.0 - np.sum(((x_raw - np.mean(x_raw, axis=0)) - t_c) ** 2, axis=0) / ss_tot))
        r2_harm = float(np.mean(1.0 - np.sum(((x_harm - np.mean(x_harm, axis=0)) - t_c) ** 2, axis=0) / ss_tot))
        subtitle_parts.append(f"Truth R^2: {r2_raw:.3f} -> {r2_harm:.3f}")

    fig.suptitle(f"{title}\n({' | '.join(subtitle_parts)})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 0.96, 0.93))
    return _save_if_requested(fig, save_path)


def plot_simulated_cohort_comparison(
    cohort: SimulatedCohort,
    harm_df: pd.DataFrame,
    *,
    split: str = "test",
    harmonizer: TohoHarmonizer | None = None,
    color_by: str | Sequence[Any] | np.ndarray | None = None,
    shape_by: str | Sequence[Any] | np.ndarray | None = None,
    size_by: str | Sequence[Any] | np.ndarray | float | None = None,
    color_label: str | None = None,
    shape_label: str | None = None,
    size_label: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Convenience wrapper plotting a `SimulatedCohort` before/after harmonization with ground truth.

    Automatically binds `cohort.feature_cols`, `cohort.site_col`, `cohort.covar_cols`,
    `cohort.spline_cols`, `cohort.subject_col`, `cohort.random_slope_col`, and the matching
    ground-truth matrix (`x_true_test`, `x_true_train`, or `x_true_full`).

    Parameters
    ----------
    cohort : SimulatedCohort
        Output of `toho.simulate_cohort(...)`.
    harm_df : DataFrame
        Harmonized table corresponding to the chosen `split`.
    split : {"test", "train", "full"}, default="test"
        Which split of `cohort` is being compared.
    harmonizer : TohoHarmonizer, optional
        Optional fitted harmonizer for annotation.
    color_by, shape_by, size_by : optional
        Flexible point aesthetics (column names or arbitrary arrays matching the split length).
    save_path : str or Path, optional
        Optional output path to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        Generated visual audit dashboard figure.
    """
    if split == "test":
        raw_df, x_true = cohort.test_df, cohort.x_true_test
    elif split == "train":
        raw_df, x_true = cohort.train_df, cohort.x_true_train
    elif split == "full":
        raw_df, x_true = cohort.full_df, cohort.x_true_full
    else:
        raise ValueError(f"split must be 'test', 'train', or 'full'; got {split!r}.")

    return plot_harmonization_report(
        raw_df,
        harm_df,
        feature_cols=cohort.feature_cols,
        site_col=cohort.site_col,
        covar_cols=cohort.covar_cols or None,
        spline_cols=cohort.spline_cols or None,
        subject_col=cohort.subject_col,
        time_col=cohort.random_slope_col,
        harmonizer=harmonizer,
        x_true=x_true,
        color_by=color_by,
        shape_by=shape_by,
        size_by=size_by,
        color_label=color_label,
        shape_label=shape_label,
        size_label=size_label,
        title=f"toho Visual Audit — {cohort.name} ({split})",
        save_path=save_path,
    )
