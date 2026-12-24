"""Command-line interface for `toho` tabular harmonization, unseen-site adaptation, and auditing.

Subcommands
-----------
- `toho fit-transform`: Fit a `TohoHarmonizer` on a `.tsv`/`.csv`/`.parquet` table, write the
  harmonized output, optionally save a pickle-free `.toho` model, and print/save an audit report.
- `toho transform`: Apply a frozen saved `.toho`/`.npz`/`.joblib` model to a held-out table.
- `toho adapt`: Calibrate one or more unseen sites onto a frozen model via `adapt_unseen_site()`.
- `toho audit`: Compare raw vs. harmonized tables and print/save a JSON diagnostic audit.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TextIO

import pandas as pd

from toho import __version__
from toho.diagnostics import audit_harmonization
from toho.estimator import BatchOrderMode, MultibatchStrategy, TohoHarmonizer, TohoRegimeWarning
from toho.longitudinal import LMESolverMode
from toho.nuisance import NuisanceAlphaMode
from toho.transport import CovShrinkageMode, MeanShrinkageMode

_INCLUDE_SUBJECTS_HELP = (
    "Write the subject IDs and effects of a longitudinal model to the file. "
    "Without them, the effect of each subject is predicted from its rows in the input."
)


def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t")


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suf = path.suffix.lower()
    if suf == ".csv":
        df.to_csv(path, index=False)
    elif suf == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, sep="\t", index=False)


def _parse_csv_arg(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [x.strip() for x in value.split(",") if x.strip()]
    return items or None


def _resolve_feature_cols(
    df: pd.DataFrame,
    features: str | None,
    features_prefix: str | None,
) -> list[str] | None:
    if features:
        return _parse_csv_arg(features)
    if features_prefix:
        matched = [str(c) for c in df.columns if str(c).startswith(features_prefix)]
        if not matched:
            raise ValueError(f"No columns matched --features-prefix={features_prefix!r}.")
        return matched
    return None


def _parse_site_col(val: str) -> str | list[str] | None:
    low = val.strip().lower()
    if low in ("none", "null", ""):
        return None
    parts = [x.strip() for x in val.split(",") if x.strip()]
    if len(parts) == 1:
        return parts[0]
    return parts


def _parse_nuisance_alpha(val: str) -> NuisanceAlphaMode:
    low = val.strip().lower()
    if low == "gcv":
        return "gcv"
    return float(val)


def _parse_quantile_pre(val: str) -> bool | Literal["auto"]:
    low = val.strip().lower()
    if low == "auto":
        return "auto"
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid --quantile-pre value {val!r}; expected auto, true, or false.")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level `toho` CLI `ArgumentParser` with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="toho",
        description="Transport-Optimal Harmonization Operator (Regularized Bures-Wasserstein OT).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # fit-transform
    p_ft = sub.add_parser("fit-transform", help="Fit harmonizer on a table and write harmonized output.")
    p_ft.add_argument("--input", type=Path, required=True, help="Input .tsv, .csv, or .parquet table.")
    p_ft.add_argument("--out", type=Path, required=True, help="Output harmonized table path.")
    p_ft.add_argument("--features", type=str, default=None, help="Comma-separated feature column names.")
    p_ft.add_argument(
        "--features-prefix",
        type=str,
        default=None,
        help="Select all columns starting with this prefix as features.",
    )
    p_ft.add_argument(
        "--site-col",
        type=str,
        default="site_id",
        help="Site/batch column name, comma-separated multi-batch columns (e.g. 'vendor,coil,site_id'), or 'none' for site-ID-free mode.",
    )
    p_ft.add_argument("--covar-cols", type=str, default=None, help="Comma-separated covariate columns.")
    p_ft.add_argument(
        "--fit-only-covar-cols",
        type=str,
        default=None,
        help="Comma-separated covariates used to fit but not to transform. List prediction targets here.",
    )
    p_ft.add_argument(
        "--spline-cols",
        type=str,
        default=None,
        help="Comma-separated numeric columns modeled with cubic B-splines.",
    )
    p_ft.add_argument(
        "--nuisance-cols",
        type=str,
        default=None,
        help="Comma-separated continuous/categorical nuisance (e.g., IQM) columns to remove.",
    )
    p_ft.add_argument(
        "--nuisance-spline-cols",
        type=str,
        default=None,
        help="Comma-separated numeric nuisance columns modeled with cubic B-splines.",
    )
    p_ft.add_argument(
        "--nuisance-ridge-alpha",
        type=str,
        default="gcv",
        help="Per-feature nuisance ridge penalty: 'gcv' (default, SVD-GCV) or float >= 0.",
    )
    p_ft.add_argument(
        "--no-orthogonalize-nuisance",
        action="store_true",
        help="Disable biological orthogonalization of nuisance features (use joint FWL deconfounding).",
    )
    p_ft.add_argument(
        "--nuisance-cv-groups",
        type=str,
        default=None,
        help="Optional fit-only grouping column (e.g., site_id) for Leave-One-Group-Out CV of nuisance penalties (not required at transform time).",
    )
    p_ft.add_argument(
        "--batch-order",
        type=str,
        choices=["auto", "given"],
        default="auto",
        help="Multi-batch execution order when --site-col has multiple columns.",
    )
    p_ft.add_argument(
        "--batch-min-eta2",
        type=float,
        default=0.005,
        help="Minimum residual covariate-adjusted eta^2 to execute a sequential multi-batch stage.",
    )
    p_ft.add_argument(
        "--multibatch-strategy",
        type=str,
        choices=["auto", "hierarchical", "sequential"],
        default="auto",
        help="Multi-batch strategy when --site-col has multiple columns: auto (default), hierarchical, or sequential.",
    )
    p_ft.add_argument(
        "--batch-min-cov-relevance",
        type=float,
        default=0.15,
        help="Minimum Empirical-Bayes Wishart covariance relevance gamma for crossed covariance passes.",
    )
    p_ft.add_argument("--subject-col", type=str, default=None, help="Optional subject ID column (longitudinal).")
    p_ft.add_argument(
        "--random-slope-col",
        type=str,
        default=None,
        help="Optional numeric time/visit column for subject random slopes `(1 + col | subject)`.",
    )
    p_ft.add_argument(
        "--lme-solver",
        type=str,
        choices=["ridge_blup", "reml"],
        default="ridge_blup",
        help="Longitudinal mixed-effects solver: 'ridge_blup' (fast default) or 'reml' (exact Profile REML).",
    )
    p_ft.add_argument(
        "--quantile-pre",
        type=str,
        default="auto",
        help="Marginal quantile pre-alignment: auto (default), true, or false.",
    )
    p_ft.add_argument(
        "--quantile-auto-min-n",
        type=int,
        default=25,
        help="Minimum per-site sample size required to auto-enable quantile pre-alignment.",
    )
    p_ft.add_argument(
        "--quantile-shrinkage-n0",
        type=float,
        default=25.0,
        help="Empirical-Bayes quantile shrinkage prior n0 (0 = unshrunk W1 quantiles).",
    )
    p_ft.add_argument(
        "--cov-shrinkage",
        type=str,
        choices=["double", "lw", "none"],
        default="double",
        help="Site covariance regularization mode.",
    )
    p_ft.add_argument(
        "--mean-shrinkage",
        type=str,
        choices=["eb", "none"],
        default="eb",
        help="Site mean regularization mode (eb = empirical-Bayes shrinkage of small-site means).",
    )
    p_ft.add_argument(
        "--reference-site",
        type=str,
        default=None,
        help="Optional canonical reference site (default: Bures-Wasserstein barycenter).",
    )
    p_ft.add_argument("--n-knots", type=int, default=4, help="Number of B-spline knots for --spline-cols.")
    p_ft.add_argument(
        "--ridge-alpha",
        type=float,
        default=1e-2,
        help="Ridge regularization strength for biological covariate slopes.",
    )
    p_ft.add_argument(
        "--barycenter-iter",
        type=int,
        default=12,
        help="Maximum fixed-point iterations for Bures-Wasserstein barycenter.",
    )
    p_ft.add_argument(
        "--heteroscedastic",
        action="store_true",
        help="Enable BW-OT-LS biological log-scale preservation across covariates.",
    )
    p_ft.add_argument(
        "--scale-ridge-alpha",
        type=float,
        default=1.0,
        help="Ridge regularization for BW-OT-LS biological log-scale slopes.",
    )
    p_ft.add_argument(
        "--robust",
        type=str,
        default="auto",
        help="Outlier-robust Stage 1/3 estimation: auto (default), true, or false.",
    )
    p_ft.add_argument(
        "--domain-mode",
        type=str,
        choices=["none", "auto", "positive", "bounded", "nonnegative"],
        default="none",
        help="Domain-preserving link warp: none (default), auto, positive, bounded, or nonnegative.",
    )
    p_ft.add_argument(
        "--on-confounded",
        type=str,
        choices=["error", "warn"],
        default="error",
        help="Response to a covariate completely confounded with site: error (default) or warn.",
    )
    p_ft.add_argument("--save-model", type=Path, default=None, help="Optional path to save fitted .toho model.")
    p_ft.add_argument("--include-subjects", action="store_true", help=_INCLUDE_SUBJECTS_HELP)
    p_ft.add_argument(
        "--audit",
        action="store_true",
        help="Run harmonization audit and print summary to stdout.",
    )
    p_ft.add_argument("--audit-json", type=Path, default=None, help="Optional path to write JSON audit report.")
    p_ft.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional path (.png/.pdf/.svg) to write a 2x2 harmonization visual report (requires toho[plot]).",
    )
    p_ft.add_argument(
        "--no-classifiers",
        action="store_true",
        help="Skip cross-validated LR/RF site classifiers during audit for faster execution.",
    )

    # transform
    p_tr = sub.add_parser("transform", help="Apply a previously saved `toho` model to a new table.")
    p_tr.add_argument("--model", type=Path, required=True, help="Path to saved .toho / .npz / .joblib model.")
    p_tr.add_argument("--input", type=Path, required=True, help="Input table to harmonize.")
    p_tr.add_argument("--out", type=Path, required=True, help="Output harmonized table path.")

    # adapt
    p_ad = sub.add_parser(
        "adapt",
        help="Calibrate one or more unseen sites onto a frozen `toho` model using a local calibration table.",
    )
    p_ad.add_argument("--model", type=Path, required=True, help="Path to frozen .toho / .npz / .joblib model.")
    p_ad.add_argument("--calibration", type=Path, required=True, help="Calibration table for unseen site(s).")
    p_ad.add_argument("--out-model", type=Path, required=True, help="Output path for the adapted model.")
    p_ad.add_argument("--include-subjects", action="store_true", help=_INCLUDE_SUBJECTS_HELP)
    p_ad.add_argument(
        "--site-name",
        type=str,
        default=None,
        help="Optional single site name overriding site_col in the calibration table.",
    )
    p_ad.add_argument(
        "--batch-col",
        type=str,
        default=None,
        help="For multi-batch models, specifies which executed batch column to calibrate.",
    )
    p_ad.add_argument(
        "--no-quantile",
        action="store_true",
        help="Disable quantile knot registration for adapted sites (use affine double-shrinkage BW-OT only).",
    )
    p_ad.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an already-registered site map.",
    )

    # audit
    p_au = sub.add_parser("audit", help="Audit raw vs. harmonized tables and print/save diagnostics.")
    p_au.add_argument("--raw", type=Path, required=True, help="Raw input table.")
    p_au.add_argument("--harmonized", type=Path, required=True, help="Harmonized table.")
    p_au.add_argument("--features", type=str, default=None, help="Comma-separated feature column names.")
    p_au.add_argument("--features-prefix", type=str, default=None, help="Feature column prefix.")
    p_au.add_argument(
        "--site-col",
        type=str,
        default="site_id",
        help="Site/batch column name, comma-separated multi-batch columns, or 'none'.",
    )
    p_au.add_argument("--covar-cols", type=str, default=None, help="Comma-separated biological covariates.")
    p_au.add_argument(
        "--spline-cols",
        type=str,
        default=None,
        help="Comma-separated numeric covariates modeled with cubic B-splines for adjusted eta^2.",
    )
    p_au.add_argument(
        "--nuisance-cols",
        type=str,
        default=None,
        help="Comma-separated nuisance/IQM columns to audit for attenuation.",
    )
    p_au.add_argument(
        "--subject-col",
        type=str,
        default=None,
        help="Subject column for repeated measures: keeps all rows of a subject in one fold.",
    )
    p_au.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    p_au.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional path (.png/.pdf/.svg) to write a 2x2 harmonization visual report (requires toho[plot]).",
    )
    p_au.add_argument("--no-classifiers", action="store_true", help="Skip cross-validated LR/RF site classifiers.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the `toho` CLI with optional explicit argument list `argv` and return exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("always", TohoRegimeWarning)
        warnings.showwarning = _print_warning
        return _run_command(parser, args)


def _print_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    """Print a warning to stderr as one plain line, without the source location."""
    del category, filename, lineno, line
    print(f"warning: {message}", file=file if file is not None else sys.stderr)


def _run_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run the parsed subcommand and return its exit code."""

    if args.command == "fit-transform":
        df = _read_table(args.input)
        fcols = _resolve_feature_cols(df, args.features, args.features_prefix)
        if fcols is None:
            raise ValueError("Provide --features or --features-prefix for `toho fit-transform`.")
        site_col_parsed = _parse_site_col(args.site_col)
        covars = _parse_csv_arg(args.covar_cols)
        fit_only_covars = _parse_csv_arg(args.fit_only_covar_cols)
        splines = _parse_csv_arg(args.spline_cols)
        nuisance_cols = _parse_csv_arg(args.nuisance_cols)
        nuisance_splines = _parse_csv_arg(args.nuisance_spline_cols)
        cov_shrink: CovShrinkageMode = args.cov_shrinkage
        mean_shrink: MeanShrinkageMode = args.mean_shrinkage
        lme_solver: LMESolverMode = args.lme_solver
        batch_order: BatchOrderMode = args.batch_order
        mb_strategy: MultibatchStrategy = args.multibatch_strategy

        harm = TohoHarmonizer(
            feature_cols=fcols,
            site_col=site_col_parsed,
            covar_cols=covars,
            spline_cols=splines,
            nuisance_cols=nuisance_cols,
            nuisance_spline_cols=nuisance_splines,
            nuisance_ridge_alpha=_parse_nuisance_alpha(args.nuisance_ridge_alpha),
            orthogonalize_nuisance=not bool(args.no_orthogonalize_nuisance),
            nuisance_cv_groups=args.nuisance_cv_groups,
            batch_order=batch_order,
            batch_min_eta2=float(args.batch_min_eta2),
            multibatch_strategy=mb_strategy,
            batch_min_cov_relevance=float(args.batch_min_cov_relevance),
            subject_col=args.subject_col,
            random_slope_col=args.random_slope_col,
            lme_solver=lme_solver,
            quantile_pre=_parse_quantile_pre(args.quantile_pre),
            quantile_auto_min_n=int(args.quantile_auto_min_n),
            quantile_shrinkage_n0=float(args.quantile_shrinkage_n0),
            cov_shrinkage=cov_shrink,
            mean_shrinkage=mean_shrink,
            reference_site=args.reference_site,
            n_knots=int(args.n_knots),
            ridge_alpha=float(args.ridge_alpha),
            barycenter_iter=int(args.barycenter_iter),
            heteroscedastic=bool(args.heteroscedastic),
            scale_ridge_alpha=float(args.scale_ridge_alpha),
            robust=_parse_quantile_pre(args.robust),
            domain_mode=args.domain_mode,
            on_confounded=args.on_confounded,
            fit_only_covar_cols=fit_only_covars,
        )
        harm_df = harm.fit_transform(df)
        assert isinstance(harm_df, pd.DataFrame)
        _write_table(harm_df, args.out)

        if args.save_model is not None:
            harm.save(args.save_model, include_subjects=args.include_subjects)

        all_nuis = list(dict.fromkeys(list(nuisance_cols or []) + list(nuisance_splines or []))) or None
        report_covars = [*(covars or []), *(fit_only_covars or [])] or None
        if args.audit or args.audit_json is not None:
            audit = audit_harmonization(
                df,
                harm_df,
                feature_cols=harm.feature_cols_,
                site_col=site_col_parsed,
                covar_cols=report_covars,
                spline_cols=splines,
                nuisance_cols=all_nuis,
                run_classifiers=not args.no_classifiers,
                extra_warnings=harm.fit_warnings_,
                subject_col=args.subject_col,
                fit_scope="same_rows",
            )
            if args.audit_json is not None:
                args.audit_json.parent.mkdir(parents=True, exist_ok=True)
                args.audit_json.write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
            print(audit.summary())

        if args.plot_out is not None:
            plot_site_col = (
                site_col_parsed[-1] if isinstance(site_col_parsed, list) else site_col_parsed
            )
            if plot_site_col is None:
                raise ValueError("--plot-out requires a categorical --site-col for site-grouped plots.")
            from toho.plotting import _import_matplotlib, plot_harmonization_report

            plt, _, _ = _import_matplotlib()
            fig = plot_harmonization_report(
                df,
                harm_df,
                harm.feature_cols_,
                site_col=plot_site_col,
                covar_cols=report_covars,
                spline_cols=splines,
                subject_col=args.subject_col,
                time_col=args.random_slope_col,
                save_path=args.plot_out,
            )
            plt.close(fig)
        return 0

    if args.command == "transform":
        harm = TohoHarmonizer.load(args.model)
        df = _read_table(args.input)
        harm_df = harm.transform(df)
        assert isinstance(harm_df, pd.DataFrame)
        _write_table(harm_df, args.out)
        return 0

    if args.command == "adapt":
        harm = TohoHarmonizer.load(args.model)
        cal_df = _read_table(args.calibration)
        adapted = harm.adapt_unseen_site(
            cal_df,
            site_name=args.site_name,
            batch_col=args.batch_col,
            allow_quantile=not args.no_quantile,
            overwrite=bool(args.overwrite),
            inplace=False,
        )
        adapted.save(args.out_model, include_subjects=args.include_subjects)
        return 0

    if args.command == "audit":
        raw_df = _read_table(args.raw)
        harm_df = _read_table(args.harmonized)
        fcols = _resolve_feature_cols(raw_df, args.features, args.features_prefix)
        if fcols is None:
            raise ValueError("Provide --features or --features-prefix for `toho audit`.")
        site_col_parsed = _parse_site_col(args.site_col)
        covars = _parse_csv_arg(args.covar_cols)
        splines = _parse_csv_arg(args.spline_cols)
        nuisance_cols = _parse_csv_arg(args.nuisance_cols)
        audit = audit_harmonization(
            raw_df,
            harm_df,
            feature_cols=fcols,
            site_col=site_col_parsed,
            covar_cols=covars,
            spline_cols=splines,
            nuisance_cols=nuisance_cols,
            run_classifiers=not args.no_classifiers,
            subject_col=args.subject_col,
        )
        print(audit.summary())
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
        if args.plot_out is not None:
            plot_site_col = (
                site_col_parsed[-1] if isinstance(site_col_parsed, list) else site_col_parsed
            )
            if plot_site_col is None:
                raise ValueError("--plot-out requires a categorical --site-col for site-grouped plots.")
            from toho.plotting import _import_matplotlib, plot_harmonization_report

            plt, _, _ = _import_matplotlib()
            fig = plot_harmonization_report(
                raw_df,
                harm_df,
                fcols,
                site_col=plot_site_col,
                covar_cols=covars,
                spline_cols=splines,
                save_path=args.plot_out,
            )
            plt.close(fig)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
