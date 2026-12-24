"""Measure the offset that harmonization leaves at a site with few rows.

The table gives the mean squared offset left at the small site, relative to the large sites, with
`mean_shrinkage="none"` and with `"eb"`. For crossed models it also gives the share of the coil effect that
the small site keeps. See `plans/mean-shrinkage-other-stages.md`.

    python -m benchmarks.small_sites --seeds 40
    python -m benchmarks.small_sites --seeds 5 --models crossed --rows 1 3
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from benchmarks.metrics import batch_effect_kept, small_site_error
from toho import SimulatedCohort, TohoHarmonizer, TohoRegimeWarning, simulate_cohort

N_LARGE = 200
SMALL_SITE = "Site_5"

# Model name: preset, estimator options
MODELS: dict[str, tuple[str, dict[str, Any]]] = {
    "single": ("small_site_shrinkage", {"quantile_pre": False}),
    "heteroscedastic": ("small_site_heteroscedastic", {"heteroscedastic": True, "quantile_pre": False}),
    "quantile": ("small_site_shrinkage", {"quantile_pre": True}),
    "quantile_auto": ("small_site_skewed", {"quantile_pre": "auto"}),
    "crossed": ("small_site_crossed", {"site_col": ["site_id", "coil"]}),
    "crossed_parents": ("small_site_crossed_parents", {"site_col": ["vendor", "site_id", "coil"]}),
}


def make_cohort(model: str, n_small: int, offset_sd: float, seed: int) -> SimulatedCohort:
    """Return the preset cohort of `model`, with `n_small` training rows at the small site."""
    counts = (N_LARGE,) * 5 + (n_small,)
    return simulate_cohort(MODELS[model][0], n_train_per_site=counts, site_shift_sd=offset_sd, seed=seed)


def measure(model: str, cohort: SimulatedCohort, mean_shrinkage: str) -> dict[str, float]:
    """Fit `model` on the training rows and measure what is left in the test rows of the small site."""
    fcols = cohort.feature_cols
    options: dict[str, Any] = {"site_col": "site_id", **MODELS[model][1]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TohoRegimeWarning)
        harmonizer = TohoHarmonizer(
            feature_cols=fcols, covar_cols=cohort.covar_cols, mean_shrinkage=mean_shrinkage, **options
        ).fit(cohort.train_df)
        harmonized = harmonizer.transform(cohort.test_df)
    x_harm = harmonized[fcols].to_numpy(dtype=np.float64)
    sites = cohort.test_df["site_id"].to_numpy()
    result = {"error": small_site_error(x_harm, cohort.x_true_test, sites, SMALL_SITE)}
    if "coil_shifts" in cohort.metadata:
        small = sites == SMALL_SITE
        result["coil_kept"] = batch_effect_kept(
            x_harm[small],
            cohort.x_true_test[small],
            cohort.test_df["coil"].to_numpy()[small],
            cohort.metadata["coil_shifts"],
        )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 3, 10, 40])
    parser.add_argument("--offset-sd", nargs="+", type=float, default=[0.0, 0.3, 1.0, 3.0])
    args = parser.parse_args(argv)

    print(f"{'model':16s} {'SD':>4s} {'n':>4s} {'none':>7s} {'eb':>7s} {'coil kept (eb)':>15s}")
    for model in args.models:
        for offset_sd in args.offset_sd:
            for n_small in args.rows:
                runs: dict[str, list[dict[str, float]]] = {"none": [], "eb": []}
                for seed in range(args.seeds):
                    cohort = make_cohort(model, n_small, offset_sd, seed)
                    for option, results in runs.items():
                        results.append(measure(model, cohort, option))
                none, eb = (float(np.mean([r["error"] for r in runs[k]])) for k in ("none", "eb"))
                line = f"{model:16s} {offset_sd:4.1f} {n_small:4d} {none:7.3f} {eb:7.3f}"
                if "coil_kept" in runs["eb"][0]:
                    line += f" {np.mean([r['coil_kept'] for r in runs['eb']]):15.0%}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
