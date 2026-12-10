"""`toho`: Transport-Optimal Harmonization Operator.

Lightweight, leakage-free, multivariate multi-site / multi-batch harmonization for tabular
scientific data using Double-Shrinkage Bures-Wasserstein Optimal Transport (`BW-OT`),
Empirical-Bayes `Shrink-Quantile + BW-OT`, heteroscedastic `BW-OT-LS`, and longitudinal
(`ridge_blup` / exact Profile `reml`, optional random slopes) harmonization.

Public Modules & Exports
------------------------
- Core estimator & functional API: `TohoHarmonizer` (alias `BWOTHarmonizer`), `harmonize_table`,
  `TohoRegimeWarning`.
- Optimal transport primitives: `BuresWassersteinMap`, `compute_bures_wasserstein_barycenter`,
  `monge_brenier_map`, `sym_psd_sqrt`, `sym_psd_inv`.
- Marginal quantile pre-alignment: `QuantileBarycenterMap`.
- Biological mean & log-scale covariates: `CovariateDesignEncoder`, `fit_covariate_effects`,
  `fit_covariate_and_site_effects`, `fit_log_scale_effects`.
- Longitudinal mixed-effects residualization: `LongitudinalLMEEffects`, `LMESolverMode`.
- Diagnostics & auditing: `HarmonizationAudit`, `audit_harmonization`.
- Synthetic cohort simulator: `simulate_cohort`, `SimulationSpec`, `SimulatedCohort`,
  `list_simulation_presets`, `describe_simulation_presets`, `SIMULATION_PRESETS`.
"""

from toho.covariates import (
    CovariateDesignEncoder,
    fit_covariate_and_site_effects,
    fit_covariate_effects,
    fit_log_scale_effects,
)
from toho.diagnostics import HarmonizationAudit, audit_harmonization
from toho.estimator import (
    BWOTHarmonizer,
    TohoHarmonizer,
    TohoRegimeWarning,
    harmonize_table,
)
from toho.longitudinal import LMESolverMode, LongitudinalLMEEffects
from toho.quantile import QuantileBarycenterMap
from toho.simulation import (
    SIMULATION_PRESETS,
    SimulatedCohort,
    SimulationSpec,
    describe_simulation_presets,
    list_simulation_presets,
    simulate_cohort,
)
from toho.transport import (
    BuresWassersteinMap,
    compute_bures_wasserstein_barycenter,
    monge_brenier_map,
    sym_psd_inv,
    sym_psd_sqrt,
)

__version__ = "0.1.0"

__all__ = [
    "BWOTHarmonizer",
    "BuresWassersteinMap",
    "CovariateDesignEncoder",
    "HarmonizationAudit",
    "LMESolverMode",
    "LongitudinalLMEEffects",
    "QuantileBarycenterMap",
    "SIMULATION_PRESETS",
    "SimulatedCohort",
    "SimulationSpec",
    "TohoHarmonizer",
    "TohoRegimeWarning",
    "__version__",
    "audit_harmonization",
    "compute_bures_wasserstein_barycenter",
    "describe_simulation_presets",
    "fit_covariate_and_site_effects",
    "fit_covariate_effects",
    "fit_log_scale_effects",
    "harmonize_table",
    "list_simulation_presets",
    "monge_brenier_map",
    "simulate_cohort",
    "sym_psd_inv",
    "sym_psd_sqrt",
]
