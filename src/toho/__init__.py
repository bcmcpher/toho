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
- Federated harmonization (experimental): `fit_federated`, `extract_site_harmonizer`, `FederatedFitReport`,
  `SiteSchemaStats`, `SiteRound1Stats`, `SiteQuantileStats`, `SiteRound2Stats`.
- Diagnostics & auditing: `HarmonizationAudit`, `audit_harmonization`, `audit_with_refit`.
- Visual diagnostics (optional `toho[plot]`): `plot_pca_alignment`, `plot_feature_impact`,
  `plot_covariance_and_maps`, `plot_covariate_trajectory`, `plot_longitudinal_trajectories`,
  `plot_harmonization_report`, `plot_simulated_cohort_comparison`.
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
from toho.domains import DomainLinkTransform, DomainMode, FeatureDomain
from toho.estimator import (
    BatchOrderMode,
    BWOTHarmonizer,
    MultibatchStrategy,
    RobustMode,
    TohoHarmonizer,
    TohoRegimeWarning,
)
from toho.federated import (
    FederatedFitReport,
    Round1Aggregate,
    SiteQuantileStats,
    SiteRound1Stats,
    SiteRound2Stats,
    SiteSchemaStats,
    aggregate_quantile_stats,
    aggregate_round1_stats,
    aggregate_round2_stats,
    build_shared_covariate_template,
    compute_site_quantile_stats,
    compute_site_round1_stats,
    compute_site_round2_stats,
    compute_site_schema_stats,
    extract_site_harmonizer,
    fit_federated,
)
from toho.longitudinal import LMESolverMode, LongitudinalLMEEffects
from toho.nuisance import ContinuousNuisanceModel, NuisanceAlphaMode
from toho.plotting import (
    plot_covariance_and_maps,
    plot_covariate_trajectory,
    plot_feature_impact,
    plot_harmonization_report,
    plot_longitudinal_trajectories,
    plot_pca_alignment,
    plot_simulated_cohort_comparison,
)
from toho.quantile import QuantileBarycenterMap
from toho.refit_audit import audit_with_refit
from toho.simulation import (
    SIMULATION_PRESETS,
    SimulatedCohort,
    SimulationSpec,
    describe_simulation_presets,
    list_simulation_presets,
    simulate_cohort,
)
from toho.table import harmonize_table
from toho.transport import (
    BuresWassersteinMap,
    compute_batch_cov_relevance,
    compute_bures_wasserstein_barycenter,
    monge_brenier_map,
    sym_psd_inv,
    sym_psd_sqrt,
)

__version__ = "0.1.0"

__all__ = [
    "BWOTHarmonizer",
    "BatchOrderMode",
    "BuresWassersteinMap",
    "ContinuousNuisanceModel",
    "CovariateDesignEncoder",
    "DomainLinkTransform",
    "DomainMode",
    "FeatureDomain",
    "FederatedFitReport",
    "HarmonizationAudit",
    "LMESolverMode",
    "RobustMode",
    "LongitudinalLMEEffects",
    "MultibatchStrategy",
    "NuisanceAlphaMode",
    "QuantileBarycenterMap",
    "Round1Aggregate",
    "SIMULATION_PRESETS",
    "SimulatedCohort",
    "SimulationSpec",
    "SiteQuantileStats",
    "SiteRound1Stats",
    "SiteRound2Stats",
    "SiteSchemaStats",
    "TohoHarmonizer",
    "TohoRegimeWarning",
    "__version__",
    "aggregate_quantile_stats",
    "aggregate_round1_stats",
    "aggregate_round2_stats",
    "audit_harmonization",
    "audit_with_refit",
    "build_shared_covariate_template",
    "compute_batch_cov_relevance",
    "compute_bures_wasserstein_barycenter",
    "compute_site_quantile_stats",
    "compute_site_round1_stats",
    "compute_site_round2_stats",
    "compute_site_schema_stats",
    "describe_simulation_presets",
    "extract_site_harmonizer",
    "fit_covariate_and_site_effects",
    "fit_covariate_effects",
    "fit_federated",
    "fit_log_scale_effects",
    "harmonize_table",
    "list_simulation_presets",
    "monge_brenier_map",
    "plot_covariance_and_maps",
    "plot_covariate_trajectory",
    "plot_feature_impact",
    "plot_harmonization_report",
    "plot_longitudinal_trajectories",
    "plot_pca_alignment",
    "plot_simulated_cohort_comparison",
    "simulate_cohort",
    "sym_psd_inv",
    "sym_psd_sqrt",
]
