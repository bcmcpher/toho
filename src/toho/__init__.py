"""toho: Transport-Optimal Harmonization Operator (Regularized Bures-Wasserstein OT)."""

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
    "TohoHarmonizer",
    "TohoRegimeWarning",
    "__version__",
    "audit_harmonization",
    "compute_bures_wasserstein_barycenter",
    "fit_covariate_and_site_effects",
    "fit_covariate_effects",
    "fit_log_scale_effects",
    "harmonize_table",
    "monge_brenier_map",
    "sym_psd_inv",
    "sym_psd_sqrt",
]
