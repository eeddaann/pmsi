"""Periodic Multi-Scale Imputation (PMSI) for partially-observed time series."""

from .aic import SUPPORTED_LIKELIHOODS, compute_aic
from .config import CrossFeatureFitResult, FeatureFitResult, MissingnessFitResult, PeriodCandidate, ScaleEvaluation
from .diagnostics import fit_report_dict, summarize_fit
from .folding import can_fold_exact, fold_batch, unfold_batch
from .imputer import PMSIImputer
from .kernel import masked_gaussian_convolve_batch, masked_gaussian_convolve_nd
from .missingness import MissingnessModel
from .periodicity import discover_periodicities, validate_candidate_periods

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_LIKELIHOODS",
    "CrossFeatureFitResult",
    "FeatureFitResult",
    "MissingnessFitResult",
    "MissingnessModel",
    "PMSIImputer",
    "PeriodCandidate",
    "ScaleEvaluation",
    "__version__",
    "can_fold_exact",
    "compute_aic",
    "discover_periodicities",
    "fit_report_dict",
    "fold_batch",
    "masked_gaussian_convolve_batch",
    "masked_gaussian_convolve_nd",
    "summarize_fit",
    "unfold_batch",
    "validate_candidate_periods",
]
