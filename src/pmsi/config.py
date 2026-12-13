"""Typed configuration and fit-result dataclasses for PMSI."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PeriodCandidate:
    """A candidate periodicity discovered via spectral analysis.

    Attributes
    ----------
    period :
        Period length in time steps (e.g., ``24.0`` for daily on hourly data).
    magnitude :
        Cohort-averaged spectral amplitude at this frequency.
    frequency :
        Frequency in cycles per step (``1.0 / period``).
    snr :
        Ratio of peak magnitude to the median spectral background.
    """

    period: float
    magnitude: float
    frequency: float
    snr: float


@dataclass(frozen=True)
class ScaleEvaluation:
    """Evaluation summary for a single candidate periodicity configuration.

    Attributes
    ----------
    periods :
        Periodicities used for this configuration (empty tuple ``()`` for 1D baseline).
    kernel_sizes :
        Kernel window sizes ordered as ``(base_step, *periods)``.
    stddevs :
        Calibrated Gaussian kernel standard deviations ordered as ``(base_step, *periods)``.
    aic :
        Achieved AIC value under the selected likelihood.
    n_evals :
        Number of objective evaluations performed during bandwidth optimization.
    detrend_period :
        Optional period-scale residual baseline period used for this evaluation.
    """

    periods: tuple[float, ...]
    kernel_sizes: tuple[int, ...]
    stddevs: tuple[float, ...]
    aic: float
    n_evals: int
    detrend_period: float | None = None


@dataclass
class MissingnessFitResult:
    """Fitted missingness-mechanism metadata for a feature or pooled cohort."""

    candidate_periods: list[PeriodCandidate] = field(default_factory=list)
    selected_periods: tuple[float, ...] = ()
    kernel_sizes: tuple[int, ...] = (7,)
    stddevs: tuple[float, ...] = (1.0,)
    aic_table: list[ScaleEvaluation] = field(default_factory=list)
    empirical_missing_rate: float = 0.0
    fitted: bool = False


@dataclass
class CrossFeatureFitResult:
    """Fitted AIC-gated multivariate Ridge coupling parameters for one target feature."""

    enabled: bool = False
    companion_indices: tuple[int, ...] = ()
    companion_means: tuple[float, ...] = ()
    companion_stds: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()
    intercept: float = 0.0
    alpha: float = 0.0
    temporal_aic: float = 0.0
    coupled_aic: float = 0.0


@dataclass
class FeatureFitResult:
    """Fitted observation imputation metadata for a single feature (or shared mode)."""

    feature_index: int
    candidate_periods: list[PeriodCandidate] = field(default_factory=list)
    selected_periods: tuple[float, ...] = ()
    kernel_sizes: tuple[int, ...] = (7,)
    stddevs: tuple[float, ...] = (1.0,)
    aic_table: list[ScaleEvaluation] = field(default_factory=list)
    missingness: MissingnessFitResult = field(default_factory=MissingnessFitResult)
    cohort_mean: float = 0.0
    detrend_period: float | None = None
    cross_feature: CrossFeatureFitResult = field(default_factory=CrossFeatureFitResult)
