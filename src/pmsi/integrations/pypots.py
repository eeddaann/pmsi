"""PyPOTS BaseImputer adapter for Periodic Multi-Scale Imputation (PMSI)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ..imputer import PMSIImputer

try:
    import h5py
    import torch
    from pypots.imputation.base import BaseImputer
    from pypots.utils.logging import logger
except ImportError as exc:  # pragma: no cover - triggered only when pypots extra is absent
    raise ImportError(
        "PyPOTS integration requires `pypots`, `torch`, and `h5py`. Install via `pip install pmsi[pypots]`."
    ) from exc


def _load_set_arrays(data_set: dict | str, *, file_type: str = "hdf5", include_ori: bool = False) -> tuple[Any, Any]:
    """Load ``X`` (and optionally ``X_ori``) from a PyPOTS dict or HDF5 file path."""
    if isinstance(data_set, str):
        if file_type != "hdf5":
            raise ValueError(f"Unsupported file_type '{file_type}'. Only 'hdf5' is supported.")
        with h5py.File(data_set, "r") as fh:
            X = fh["X"][:]
            X_ori = fh["X_ori"][:] if include_ori and "X_ori" in fh else None
        return X, X_ori

    if isinstance(data_set, dict):
        X = data_set["X"]
        X_ori = data_set.get("X_ori") if include_ori else None
        return X, X_ori

    raise TypeError(f"Expected dict or file path string, got {type(data_set)}.")


def _to_numpy_3d_checked(X: Any) -> np.ndarray:
    """Convert list/ndarray/torch.Tensor to a validated 3D float64 numpy array."""
    if isinstance(X, torch.Tensor):
        arr = X.detach().cpu().numpy()
    elif isinstance(X, list):
        arr = np.asarray(X)
    else:
        arr = np.asarray(X)

    if arr.ndim != 3:
        raise ValueError(
            f"Input X should have 3 dimensions [n_samples, n_steps, n_features], but got shape {arr.shape}."
        )
    return arr.astype(np.float64, copy=False)


class _PMSIStateModule(torch.nn.Module):
    """Lightweight nn.Module container enabling PyPOTS save()/load() checkpoint compatibility."""

    def __init__(self, imputer: PMSIImputer) -> None:
        super().__init__()
        self.imputer = imputer

    def get_extra_state(self) -> dict[str, Any]:
        return self.imputer.to_state_dict()

    def set_extra_state(self, state: dict[str, Any]) -> None:
        if state:
            self.imputer = PMSIImputer.from_state_dict(state)


class PMSI(BaseImputer):
    """Periodic Multi-Scale Imputation (PMSI) model following the PyPOTS ``BaseImputer`` contract.

    Parameters
    ----------
    max_periods :
        Maximum number of candidate periodicities for observations.
    max_mask_periods :
        Maximum number of candidate periodicities for the missingness mechanism.
    candidate_periods :
        Optional explicit observation periodicities.
    mask_candidate_periods :
        Optional explicit missingness periodicities.
    kernel_size :
        Odd Gaussian kernel window size (scalar or per-dimension sequence).
    boundary :
        Boundary padding mode (``"reflect"`` or ``"nearest"``).
    likelihood :
        AIC likelihood criterion (``"gaussian"``, ``"bernoulli"``, ``"laplace"``,
        ``"poisson"``, or ``"negative_binomial"``).
    mask_strategy :
        Synthetic mask sampling strategy (``"model"``, ``"empirical"``, or ``"hybrid"``).
    gap_fallback :
        Long-gap fallback strategy (``"iterative"`` or ``"mean"``).
    feature_mode :
        Multivariate strategy: ``"independent"`` or ``"shared"``.
    sigma_bounds :
        Search bounds ``(min_sigma, max_sigma)`` for Gaussian kernel bandwidths.
    optimizer :
        Bandwidth optimizer backend (``"scipy"`` or ``"optuna"``).
    max_evals :
        Optimization budget per dimensionality.
    n_mask_replicates :
        Number of synthetic mask replicates evaluated per AIC step.
    max_fit_samples :
        Maximum training samples used during AIC calibration.
    min_prominence_ratio :
        Spectral SNR threshold for periodicity discovery.
    seed :
        Random seed.
    device :
        PyPOTS device argument (kept for BaseImputer compatibility; PMSI runs on CPU).
    saving_path :
        Optional directory for automatic PyPOTS checkpoint saving.
    model_saving_strategy :
        PyPOTS checkpoint strategy (``None``, ``"best"``, ``"better"``, or ``"all"``).
    verbose :
        Whether to emit PyPOTS info logs.
    """

    def __init__(
        self,
        max_periods: int = 3,
        max_mask_periods: int = 2,
        candidate_periods: Sequence[float] | None = None,
        mask_candidate_periods: Sequence[float] | None = None,
        kernel_size: int | Sequence[int] = 7,
        boundary: Literal["reflect", "nearest"] = "reflect",
        likelihood: Literal["gaussian", "bernoulli", "laplace", "poisson", "negative_binomial"] = "gaussian",
        mask_strategy: Literal["model", "empirical", "hybrid"] = "model",
        gap_fallback: Literal["iterative", "mean"] = "iterative",
        feature_mode: Literal["independent", "shared"] = "independent",
        detrend_mode: Literal["auto", "none", "residual"] = "auto",
        cross_feature: Literal["auto", "none", "ridge"] = "auto",
        n_jobs: int = 1,
        sigma_bounds: tuple[float, float] = (0.1, 5.0),
        optimizer: Literal["scipy", "optuna"] = "scipy",
        max_evals: int = 40,
        n_mask_replicates: int = 2,
        max_fit_samples: int = 256,
        min_prominence_ratio: float = 3.0,
        seed: int = 42,
        device: str | torch.device | list | None = None,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ) -> None:
        super().__init__(
            device=device,
            enable_amp=False,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        self.max_periods = max_periods
        self.max_mask_periods = max_mask_periods
        self.candidate_periods = tuple(candidate_periods) if candidate_periods is not None else None
        self.mask_candidate_periods = tuple(mask_candidate_periods) if mask_candidate_periods is not None else None
        self.kernel_size = kernel_size
        self.boundary = boundary
        self.likelihood = likelihood
        self.mask_strategy = mask_strategy
        self.gap_fallback = gap_fallback
        self.feature_mode = feature_mode
        self.detrend_mode = detrend_mode
        self.cross_feature = cross_feature
        self.n_jobs = n_jobs
        self.sigma_bounds = sigma_bounds
        self.optimizer = optimizer
        self.max_evals = max_evals
        self.n_mask_replicates = n_mask_replicates
        self.max_fit_samples = max_fit_samples
        self.min_prominence_ratio = min_prominence_ratio
        self.seed = seed

        self.model = _PMSIStateModule(
            PMSIImputer(
                max_periods=max_periods,
                max_mask_periods=max_mask_periods,
                candidate_periods=candidate_periods,
                mask_candidate_periods=mask_candidate_periods,
                kernel_size=kernel_size,
                boundary=boundary,
                likelihood=likelihood,
                mask_strategy=mask_strategy,
                gap_fallback=gap_fallback,
                feature_mode=feature_mode,
                detrend_mode=detrend_mode,
                cross_feature=cross_feature,
                n_jobs=n_jobs,
                sigma_bounds=sigma_bounds,
                optimizer=optimizer,
                max_evals=max_evals,
                n_mask_replicates=n_mask_replicates,
                max_fit_samples=max_fit_samples,
                min_prominence_ratio=min_prominence_ratio,
                seed=seed,
            )
        )

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        """Fit PMSI periodicities, missingness model, and kernel bandwidths on ``train_set``."""
        X_raw, _ = _load_set_arrays(train_set, file_type=file_type, include_ori=False)
        X_np = _to_numpy_3d_checked(X_raw)

        val_np = None
        val_ori_np = None
        if val_set is not None:
            v_raw, vo_raw = _load_set_arrays(val_set, file_type=file_type, include_ori=True)
            if vo_raw is not None:
                val_np = _to_numpy_3d_checked(v_raw)
                val_ori_np = _to_numpy_3d_checked(vo_raw)
            else:
                logger.warning("val_set provided without 'X_ori'; PMSI will use synthetic masks from train_set.")

        self.model.imputer.fit(X_np, val_X=val_np, val_X_ori=val_ori_np)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> dict[str, np.ndarray | torch.Tensor]:
        """Impute missing entries in ``test_set`` and return ``{'imputation': ...}``."""
        del kwargs
        X_raw, _ = _load_set_arrays(test_set, file_type=file_type, include_ori=False)
        is_tensor = isinstance(X_raw, torch.Tensor)
        orig_device = X_raw.device if is_tensor else None
        orig_dtype = X_raw.dtype if is_tensor else None

        X_np = _to_numpy_3d_checked(X_raw)
        imputed_np = self.model.imputer.transform(X_np)

        if is_tensor:
            imputed_out: np.ndarray | torch.Tensor = torch.from_numpy(imputed_np).to(
                device=orig_device, dtype=orig_dtype
            )
        elif isinstance(X_raw, np.ndarray) and np.issubdtype(X_raw.dtype, np.floating):
            imputed_out = imputed_np.astype(X_raw.dtype, copy=False)
        else:
            imputed_out = imputed_np

        return {"imputation": imputed_out}

    def impute(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> np.ndarray | torch.Tensor:
        """Convenience wrapper returning the imputed array directly."""
        return self.predict(test_set, file_type=file_type, **kwargs)["imputation"]
