"""Production-ready PMSIImputer implementing the full Periodic Multi-Scale Imputation framework."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .aic import SUPPORTED_LIKELIHOODS, compute_aic
from .config import FeatureFitResult, MissingnessFitResult, PeriodCandidate, ScaleEvaluation
from .kernel import masked_gaussian_convolve_batch, resolve_kernel_sizes
from .missingness import MissingnessModel
from .optimizer import two_layer_aic_select
from .periodicity import discover_periodicities, validate_candidate_periods


def _is_pandas_object(obj: Any) -> bool:
    """Return True if ``obj`` is a pandas Series or DataFrame without importing pandas eagerly."""
    mod = getattr(type(obj), "__module__", "")
    return mod == "pandas" or mod.startswith("pandas.")


def _to_numpy_3d(X: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize 1D/2D/3D numpy or pandas inputs into ``(N, T, F)`` float64 plus restoration metadata."""
    meta: dict[str, Any] = {
        "is_pandas": False,
        "pandas_kind": None,
        "index": None,
        "columns": None,
        "orig_ndim": None,
        "orig_dtype": None,
        "time_indexed_df": False,
    }

    if _is_pandas_object(X):
        import pandas as pd

        meta["is_pandas"] = True
        if isinstance(X, pd.Series):
            meta["pandas_kind"] = "series"
            meta["index"] = X.index
            meta["name"] = X.name
            arr = X.to_numpy(dtype=np.float64)
        elif isinstance(X, pd.DataFrame):
            meta["pandas_kind"] = "dataframe"
            meta["index"] = X.index
            meta["columns"] = X.columns
            arr = X.to_numpy(dtype=np.float64)
            if isinstance(X.index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
                meta["time_indexed_df"] = True
        else:
            raise TypeError(f"Unsupported pandas object type: {type(X)}")
        meta["orig_dtype"] = np.dtype(np.float64)
    else:
        raw = np.asarray(X)
        if raw.dtype.kind not in ("f", "i", "u", "b"):
            raise TypeError(f"Input X must have numeric dtype, got {raw.dtype}.")
        meta["orig_dtype"] = raw.dtype if raw.dtype.kind == "f" else np.dtype(np.float64)
        arr = raw.astype(np.float64, copy=True)

    if arr.size == 0:
        raise ValueError("Input X cannot be empty.")
    if arr.ndim not in (1, 2, 3):
        raise ValueError(f"Input X must be 1D, 2D, or 3D, got shape {arr.shape}.")

    # Reject +/-inf in observed entries
    if np.any(np.isinf(arr)):
        raise ValueError("Input X contains +/-inf values, which are not supported.")

    meta["orig_ndim"] = arr.ndim
    if arr.ndim == 1:
        arr_3d = arr[np.newaxis, :, np.newaxis]
    elif arr.ndim == 2:
        arr_3d = arr[np.newaxis, :, :] if meta["time_indexed_df"] else arr[:, :, np.newaxis]
    else:
        arr_3d = arr

    return arr_3d, meta


def _restore_output(imputed_3d: np.ndarray, meta: dict[str, Any]) -> Any:
    """Restore imputed 3D float64 array back into the caller's original shape and container type."""
    orig_ndim = meta["orig_ndim"]
    if orig_ndim == 1:
        arr_out = imputed_3d[0, :, 0]
    elif orig_ndim == 2:
        arr_out = imputed_3d[0, :, :] if meta.get("time_indexed_df") else imputed_3d[:, :, 0]
    else:
        arr_out = imputed_3d

    orig_dtype = meta["orig_dtype"]
    if orig_dtype is not None and np.issubdtype(orig_dtype, np.floating):
        arr_out = arr_out.astype(orig_dtype, copy=False)

    if meta["is_pandas"]:
        import pandas as pd

        if meta["pandas_kind"] == "series":
            return pd.Series(arr_out, index=meta["index"], name=meta.get("name"))
        return pd.DataFrame(arr_out, index=meta["index"], columns=meta["columns"])

    return arr_out


class PMSIImputer:
    """Periodic Multi-Scale Imputation (PMSI) for univariate and multivariate time series.

    Implements the four-stage framework from Ling, Shahmoon, Brandeau, & Yamin
    (*Scientific Reports*, 2026):
      1. Spectral periodicity discovery on missingness masks and observations.
      2. Multi-dimensional periodic tensor folding (or strided lattice for non-nested cycles).
      3. Missingness-mechanism modeling via Bernoulli AIC and synthetic mask generation.
      4. Two-layer AIC minimization across kernel bandwidths and periodic dimensionalities.

    Parameters
    ----------
    max_periods :
        Maximum number of observation periodicities to consider during dimensionality search.
    max_mask_periods :
        Maximum number of missingness-mechanism periodicities to consider.
    candidate_periods :
        Optional user-supplied candidate periodicities for observations. If None,
        periodicities are automatically discovered from the data via DFT.
    mask_candidate_periods :
        Optional user-supplied candidate periodicities for the missingness mechanism.
    kernel_size :
        Odd kernel size (scalar or per-dimension sequence). Automatically clamped when an
        axis is shorter than the kernel window.
    boundary :
        Boundary handling mode: ``"reflect"`` (paper default) or ``"nearest"``.
    likelihood :
        AIC likelihood assumption: ``"gaussian"`` (paper default), ``"bernoulli"``,
        ``"laplace"``, ``"poisson"``, or ``"negative_binomial"``.
    mask_strategy :
        How synthetic masks are generated for Stage 4 tuning: ``"model"`` (fitted periodic
        missingness mechanism), ``"empirical"`` (resampled observed masks), or ``"hybrid"``.
    gap_fallback :
        Fallback when gaps exceed the kernel support: ``"iterative"`` (progressive dilation
        and linear interpolation, recommended for production) or ``"mean"`` (strict paper
        cohort/series mean fallback).
    feature_mode :
        How multivariate inputs ``(N, T, F)`` are modeled: ``"independent"`` fits separate
        periodicities and bandwidths per feature; ``"shared"`` pools across features.
    sigma_bounds :
        ``(min_sigma, max_sigma)`` bounds for kernel Gaussian standard deviations.
    optimizer :
        Inner bandwidth optimizer: ``"scipy"`` (deterministic multi-start Powell) or
        ``"optuna"`` (TPE).
    max_evals :
        Maximum objective evaluations per candidate dimensionality.
    n_mask_replicates :
        Number of synthetic mask replicates averaged during Stage 4 optimization.
    max_fit_samples :
        Maximum number of series subsampled per feature during optimization for speed.
    min_prominence_ratio :
        Spectral SNR threshold for automatic periodicity discovery.
    seed :
        Random seed controlling subsampling, synthetic mask generation, and optimization.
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
        sigma_bounds: tuple[float, float] = (0.1, 5.0),
        optimizer: Literal["scipy", "optuna"] = "scipy",
        max_evals: int = 60,
        n_mask_replicates: int = 3,
        max_fit_samples: int = 256,
        min_prominence_ratio: float = 3.0,
        seed: int = 42,
    ) -> None:
        if likelihood not in SUPPORTED_LIKELIHOODS:
            raise ValueError(f"Unsupported likelihood '{likelihood}'. Expected one of {SUPPORTED_LIKELIHOODS}.")
        if boundary not in ("reflect", "nearest"):
            raise ValueError(f"Unsupported boundary '{boundary}'. Expected 'reflect' or 'nearest'.")
        if mask_strategy not in ("model", "empirical", "hybrid"):
            raise ValueError(
                f"Unsupported mask_strategy '{mask_strategy}'. Expected 'model', 'empirical', or 'hybrid'."
            )
        if gap_fallback not in ("iterative", "mean"):
            raise ValueError(f"Unsupported gap_fallback '{gap_fallback}'. Expected 'iterative' or 'mean'.")
        if feature_mode not in ("independent", "shared"):
            raise ValueError(f"Unsupported feature_mode '{feature_mode}'. Expected 'independent' or 'shared'.")

        self.max_periods = int(max_periods)
        self.max_mask_periods = int(max_mask_periods)
        self.candidate_periods = tuple(float(p) for p in candidate_periods) if candidate_periods is not None else None
        self.mask_candidate_periods = (
            tuple(float(p) for p in mask_candidate_periods) if mask_candidate_periods is not None else None
        )
        self.kernel_size = kernel_size
        self.boundary = boundary
        self.likelihood = likelihood
        self.mask_strategy = mask_strategy
        self.gap_fallback = gap_fallback
        self.feature_mode = feature_mode
        self.sigma_bounds = (float(sigma_bounds[0]), float(sigma_bounds[1]))
        self.optimizer = optimizer
        self.max_evals = int(max_evals)
        self.n_mask_replicates = max(1, int(n_mask_replicates))
        self.max_fit_samples = max(1, int(max_fit_samples))
        self.min_prominence_ratio = float(min_prominence_ratio)
        self.seed = int(seed)

        self.n_features_: int | None = None
        self.n_steps_: int | None = None
        self.feature_results_: list[FeatureFitResult] = []
        self.is_fitted_: bool = False

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Scikit-learn compatible parameter getter."""
        del deep
        return {
            "max_periods": self.max_periods,
            "max_mask_periods": self.max_mask_periods,
            "candidate_periods": self.candidate_periods,
            "mask_candidate_periods": self.mask_candidate_periods,
            "kernel_size": self.kernel_size,
            "boundary": self.boundary,
            "likelihood": self.likelihood,
            "mask_strategy": self.mask_strategy,
            "gap_fallback": self.gap_fallback,
            "feature_mode": self.feature_mode,
            "sigma_bounds": self.sigma_bounds,
            "optimizer": self.optimizer,
            "max_evals": self.max_evals,
            "n_mask_replicates": self.n_mask_replicates,
            "max_fit_samples": self.max_fit_samples,
            "min_prominence_ratio": self.min_prominence_ratio,
            "seed": self.seed,
        }

    def set_params(self, **params: Any) -> PMSIImputer:
        """Scikit-learn compatible parameter setter."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for PMSIImputer.")
            setattr(self, key, value)
        self.is_fitted_ = False
        self.feature_results_ = []
        return self

    def fit(
        self,
        X: Any,
        val_X: Any | None = None,
        val_X_ori: Any | None = None,
    ) -> PMSIImputer:
        """Fit periodicity structures, missingness mechanism, and kernel bandwidths on ``X``.

        Parameters
        ----------
        X :
            1D ``(T,)``, 2D ``(N, T)``, or 3D ``(N, T, F)`` array or pandas Series/DataFrame.
        val_X :
            Optional held-out validation input with artificial missing values.
        val_X_ori :
            Optional complete ground truth corresponding to ``val_X``. When both ``val_X``
            and ``val_X_ori`` are provided, true held-out validation errors are included in
            the two-layer AIC optimization.
        """
        X_3d, _ = _to_numpy_3d(X)
        n_samples, n_steps, n_features = X_3d.shape
        self.n_features_ = n_features
        self.n_steps_ = n_steps

        val_3d: np.ndarray | None = None
        val_ori_3d: np.ndarray | None = None
        if val_X is not None and val_X_ori is not None:
            val_3d, _ = _to_numpy_3d(val_X)
            val_ori_3d, _ = _to_numpy_3d(val_X_ori)
            if val_3d.shape[1:] != (n_steps, n_features) or val_ori_3d.shape != val_3d.shape:
                raise ValueError("val_X and val_X_ori must match (n_steps, n_features) of X.")

        self.feature_results_ = []

        if self.feature_mode == "shared" and n_features > 1:
            # Pool all features as independent (N * F, T) series
            pooled = X_3d.transpose(0, 2, 1).reshape(n_samples * n_features, n_steps)
            v_pool = None
            vo_pool = None
            if val_3d is not None and val_ori_3d is not None:
                v_pool = val_3d.transpose(0, 2, 1).reshape(-1, n_steps)
                vo_pool = val_ori_3d.transpose(0, 2, 1).reshape(-1, n_steps)
            shared_res = self._fit_2d(pooled, feature_index=0, val_2d=v_pool, val_ori_2d=vo_pool, seed=self.seed)
            for f_idx in range(n_features):
                obs_f = X_3d[:, :, f_idx]
                valid_f = ~np.isnan(obs_f)
                f_mean = float(np.mean(obs_f[valid_f])) if np.any(valid_f) else shared_res.cohort_mean
                self.feature_results_.append(
                    FeatureFitResult(
                        feature_index=f_idx,
                        candidate_periods=list(shared_res.candidate_periods),
                        selected_periods=shared_res.selected_periods,
                        kernel_sizes=shared_res.kernel_sizes,
                        stddevs=shared_res.stddevs,
                        aic_table=list(shared_res.aic_table),
                        missingness=shared_res.missingness,
                        cohort_mean=f_mean,
                    )
                )
        else:
            for f_idx in range(n_features):
                v_f = val_3d[:, :, f_idx] if val_3d is not None else None
                vo_f = val_ori_3d[:, :, f_idx] if val_ori_3d is not None else None
                res_f = self._fit_2d(
                    X_3d[:, :, f_idx],
                    feature_index=f_idx,
                    val_2d=v_f,
                    val_ori_2d=vo_f,
                    seed=self.seed + 37 * f_idx,
                )
                self.feature_results_.append(res_f)

        self.is_fitted_ = True
        return self

    def _fit_2d(
        self,
        X_2d: np.ndarray,
        *,
        feature_index: int,
        val_2d: np.ndarray | None,
        val_ori_2d: np.ndarray | None,
        seed: int,
    ) -> FeatureFitResult:
        """Run Stages 1-4 on a single 2D slice ``(N, T)``."""
        _n_samples, n_steps = X_2d.shape
        obs_mask = ~np.isnan(X_2d)
        cohort_mean = float(np.mean(X_2d[obs_mask])) if np.any(obs_mask) else 0.0

        # Stage 3a: Fit missingness mechanism on binary mask tensor
        miss_model = MissingnessModel()
        miss_res = miss_model.fit(
            np.isnan(X_2d),
            max_periods=self.max_mask_periods,
            candidate_periods=self.mask_candidate_periods,
            kernel_size=self.kernel_size,
            boundary=self.boundary,
            sigma_bounds=self.sigma_bounds,
            optimizer=self.optimizer,
            max_evals=min(40, self.max_evals),
            max_fit_samples=self.max_fit_samples,
            min_prominence_ratio=self.min_prominence_ratio,
            seed=seed,
        )

        # If all entries in X_2d are missing or sequence is degenerate, return 1D fallback
        if np.sum(obs_mask) < 2 or n_steps < 2:
            k_sizes = resolve_kernel_sizes(1, self.kernel_size, axis_lengths=(n_steps,))
            return FeatureFitResult(
                feature_index=feature_index,
                candidate_periods=[],
                selected_periods=(),
                kernel_sizes=k_sizes,
                stddevs=(1.0,),
                aic_table=[ScaleEvaluation(periods=(), kernel_sizes=k_sizes, stddevs=(1.0,), aic=0.0, n_evals=0)],
                missingness=miss_res,
                cohort_mean=cohort_mean,
            )

        # Stage 1: Discover candidate periodicities on observations
        if self.candidate_periods is not None:
            valid_p = validate_candidate_periods(self.candidate_periods, n_steps)
            cand_objs = [
                PeriodCandidate(period=float(p), magnitude=1.0, frequency=1.0 / float(p), snr=1.0) for p in valid_p
            ]
        else:
            cand_objs = discover_periodicities(
                X_2d,
                is_mask=False,
                max_periods=self.max_periods,
                min_prominence_ratio=self.min_prominence_ratio,
            )
            valid_p = [c.period for c in cand_objs]

        # Build evaluation pairs for Stage 4 two-layer AIC optimization
        eval_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if val_2d is not None and val_ori_2d is not None:
            val_ind = np.isnan(val_2d) & (~np.isnan(val_ori_2d))
            if np.any(val_ind):
                if val_2d.shape[0] > self.max_fit_samples:
                    rng_v = np.random.default_rng(seed)
                    idx_v = rng_v.choice(val_2d.shape[0], size=self.max_fit_samples, replace=False)
                    eval_batches.append((val_2d[idx_v], val_ori_2d[idx_v], val_ind[idx_v]))
                else:
                    eval_batches.append((val_2d, val_ori_2d, val_ind))

        if not eval_batches:
            rng = np.random.default_rng(seed)
            # Prefer series that have at least 2 observed points for hold-out evaluation
            eligible_rows = np.where(np.sum(obs_mask, axis=1) >= 2)[0]
            if eligible_rows.size == 0:
                k_sizes = resolve_kernel_sizes(1, self.kernel_size, axis_lengths=(n_steps,))
                return FeatureFitResult(
                    feature_index=feature_index,
                    candidate_periods=cand_objs,
                    selected_periods=(),
                    kernel_sizes=k_sizes,
                    stddevs=(1.0,),
                    aic_table=[ScaleEvaluation(periods=(), kernel_sizes=k_sizes, stddevs=(1.0,), aic=0.0, n_evals=0)],
                    missingness=miss_res,
                    cohort_mean=cohort_mean,
                )

            if eligible_rows.size > self.max_fit_samples:
                chosen_rows = rng.choice(eligible_rows, size=self.max_fit_samples, replace=False)
            else:
                chosen_rows = eligible_rows
            X_sub = X_2d[chosen_rows]
            syn_masks = miss_model.sample_masks(
                X_sub,
                n_replicates=self.n_mask_replicates,
                strategy=self.mask_strategy,
                seed=seed + 7,
            )
            for syn in syn_masks:
                if not np.any(syn):
                    continue
                X_masked = X_sub.copy()
                X_masked[syn] = np.nan
                eval_batches.append((X_masked, X_sub, syn))

        if not eval_batches:
            k_sizes = resolve_kernel_sizes(1, self.kernel_size, axis_lengths=(n_steps,))
            return FeatureFitResult(
                feature_index=feature_index,
                candidate_periods=cand_objs,
                selected_periods=(),
                kernel_sizes=k_sizes,
                stddevs=(1.0,),
                aic_table=[ScaleEvaluation(periods=(), kernel_sizes=k_sizes, stddevs=(1.0,), aic=0.0, n_evals=0)],
                missingness=miss_res,
                cohort_mean=cohort_mean,
            )

        # Stage 4: Two-layer AIC optimization (Paper Eq. 4-6)
        def eval_fn(periods: tuple[float, ...], stddevs: np.ndarray) -> float:
            aic_vals: list[float] = []
            for x_masked, x_true, eval_mask in eval_batches:
                pred = masked_gaussian_convolve_batch(
                    x_masked,
                    periods=periods,
                    stddevs=stddevs,
                    kernel_size=self.kernel_size,
                    boundary=self.boundary,
                    preserve_observed=True,
                    gap_fallback=self.gap_fallback,
                    max_fallback_iters=2,
                    fallback_fill_value=cohort_mean,
                )
                aic_vals.append(
                    compute_aic(
                        x_true,
                        pred,
                        eval_mask,
                        n_params=1 + len(periods),
                        likelihood=self.likelihood,
                    )
                )
            return float(np.mean(aic_vals))

        best_periods, best_stddevs, aic_table = two_layer_aic_select(
            eval_fn,
            valid_p,
            kernel_sizes_fn=lambda n_dims: resolve_kernel_sizes(n_dims, self.kernel_size),
            sigma_bounds=self.sigma_bounds,
            optimizer=self.optimizer,
            max_evals=self.max_evals,
            seed=seed,
        )

        return FeatureFitResult(
            feature_index=feature_index,
            candidate_periods=cand_objs,
            selected_periods=best_periods,
            kernel_sizes=resolve_kernel_sizes(1 + len(best_periods), self.kernel_size),
            stddevs=best_stddevs,
            aic_table=aic_table,
            missingness=miss_res,
            cohort_mean=cohort_mean,
        )

    def transform(self, X: Any) -> Any:
        """Impute missing values in ``X`` using the fitted periodic multi-scale kernels."""
        if not self.is_fitted_:
            raise RuntimeError("PMSIImputer must be fitted before calling transform() or impute().")

        X_3d, meta = _to_numpy_3d(X)
        if X_3d.shape[2] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {X_3d.shape[2]}.")

        if not np.isnan(X_3d).any():
            return _restore_output(X_3d, meta)

        out_3d = X_3d.copy()
        for f_idx, res in enumerate(self.feature_results_):
            slice_f = out_3d[:, :, f_idx]
            if not np.isnan(slice_f).any():
                continue
            out_3d[:, :, f_idx] = masked_gaussian_convolve_batch(
                slice_f,
                periods=res.selected_periods,
                stddevs=res.stddevs,
                kernel_size=self.kernel_size,
                boundary=self.boundary,
                preserve_observed=True,
                gap_fallback=self.gap_fallback,
                fallback_fill_value=res.cohort_mean,
            )

        return _restore_output(out_3d, meta)

    def impute(self, X: Any) -> Any:
        """Alias for :meth:`transform`."""
        return self.transform(X)

    def fit_transform(self, X: Any, val_X: Any | None = None, val_X_ori: Any | None = None) -> Any:
        """Fit on ``X`` and return imputed ``X``."""
        return self.fit(X, val_X=val_X, val_X_ori=val_X_ori).transform(X)

    @property
    def discovered_periods_(self) -> list[list[float]]:
        """Candidate periodicities discovered per feature."""
        return [[c.period for c in r.candidate_periods] for r in self.feature_results_]

    @property
    def selected_periods_(self) -> list[tuple[float, ...]]:
        """AIC-optimal periodicities selected per feature."""
        return [r.selected_periods for r in self.feature_results_]

    @property
    def optimal_stddevs_(self) -> list[tuple[float, ...]]:
        """Calibrated kernel standard deviations selected per feature."""
        return [r.stddevs for r in self.feature_results_]

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize fitted parameters and hyperparameters into a JSON-safe dictionary."""
        return {
            "params": self.get_params(),
            "n_features_": self.n_features_,
            "n_steps_": self.n_steps_,
            "is_fitted_": self.is_fitted_,
            "feature_results_": [asdict(r) for r in self.feature_results_],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> PMSIImputer:
        """Reconstruct a fitted :class:`PMSIImputer` from a serialized state dictionary."""
        params = dict(state["params"])
        instance = cls(**params)
        instance.n_features_ = state["n_features_"]
        instance.n_steps_ = state["n_steps_"]
        instance.is_fitted_ = bool(state["is_fitted_"])

        restored_features: list[FeatureFitResult] = []
        for raw_f in state["feature_results_"]:
            raw_m = raw_f["missingness"]
            miss_res = MissingnessFitResult(
                candidate_periods=[PeriodCandidate(**c) for c in raw_m["candidate_periods"]],
                selected_periods=tuple(raw_m["selected_periods"]),
                kernel_sizes=tuple(raw_m["kernel_sizes"]),
                stddevs=tuple(raw_m["stddevs"]),
                aic_table=[
                    ScaleEvaluation(
                        periods=tuple(e["periods"]),
                        kernel_sizes=tuple(e["kernel_sizes"]),
                        stddevs=tuple(e["stddevs"]),
                        aic=float(e["aic"]),
                        n_evals=int(e["n_evals"]),
                    )
                    for e in raw_m["aic_table"]
                ],
                empirical_missing_rate=float(raw_m["empirical_missing_rate"]),
                fitted=bool(raw_m["fitted"]),
            )
            restored_features.append(
                FeatureFitResult(
                    feature_index=int(raw_f["feature_index"]),
                    candidate_periods=[PeriodCandidate(**c) for c in raw_f["candidate_periods"]],
                    selected_periods=tuple(raw_f["selected_periods"]),
                    kernel_sizes=tuple(raw_f["kernel_sizes"]),
                    stddevs=tuple(raw_f["stddevs"]),
                    aic_table=[
                        ScaleEvaluation(
                            periods=tuple(e["periods"]),
                            kernel_sizes=tuple(e["kernel_sizes"]),
                            stddevs=tuple(e["stddevs"]),
                            aic=float(e["aic"]),
                            n_evals=int(e["n_evals"]),
                        )
                        for e in raw_f["aic_table"]
                    ],
                    missingness=miss_res,
                    cohort_mean=float(raw_f["cohort_mean"]),
                )
            )
        instance.feature_results_ = restored_features
        return instance

    def save(self, path: str | Path) -> None:
        """Save fitted imputer state safely to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_state_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> PMSIImputer:
        """Load a saved :class:`PMSIImputer` from a JSON file."""
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as fh:
            state = json.load(fh)
        return cls.from_state_dict(state)
