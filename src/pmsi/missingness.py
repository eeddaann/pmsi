"""Stage 3: Missingness mechanism modeling and synthetic mask generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .aic import compute_aic
from .config import MissingnessFitResult, PeriodCandidate
from .kernel import masked_gaussian_convolve_batch, resolve_kernel_sizes
from .optimizer import two_layer_aic_select
from .periodicity import discover_periodicities, validate_candidate_periods


def _extract_gap_lengths(mask_2d: np.ndarray) -> np.ndarray:
    """Extract contiguous missing run lengths from a 2D boolean mask."""
    lengths: list[int] = []
    for row in mask_2d:
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        lengths.extend((ends - starts).tolist())
    if not lengths:
        return np.array([1], dtype=np.int64)
    return np.asarray(lengths, dtype=np.int64)


def _calibrate_probabilities(probs: np.ndarray, target_mean: float) -> np.ndarray:
    """Shift probabilities in logit space so their mean equals ``target_mean``."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    cur_mean = float(np.mean(clipped))
    if abs(cur_mean - target_mean) < 1e-3:
        return clipped

    logits = np.log(clipped / (1.0 - clipped))
    lo, hi = -12.0, 12.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        shifted = 1.0 / (1.0 + np.exp(-(logits + mid)))
        if float(np.mean(shifted)) < target_mean:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    return np.clip(1.0 / (1.0 + np.exp(-(logits + shift))), 1e-6, 1.0 - 1e-6)


class MissingnessModel:
    """Models periodic missingness patterns via Bernoulli AIC and generates synthetic masks."""

    def __init__(self) -> None:
        self.result_: MissingnessFitResult = MissingnessFitResult()
        self._mask_pool: np.ndarray | None = None
        self._gap_lengths: np.ndarray = np.array([1], dtype=np.int64)
        self._kernel_size: int | Sequence[int] = 7
        self._boundary: str = "reflect"

    def fit(
        self,
        M_2d: np.ndarray,
        *,
        max_periods: int = 2,
        candidate_periods: Sequence[float] | None = None,
        kernel_size: int | Sequence[int] = 7,
        boundary: str = "reflect",
        sigma_bounds: tuple[float, float] = (0.1, 5.0),
        holdout_ratio: float = 0.2,
        optimizer: str = "scipy",
        max_evals: int = 50,
        max_fit_samples: int = 256,
        min_prominence_ratio: float = 3.0,
        seed: int = 42,
    ) -> MissingnessFitResult:
        """Fit the missingness mechanism on binary mask tensor ``M_2d`` (1 = missing)."""
        M = np.asarray(M_2d, dtype=bool)
        if M.ndim != 2:
            raise ValueError(f"Expected 2D mask array (n_samples, n_steps), got shape {M.shape}.")

        n_samples, n_steps = M.shape
        self._kernel_size = kernel_size
        self._boundary = boundary

        # Store empirical masks with at least one missing entry for empirical/hybrid sampling
        has_miss = np.any(M, axis=1)
        if np.any(has_miss):
            pool = M[has_miss]
            if pool.shape[0] > 512:
                rng_pool = np.random.default_rng(seed)
                idx_pool = rng_pool.choice(pool.shape[0], size=512, replace=False)
                pool = pool[idx_pool]
            self._mask_pool = pool.copy()
            self._gap_lengths = _extract_gap_lengths(pool)
        else:
            self._mask_pool = None
            self._gap_lengths = np.array([1], dtype=np.int64)

        emp_rate = float(np.mean(M)) if M.size > 0 else 0.0
        if emp_rate < 1e-4 or emp_rate > 1.0 - 1e-4 or n_steps < 4 or n_samples == 0:
            self.result_ = MissingnessFitResult(
                empirical_missing_rate=emp_rate,
                fitted=False,
            )
            return self.result_

        rng = np.random.default_rng(seed)
        if n_samples > max_fit_samples:
            sub_idx = rng.choice(n_samples, size=max_fit_samples, replace=False)
            M_sub = M[sub_idx]
        else:
            M_sub = M

        if candidate_periods is not None:
            valid_p = validate_candidate_periods(candidate_periods, n_steps)
            cand_objs = [
                PeriodCandidate(period=float(p), magnitude=1.0, frequency=1.0 / float(p), snr=1.0) for p in valid_p
            ]
        else:
            cand_objs = discover_periodicities(
                M_sub.astype(np.float64),
                is_mask=True,
                max_periods=max_periods,
                min_prominence_ratio=min_prominence_ratio,
            )
            valid_p = [c.period for c in cand_objs]

        # Build held-out indicator set Omega_i (Paper Eq. 1)
        eval_mask = rng.random(M_sub.shape) < float(np.clip(holdout_ratio, 0.05, 0.5))
        # Ensure at least one missing and one observed point exist in eval_mask when possible
        if not np.any(M_sub & eval_mask) and np.any(M_sub):
            miss_coords = np.argwhere(M_sub)
            pick = miss_coords[rng.integers(0, len(miss_coords))]
            eval_mask[pick[0], pick[1]] = True
        if not np.any((~M_sub) & eval_mask) and np.any(~M_sub):
            obs_coords = np.argwhere(~M_sub)
            pick = obs_coords[rng.integers(0, len(obs_coords))]
            eval_mask[pick[0], pick[1]] = True

        M_float = M_sub.astype(np.float64)
        M_masked = M_float.copy()
        M_masked[eval_mask] = np.nan

        def eval_fn(periods: tuple[float, ...], stddevs: np.ndarray) -> float:
            p_hat = masked_gaussian_convolve_batch(
                M_masked,
                periods=periods,
                stddevs=stddevs,
                kernel_size=kernel_size,
                boundary=boundary,
                preserve_observed=False,
                gap_fallback="mean",
                fallback_fill_value=emp_rate,
            )
            return compute_aic(
                M_float,
                p_hat,
                eval_mask,
                n_params=1 + len(periods),
                likelihood="bernoulli",
            )

        best_periods, best_stddevs, aic_table = two_layer_aic_select(
            eval_fn,
            valid_p,
            kernel_sizes_fn=lambda n_dims: resolve_kernel_sizes(n_dims, kernel_size),
            sigma_bounds=sigma_bounds,
            optimizer=optimizer,
            max_evals=max_evals,
            seed=seed,
        )

        self.result_ = MissingnessFitResult(
            candidate_periods=cand_objs,
            selected_periods=best_periods,
            kernel_sizes=resolve_kernel_sizes(1 + len(best_periods), kernel_size),
            stddevs=best_stddevs,
            aic_table=aic_table,
            empirical_missing_rate=emp_rate,
            fitted=True,
        )
        return self.result_

    def predict_probabilities(self, M_2d: np.ndarray) -> np.ndarray:
        """Estimate time-varying missingness probabilities for each series in ``M_2d``."""
        M_bool = np.asarray(M_2d, dtype=bool)
        if not self.result_.fitted:
            rate = self.result_.empirical_missing_rate if self.result_.empirical_missing_rate > 0 else 0.1
            return np.full(M_bool.shape, rate, dtype=np.float64)

        p_hat = masked_gaussian_convolve_batch(
            M_bool.astype(np.float64),
            periods=self.result_.selected_periods,
            stddevs=self.result_.stddevs,
            kernel_size=self._kernel_size,
            boundary=self._boundary,
            preserve_observed=False,
            gap_fallback="mean",
            fallback_fill_value=self.result_.empirical_missing_rate,
        )
        return np.clip(p_hat, 1e-6, 1.0 - 1e-6)

    def sample_masks(
        self,
        X_2d: np.ndarray,
        *,
        n_replicates: int = 1,
        strategy: str = "model",
        fallback_rate: float = 0.1,
        seed: int = 42,
    ) -> list[np.ndarray]:
        """Generate ``n_replicates`` synthetic boolean masks over observed positions of ``X_2d``."""
        if strategy not in ("model", "empirical", "hybrid"):
            raise ValueError(f"Unsupported mask_strategy '{strategy}'. Expected 'model', 'empirical', or 'hybrid'.")

        X = np.asarray(X_2d, dtype=np.float64)
        n_samples, n_steps = X.shape
        obs_mask = ~np.isnan(X)
        rng = np.random.default_rng(seed)

        rate = self.result_.empirical_missing_rate if self.result_.fitted else fallback_rate
        target_rate = float(np.clip(max(rate, 0.08), 0.05, 0.30))

        # Precompute fitted missingness probability field when needed
        p_field: np.ndarray | None = None
        if self.result_.fitted and strategy in ("model", "hybrid"):
            m_actual = np.isnan(X)
            p_field = self.predict_probabilities(m_actual)
            # For completely observed rows (0% missingness), borrow smoothed profile from empirical pool
            zero_rows = ~np.any(m_actual, axis=1)
            if np.any(zero_rows) and self._mask_pool is not None:
                pool_sample_idx = rng.integers(0, self._mask_pool.shape[0], size=int(np.sum(zero_rows)))
                sampled_pool = self._resize_masks(self._mask_pool[pool_sample_idx], n_steps)
                p_field[zero_rows] = self.predict_probabilities(sampled_pool)
            p_field = _calibrate_probabilities(p_field, target_rate)

        median_gap = float(np.median(self._gap_lengths))
        masks: list[np.ndarray] = []

        for rep in range(max(1, int(n_replicates))):
            use_empirical = False
            if strategy == "empirical":
                use_empirical = True
            elif strategy == "hybrid":
                use_empirical = (rep % 2 == 1) and (self._mask_pool is not None)

            if use_empirical and self._mask_pool is not None:
                pool_idx = rng.integers(0, self._mask_pool.shape[0], size=n_samples)
                raw = self._resize_masks(self._mask_pool[pool_idx], n_steps)
            elif p_field is not None:
                if median_gap > 1.5:
                    raw = self._sample_block_masks_from_probs(p_field, target_rate, n_steps, rng)
                else:
                    raw = rng.random((n_samples, n_steps)) < p_field
            else:
                raw = self._sample_fallback_masks(n_samples, n_steps, target_rate, rng)

            # Restrict synthetic mask exclusively to observed positions
            syn = raw & obs_mask

            # Safety guard: preserve at least 1 observed value and mask >= 1 where possible
            for i in range(n_samples):
                obs_idx = np.where(obs_mask[i])[0]
                if obs_idx.size < 2:
                    syn[i, :] = False
                    continue
                masked_obs = syn[i, obs_idx]
                if np.all(masked_obs):
                    keep_pos = obs_idx[rng.integers(0, obs_idx.size)]
                    syn[i, keep_pos] = False
                elif not np.any(masked_obs):
                    pick_pos = obs_idx[rng.integers(0, obs_idx.size)]
                    syn[i, pick_pos] = True

            masks.append(syn)

        return masks

    def _resize_masks(self, pool_masks: np.ndarray, target_len: int) -> np.ndarray:
        """Tile or slice empirical masks to match ``target_len``."""
        src_len = pool_masks.shape[1]
        if src_len == target_len:
            return pool_masks.copy()
        if src_len > target_len:
            return pool_masks[:, :target_len].copy()
        reps = int(np.ceil(target_len / src_len))
        return np.tile(pool_masks, (1, reps))[:, :target_len].copy()

    def _sample_block_masks_from_probs(
        self,
        p_field: np.ndarray,
        target_rate: float,
        n_steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample contiguous block masks whose start positions follow ``p_field``."""
        n_samples = p_field.shape[0]
        out = np.zeros((n_samples, n_steps), dtype=bool)
        max_block = max(2, min(int(np.percentile(self._gap_lengths, 90)), max(2, n_steps // 4)))
        mean_block = float(np.mean(np.clip(self._gap_lengths, 1, max_block)))
        expected_blocks = max(1.0, (target_rate * n_steps) / max(mean_block, 1.0))

        for i in range(n_samples):
            probs = p_field[i]
            prob_sum = float(np.sum(probs))
            weights = probs / prob_sum if prob_sum > 0 else np.full(n_steps, 1.0 / n_steps)
            n_blocks = int(rng.poisson(expected_blocks))
            if n_blocks == 0 and target_rate > 0.0:
                n_blocks = 1
            for _ in range(n_blocks):
                start = int(rng.choice(n_steps, p=weights))
                blk_len = int(np.clip(rng.choice(self._gap_lengths), 1, max_block))
                end = min(n_steps, start + blk_len)
                out[i, start:end] = True
        return out

    @staticmethod
    def _sample_fallback_masks(
        n_samples: int,
        n_steps: int,
        target_rate: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Mixed point + contiguous-block synthetic mask when training has 0% missingness."""
        out = rng.random((n_samples, n_steps)) < (0.5 * target_rate)
        if n_steps >= 6:
            blk_len = min(max(2, n_steps // 12), 12)
            for i in range(n_samples):
                if rng.random() < 0.7:
                    start = int(rng.integers(0, max(1, n_steps - blk_len + 1)))
                    out[i, start : start + blk_len] = True
        return out
