"""Separable N-D masked Gaussian convolution and gap-fallback utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import convolve1d

from .folding import boundary_indices, build_lattice_offsets, can_fold_exact, fold_batch, unfold_batch

# Small positive floor for float64 convolution denominator masks.
# Note: at sigma=0.1 and offset=1, exp(-0.5 / 0.01) ~= 1.93e-22, so using
# 1e-300 prevents small-sigma kernels from spuriously triggering mean fallback.
_MASK_EPS = 1e-300


def make_1d_gaussian_kernel(size: int, stddev: float) -> np.ndarray:
    """Create a normalized 1D odd-length Gaussian kernel."""
    k_size = int(size)
    if k_size < 1:
        k_size = 1
    if k_size % 2 == 0:
        k_size += 1
    if k_size == 1:
        return np.array([1.0], dtype=np.float64)

    sigma = max(float(stddev), 1e-5)
    center = k_size // 2
    grid = np.arange(k_size, dtype=np.float64) - center
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    k_sum = float(np.sum(kernel))
    if k_sum > 0.0:
        kernel /= k_sum
    return kernel


def resolve_kernel_sizes(
    n_dims: int,
    kernel_size: int | Sequence[int],
    axis_lengths: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Normalize ``kernel_size`` into an odd-integer tuple of length ``n_dims``."""
    if isinstance(kernel_size, (int, np.integer)):
        raw = [int(kernel_size)] * n_dims
    else:
        raw = [int(s) for s in kernel_size]
        if len(raw) < n_dims:
            raw = raw + [raw[-1] if raw else 7] * (n_dims - len(raw))
        elif len(raw) > n_dims:
            raw = raw[:n_dims]

    resolved: list[int] = []
    for idx, s in enumerate(raw):
        odd_s = max(1, s)
        if odd_s % 2 == 0:
            odd_s += 1
        if axis_lengths is not None:
            ax_len = max(1, int(axis_lengths[idx]))
            max_odd = max(1, 2 * ax_len - 1)
            if odd_s > max_odd:
                odd_s = max_odd
        resolved.append(odd_s)
    return tuple(resolved)


def _convolve_folded_exact(
    X_2d: np.ndarray,
    periods: Sequence[float],
    stddevs: Sequence[float],
    kernel_sizes: Sequence[int],
    boundary: str,
) -> np.ndarray:
    """Apply fast separable 1D masked Gaussian convolutions on nested folded tensors."""
    folded, orig_len, axis_shape, perm = fold_batch(X_2d, periods)
    n_periods = len(periods)

    # Reorder stddevs/kernel_sizes from (base, *periods) into (base, *sorted_periods)
    sorted_stddevs = [float(stddevs[0])] + [float(stddevs[1 + i]) for i in perm]
    sorted_ksizes = [int(kernel_sizes[0])] + [int(kernel_sizes[1 + i]) for i in perm]

    # Folded axes 1..n_periods+1 go from coarsest (P_q) to finest (base step=1)
    axis_stddevs = list(reversed(sorted_stddevs))
    axis_ksizes = resolve_kernel_sizes(n_periods + 1, list(reversed(sorted_ksizes)), axis_lengths=axis_shape)

    scipy_mode = "nearest" if boundary == "nearest" else "reflect"

    vals = np.where(np.isnan(folded), 0.0, folded)
    mask = (~np.isnan(folded)).astype(np.float64)

    for scale_idx, (ax_len, k_sz, sigma) in enumerate(zip(axis_shape, axis_ksizes, axis_stddevs, strict=True)):
        if ax_len <= 1 or k_sz <= 1:
            continue
        ax = scale_idx + 1
        k1d = make_1d_gaussian_kernel(k_sz, sigma)
        vals = convolve1d(vals, k1d, axis=ax, mode=scipy_mode)
        mask = convolve1d(mask, k1d, axis=ax, mode=scipy_mode)

    with np.errstate(divide="ignore", invalid="ignore"):
        imputed_folded = np.where(mask > _MASK_EPS, vals / mask, np.nan)

    return unfold_batch(imputed_folded, orig_len)


def _convolve_lattice(
    X_2d: np.ndarray,
    periods: Sequence[float],
    stddevs: Sequence[float],
    kernel_sizes: Sequence[int],
    boundary: str,
) -> np.ndarray:
    """Apply vectorized masked periodic lattice convolution for non-nested/fractional periods."""
    n_samples, n_steps = X_2d.shape
    resolved_ksizes = resolve_kernel_sizes(1 + len(periods), kernel_sizes)
    offsets, weights = build_lattice_offsets(periods, resolved_ksizes, stddevs)

    vals = np.where(np.isnan(X_2d), 0.0, X_2d)
    mask = (~np.isnan(X_2d)).astype(np.float64)

    base_idx = np.arange(n_steps, dtype=np.int64)
    num = np.zeros((n_samples, n_steps), dtype=np.float64)
    den = np.zeros((n_samples, n_steps), dtype=np.float64)

    w_thresh = 1e-4 * float(np.max(weights)) if weights.size > 0 else 0.0
    for offset, w in zip(offsets, weights, strict=True):
        if w <= 0.0 or w < w_thresh:
            continue
        shifted_idx = boundary_indices(base_idx + int(offset), n_steps, boundary=boundary)
        num += w * vals[:, shifted_idx]
        den += w * mask[:, shifted_idx]

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > _MASK_EPS, num / den, np.nan)


def _linear_interp_nan_rows(arr: np.ndarray) -> np.ndarray:
    """Fill any remaining NaNs along each row via 1D piecewise linear interpolation."""
    out = arr.copy()
    n_samples, n_steps = out.shape
    x_grid = np.arange(n_steps, dtype=np.float64)
    for i in range(n_samples):
        row = out[i]
        nans = np.isnan(row)
        if not np.any(nans):
            continue
        obs = ~nans
        if np.any(obs):
            row[nans] = np.interp(x_grid[nans], x_grid[obs], row[obs])
    return out


def estimate_local_baseline(
    X_2d: np.ndarray,
    period: float,
    fallback_fill_value: float = 0.0,
) -> np.ndarray:
    """Estimate a smooth period-scale local level baseline ``L(t)`` for residual detrending.

    Interpolates missing gaps first to avoid half-cycle phase bias, then applies a
    symmetric 1D Gaussian low-pass kernel (``sigma = max(1.5, 0.5 * P)``), preserving
    slow multi-day drifts while canceling the periodic oscillation ``S(t)``.
    """
    arr = np.asarray(X_2d, dtype=np.float64)
    n_samples, n_steps = arr.shape
    obs_mask = ~np.isnan(arr)

    filled = _linear_interp_nan_rows(arr)
    if np.isnan(filled).any():
        safe_cohort = float(fallback_fill_value) if np.isfinite(fallback_fill_value) else 0.0
        for i in range(n_samples):
            nan_row = np.isnan(filled[i])
            if np.any(nan_row):
                fill_v = float(np.mean(arr[i, obs_mask[i]])) if np.any(obs_mask[i]) else safe_cohort
                filled[i, nan_row] = fill_v

    p_int = max(2, round(float(period)))
    sigma_trend = max(1.5, 0.5 * float(p_int))
    win = min(max(5, (2 * p_int) | 1), max(5, 2 * n_steps - 1))
    if win % 2 == 0:
        win = max(3, win - 1)

    if n_steps > 1 and win > 1:
        k1d = make_1d_gaussian_kernel(win, sigma_trend)
        return convolve1d(filled, k1d, axis=1, mode="reflect")
    return filled


def masked_gaussian_convolve_batch(
    X_2d: np.ndarray,
    periods: Sequence[float],
    stddevs: Sequence[float],
    kernel_size: int | Sequence[int] = 7,
    *,
    boundary: str = "reflect",
    preserve_observed: bool = True,
    gap_fallback: str = "iterative",
    max_fallback_iters: int = 5,
    fallback_fill_value: float = 0.0,
    detrend_period: float | None = None,
) -> np.ndarray:
    """Impute missing entries in a batch ``(N, T)`` via multi-scale masked Gaussian convolution.

    Parameters
    ----------
    X_2d :
        2D float array of shape ``(n_samples, n_steps)`` with ``np.nan`` for missing values.
    periods :
        Periodicities ``(P_1, ..., P_q)`` used to fold or stride the series.
    stddevs :
        Gaussian standard deviations ordered ``(base_step, P_1, ..., P_q)``.
    kernel_size :
        Odd kernel size (scalar or per-dimension sequence).
    boundary :
        ``"reflect"`` (paper default) or ``"nearest"`` (edge padding).
    preserve_observed :
        If True, observed entries in ``X_2d`` are copied unchanged into the output.
    gap_fallback :
        Strategy when a contiguous gap exceeds the kernel support:
        ``"iterative"`` runs progressive masked-convolution dilation followed by 1D
        linear interpolation and mean fallback; ``"mean"`` jumps directly to per-series
        / cohort mean fallback.
    max_fallback_iters :
        Maximum dilation passes for ``gap_fallback="iterative"``.
    fallback_fill_value :
        Cohort-level fallback value if an entire series is ``NaN``.
    detrend_period :
        Optional primary period for local period-scale baseline removal prior to
        periodic convolution (improves accuracy on drifting non-stationary signals).
    """
    if boundary not in ("reflect", "nearest"):
        raise ValueError(f"Unsupported boundary '{boundary}'. Expected 'reflect' or 'nearest'.")
    if gap_fallback not in ("iterative", "mean"):
        raise ValueError(f"Unsupported gap_fallback '{gap_fallback}'. Expected 'iterative' or 'mean'.")

    arr = np.asarray(X_2d, dtype=np.float64).copy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_samples, n_steps), got shape {arr.shape}.")

    obs_mask = ~np.isnan(arr)
    baseline: np.ndarray | None = None
    work_arr = arr
    eff_fallback = fallback_fill_value
    if detrend_period is not None and len(periods) >= 1:
        baseline = estimate_local_baseline(arr, detrend_period, fallback_fill_value=fallback_fill_value)
        work_arr = np.where(obs_mask, arr - baseline, np.nan)
        eff_fallback = 0.0

    n_dims = 1 + len(periods)
    if len(stddevs) != n_dims:
        raise ValueError(f"Expected {n_dims} stddevs for periods {tuple(periods)}, got {len(stddevs)}.")
    k_sizes = resolve_kernel_sizes(n_dims, kernel_size)

    use_exact = can_fold_exact(periods)

    def _single_pass(cur: np.ndarray, cur_stddevs: Sequence[float]) -> np.ndarray:
        if use_exact:
            return _convolve_folded_exact(cur, periods, cur_stddevs, k_sizes, boundary=boundary)
        return _convolve_lattice(cur, periods, cur_stddevs, k_sizes, boundary=boundary)

    pred = _single_pass(work_arr, stddevs)
    out = np.where(obs_mask, work_arr, pred) if preserve_observed else pred

    # Fallback passes for wide contiguous gaps
    if gap_fallback == "iterative" and np.isnan(out).any():
        cur_stddevs = np.asarray(stddevs, dtype=np.float64)
        for it in range(max_fallback_iters):
            if it >= 1:
                cur_stddevs = np.minimum(cur_stddevs * 1.5, 20.0)
            pred_it = _single_pass(out, cur_stddevs)
            out = np.where(obs_mask, work_arr, pred_it) if preserve_observed else pred_it
            if not np.isnan(out).any():
                break

        if np.isnan(out).any():
            interp_out = _linear_interp_nan_rows(out)
            out = np.where(obs_mask, work_arr, interp_out) if preserve_observed else interp_out

    # Guaranteed NaN-free final fallback: per-series observed mean -> fallback_fill_value -> 0.0
    if np.isnan(out).any():
        safe_cohort = float(eff_fallback) if np.isfinite(eff_fallback) else 0.0
        for i in range(out.shape[0]):
            nan_row = np.isnan(out[i])
            if np.any(nan_row):
                fill_v = float(np.mean(work_arr[i, obs_mask[i]])) if np.any(obs_mask[i]) else safe_cohort
                out[i, nan_row] = fill_v

    if baseline is not None:
        out = baseline + out
        if preserve_observed:
            out = np.where(obs_mask, arr, out)

    return out


def masked_gaussian_convolve_nd(
    arr_nd: np.ndarray,
    stddevs: Sequence[float],
    kernel_sizes: Sequence[int],
    *,
    boundary: str = "nearest",
    fallback_fill_value: float | None = None,
) -> np.ndarray:
    """Direct N-D separable masked Gaussian convolution on an already-folded tensor.

    Preserves observed values and uses edge/reflect padding matching ``scipy.ndimage.convolve1d``.
    """
    arr = np.asarray(arr_nd, dtype=np.float64).copy()
    ndim = arr.ndim
    if len(stddevs) != ndim or len(kernel_sizes) != ndim:
        raise ValueError(f"Expected {ndim} stddevs and kernel_sizes for {ndim}D array.")

    k_sizes = resolve_kernel_sizes(ndim, kernel_sizes, axis_lengths=arr.shape)
    scipy_mode = "nearest" if boundary == "nearest" else "reflect"

    obs_mask = ~np.isnan(arr)
    vals = np.where(obs_mask, arr, 0.0)
    mask = obs_mask.astype(np.float64)

    for ax in range(ndim):
        if arr.shape[ax] <= 1 or k_sizes[ax] <= 1:
            continue
        k1d = make_1d_gaussian_kernel(k_sizes[ax], stddevs[ax])
        vals = convolve1d(vals, k1d, axis=ax, mode=scipy_mode)
        mask = convolve1d(mask, k1d, axis=ax, mode=scipy_mode)

    with np.errstate(divide="ignore", invalid="ignore"):
        imputed = np.where(mask > _MASK_EPS, vals / mask, np.nan)

    out = np.where(obs_mask, arr, imputed)
    if np.isnan(out).any():
        if fallback_fill_value is not None and np.isfinite(fallback_fill_value):
            fill_v = float(fallback_fill_value)
        elif np.any(obs_mask):
            fill_v = float(np.mean(arr[obs_mask]))
        else:
            fill_v = 0.0
        out = np.where(np.isnan(out), fill_v, out)

    return out
