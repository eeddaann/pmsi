"""Stage 2: Periodic tensor folding and strided periodic lattice utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def can_fold_exact(periods: Sequence[float]) -> bool:
    """Return True if ``periods`` can be reshaped into an exact nested tensor.

    Exact folding requires every period to be an integer >= 2 and each larger
    period to be an integer multiple of the immediately smaller period when sorted
    ascending (e.g., ``(24, 168)``).
    """
    if len(periods) == 0:
        return True

    int_periods: list[int] = []
    for p in periods:
        rounded = round(float(p))
        if abs(float(p) - rounded) > 1e-6 or rounded < 2:
            return False
        int_periods.append(int(rounded))

    sorted_p = sorted(int_periods)
    if len(set(sorted_p)) != len(sorted_p):
        return False

    return all(sorted_p[i] % sorted_p[i - 1] == 0 for i in range(1, len(sorted_p)))


def fold_batch(
    X_2d: np.ndarray,
    periods: Sequence[float],
) -> tuple[np.ndarray, int, tuple[int, ...], tuple[int, ...]]:
    """Fold a batch of 1D time series ``(N, T)`` along nested integer periodicities.

    Parameters
    ----------
    X_2d :
        2D array of shape ``(n_samples, n_steps)``.
    periods :
        Nested candidate periodicities.

    Returns
    -------
    folded :
        Array of shape ``(n_samples, *axis_shape)`` padded on the right with ``np.nan``.
    orig_len :
        Original sequence length ``n_steps``.
    axis_shape :
        Tensor shape per sample, ordered from coarsest (outer) to finest (base step).
    perm :
        Indices mapping input ``periods`` order to sorted ascending order so callers
        can align ``stddevs`` and ``kernel_sizes``.
    """
    arr = np.asarray(X_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_samples, n_steps), got shape {arr.shape}.")

    n_samples, orig_len = arr.shape
    if len(periods) == 0:
        return arr.copy(), orig_len, (orig_len,), ()

    if not can_fold_exact(periods):
        raise ValueError(f"Periods {tuple(periods)} are not nested integer multiples and cannot be folded exactly.")

    int_periods = [round(float(p)) for p in periods]
    perm = tuple(sorted(range(len(int_periods)), key=lambda idx: int_periods[idx]))
    sorted_p = [int_periods[idx] for idx in perm]

    max_p = sorted_p[-1]
    n_outer = math.ceil(orig_len / max_p)
    padded_len = n_outer * max_p

    if padded_len > orig_len:
        pad_block = np.full((n_samples, padded_len - orig_len), np.nan, dtype=np.float64)
        padded = np.concatenate((arr, pad_block), axis=1)
    else:
        padded = arr

    # Factor dimensions from coarsest to finest:
    # (n_outer, P_q // P_{q-1}, ..., P_2 // P_1, P_1)
    factors: list[int] = [n_outer]
    for i in range(len(sorted_p) - 1, 0, -1):
        factors.append(sorted_p[i] // sorted_p[i - 1])
    factors.append(sorted_p[0])

    axis_shape = tuple(factors)
    folded = padded.reshape((n_samples, *axis_shape))
    return folded, orig_len, axis_shape, perm


def unfold_batch(folded: np.ndarray, orig_len: int) -> np.ndarray:
    """Unfold a folded batch tensor ``(N, ...)`` back to ``(N, orig_len)``."""
    n_samples = folded.shape[0]
    return folded.reshape(n_samples, -1)[:, :orig_len].copy()


def build_lattice_offsets(
    periods: Sequence[float],
    kernel_sizes: Sequence[int],
    stddevs: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D temporal offsets and normalized weights for a general periodic lattice.

    Supports non-nested or fractional periods (e.g., ``(24, 84)``) where an exact
    tensor reshape is not algebraically possible.

    Parameters
    ----------
    periods :
        Sequence of candidate periodicities ``(P_1, ..., P_q)``.
    kernel_sizes :
        Odd kernel window sizes ordered as ``(base_step, P_1, ..., P_q)``.
    stddevs :
        Gaussian standard deviations ordered as ``(base_step, P_1, ..., P_q)``.

    Returns
    -------
    unique_offsets :
        1D integer array of temporal lags ``delta_t``.
    weights :
        Normalized non-negative float64 weights summing to 1.0.
    """
    scales = (1.0, *[float(p) for p in periods])
    if len(kernel_sizes) != len(scales) or len(stddevs) != len(scales):
        raise ValueError("kernel_sizes and stddevs must match 1 + len(periods).")

    axis_offsets: list[np.ndarray] = []
    axis_weights: list[np.ndarray] = []

    for size, stddev in zip(kernel_sizes, stddevs, strict=True):
        half = int(size) // 2
        offs = np.arange(-half, half + 1, dtype=np.float64)
        sigma = max(float(stddev), 1e-5)
        w = np.exp(-0.5 * (offs / sigma) ** 2)
        w /= np.sum(w)
        axis_offsets.append(offs)
        axis_weights.append(w)

    # Accumulate Cartesian product iteratively to avoid huge temporary meshgrids
    total_offs = axis_offsets[0] * scales[0]
    total_w = axis_weights[0]

    for scale, offs, w in zip(scales[1:], axis_offsets[1:], axis_weights[1:], strict=True):
        total_offs = (total_offs[:, None] + (offs[None, :] * scale)).ravel()
        total_w = (total_w[:, None] * w[None, :]).ravel()

    int_offs = np.rint(total_offs).astype(np.int64)

    # Deduplicate overlapping temporal shifts and sum their weights
    unique_offsets, inverse = np.unique(int_offs, return_inverse=True)
    agg_weights = np.zeros(unique_offsets.shape[0], dtype=np.float64)
    np.add.at(agg_weights, inverse, total_w)

    w_sum = float(np.sum(agg_weights))
    if w_sum > 0.0:
        agg_weights /= w_sum

    return unique_offsets, agg_weights


def boundary_indices(indices: np.ndarray, length: int, boundary: str = "reflect") -> np.ndarray:
    """Map out-of-bounds 1D indices into ``[0, length - 1]`` using ``reflect`` or ``nearest``."""
    if length <= 1:
        return np.zeros_like(indices, dtype=np.int64)

    if boundary == "nearest":
        return np.clip(indices, 0, length - 1)

    if boundary == "reflect":
        # Match scipy.ndimage mode='reflect' (d c b a | a b c d | d c b a)
        period = 2 * length
        mod = np.mod(indices, period)
        return np.where(mod >= length, period - 1 - mod, mod)

    raise ValueError(f"Unsupported boundary mode '{boundary}'. Expected 'reflect' or 'nearest'.")
