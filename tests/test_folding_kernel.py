"""Unit tests for Stage 2 tensor folding and masked Gaussian convolution."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from pmsi.folding import can_fold_exact, fold_batch, unfold_batch
from pmsi.kernel import masked_gaussian_convolve_batch, masked_gaussian_convolve_nd


def _make_2d_gaussian(y_size: int, x_size: int, y_std: float, x_std: float) -> np.ndarray:
    """Reference separable 2D Gaussian kernel matching astropy.Gaussian2DKernel."""
    gy = np.exp(-0.5 * ((np.arange(y_size) - y_size // 2) / y_std) ** 2)
    gx = np.exp(-0.5 * ((np.arange(x_size) - x_size // 2) / x_std) ** 2)
    k = np.outer(gy, gx)
    return k / k.sum()


def test_fold_unfold_roundtrip_non_divisible():
    X = np.arange(2 * 700, dtype=np.float64).reshape(2, 700)
    folded, orig_len, axis_shape, perm = fold_batch(X, (24.0, 168.0))
    assert orig_len == 700
    assert axis_shape == (5, 7, 24)
    assert perm == (0, 1)
    # Trailing padded entries are NaN
    assert np.isnan(folded[:, 4, :, :]).any()
    unfolded = unfold_batch(folded, orig_len)
    assert np.array_equal(unfolded, X)


def test_can_fold_exact():
    assert can_fold_exact(())
    assert can_fold_exact((24,))
    assert can_fold_exact((24, 168))
    assert can_fold_exact((168, 24))
    assert not can_fold_exact((24, 84))
    assert not can_fold_exact((24.5,))


def test_2d_separable_parity_with_dense_kernel():
    rng = np.random.default_rng(42)
    img = rng.random((28, 24))
    img[5, 5] = np.nan
    img[10, 15] = np.nan
    img[0, 0] = np.nan
    img[27, 23] = np.nan

    y_std, x_std = 2.0, 1.5
    # Dense reference with nearest/edge padding matching pmsi_core.py
    kernel_2d = _make_2d_gaussian(7, 7, y_std=y_std, x_std=x_std)
    padded = np.pad(img.copy(), mode="edge", pad_width=3)
    obs = (~np.isnan(padded)).astype(np.float64)
    vals = np.where(np.isnan(padded), 0.0, padded)
    num = convolve(vals, kernel_2d, mode="nearest")
    den = convolve(obs, kernel_2d, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = np.where(np.isnan(img), (num / den)[3:-3, 3:-3], img)

    # 1. Direct N-D helper
    out_nd = masked_gaussian_convolve_nd(img, stddevs=[y_std, x_std], kernel_sizes=[7, 7], boundary="nearest")
    assert np.allclose(out_nd, ref, atol=1e-12)

    # 2. Batch folded fast path (periods=(24,), stddevs=[x_std, y_std])
    batch = img.reshape(1, -1)
    out_batch = masked_gaussian_convolve_batch(
        batch,
        periods=(24,),
        stddevs=(x_std, y_std),
        kernel_size=7,
        boundary="nearest",
        gap_fallback="mean",
    ).reshape(28, 24)
    assert np.allclose(out_batch, ref, atol=1e-12)


def test_small_sigma_no_spurious_mean_fallback():
    # Regression test: at sigma=0.1, weight at lag 1 is ~1.93e-22.
    # Naive 1e-12 thresholds drop valid neighbors and fall back to the mean!
    series = np.array([[10.0, np.nan, 20.0, 30.0, 40.0, 50.0]], dtype=np.float64)
    out = masked_gaussian_convolve_batch(
        series,
        periods=(),
        stddevs=(0.1,),
        kernel_size=7,
        boundary="reflect",
        gap_fallback="mean",
    )
    # Lag +1 and -1 are equidistant (10.0 and 20.0) -> exact average 15.0 (NOT series mean 30.0)
    assert np.isclose(out[0, 1], 15.0, atol=1e-6)


def test_non_nested_periods_and_wide_gap_fallback():
    rng = np.random.default_rng(9)
    t = np.arange(504, dtype=np.float64)
    # Signal with 84h periodicity (non-nested with 24h)
    base = 50.0 + 10.0 * np.cos(2.0 * np.pi * t / 84.0)
    X = np.vstack([base + rng.normal(0.0, 0.2, size=t.size) for _ in range(3)])
    # Wide contiguous 20-step gap (wider than 1D kernel size 7)
    X[:, 200:220] = np.nan

    out = masked_gaussian_convolve_batch(
        X,
        periods=(24.0, 84.0),  # non-nested -> strided lattice path
        stddevs=(0.5, 0.3, 1.0),
        kernel_size=7,
        boundary="reflect",
        gap_fallback="iterative",
    )
    assert out.shape == X.shape
    assert not np.isnan(out).any()
    # Original observed entries preserved exactly
    obs = ~np.isnan(X)
    assert np.array_equal(out[obs], X[obs])
    # Imputed gap should track the 84h wave closely
    assert np.mean(np.abs(out[0, 200:220] - base[200:220])) < 1.5
