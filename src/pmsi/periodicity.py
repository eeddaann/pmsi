"""Stage 1: Spectral periodicity discovery for observations and missingness masks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import detrend, find_peaks, peak_prominences

from .config import PeriodCandidate


def discover_periodicities(
    X_2d: np.ndarray,
    *,
    is_mask: bool = False,
    max_periods: int = 3,
    min_period: int = 2,
    max_period: int | None = None,
    min_prominence_ratio: float = 3.0,
    min_period_ratio: float = 1.05,
    integer_snap_tol: float = 0.02,
    filter_harmonics: bool = False,
) -> list[PeriodCandidate]:
    """Identify dominant periodicities via cohort-averaged DFT magnitude spectra.

    Parameters
    ----------
    X_2d :
        2D array of shape ``(n_samples, n_steps)``. For ``is_mask=False``, missing
        entries are ``np.nan``. For ``is_mask=True``, entries are binary indicators
        where ``1`` indicates missingness and ``0`` indicates observed.
    is_mask :
        Whether ``X_2d`` represents binary missingness indicators rather than values.
    max_periods :
        Maximum number of candidate periodicities to return.
    min_period :
        Minimum period length (in steps) to consider.
    max_period :
        Maximum period length (in steps) to consider. Clamped to ``n_steps // 2``.
    min_prominence_ratio :
        Minimum required ratio of peak magnitude (or prominence + background) to the
        median spectral floor.
    min_period_ratio :
        Minimum multiplicative separation between retained periods to avoid duplicate
        adjacent spectral bins.
    integer_snap_tol :
        Relative tolerance within which near-integer periods are snapped to exact
        integers (facilitating exact tensor folding).
    filter_harmonics :
        If True, suppress peaks that are exact integer sub-harmonics (``P_strong / k``)
        of an already accepted stronger period.

    Returns
    -------
    list[PeriodCandidate]
        Candidate periodicities sorted in descending order of spectral magnitude.
    """
    arr = np.asarray(X_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_samples, n_steps), got shape {arr.shape}.")

    n_samples, n_steps = arr.shape
    if max_periods <= 0 or n_samples == 0 or n_steps < 2 * min_period:
        return []

    eff_max_period = n_steps // 2 if max_period is None else min(int(max_period), n_steps // 2)
    if eff_max_period < min_period:
        return []

    spec_sum = np.zeros(n_steps // 2 + 1, dtype=np.float64)
    n_valid_series = 0

    for i in range(n_samples):
        row = arr[i]
        if is_mask:
            series = np.where(np.isnan(row), 0.0, row)
        else:
            obs = ~np.isnan(row)
            if not np.any(obs):
                continue
            mean_val = float(np.mean(row[obs]))
            series = np.where(obs, row, mean_val)

        if np.ptp(series) <= 1e-12:
            continue

        centered = series - float(np.mean(series))
        if not is_mask and n_steps >= 12:
            centered = detrend(centered, type="linear")
        spec_sum += np.abs(np.fft.rfft(centered))
        n_valid_series += 1

    if n_valid_series == 0:
        return []

    avg_mag = spec_sum / float(n_valid_series)
    freqs = np.fft.rfftfreq(n_steps, d=1.0)

    # Restrict to valid period bounds (exclude DC bin freqs == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        periods_all = np.where(freqs > 0.0, 1.0 / freqs, np.inf)

    valid_idx = np.where((freqs > 0.0) & (periods_all >= float(min_period)) & (periods_all <= float(eff_max_period)))[0]
    if valid_idx.size == 0:
        return []

    valid_mag = avg_mag[valid_idx]
    valid_freqs = freqs[valid_idx]
    valid_periods = periods_all[valid_idx]

    bg = max(float(np.median(valid_mag)), 1e-12)

    # Pad ends with background floor so boundary peaks (e.g., period == T // 2) are detectable
    padded_mag = np.concatenate(([bg], valid_mag, [bg]))
    peaks, _ = find_peaks(padded_mag)
    if peaks.size == 0:
        return []

    prominences = peak_prominences(padded_mag, peaks)[0]
    raw_candidates: list[PeriodCandidate] = []

    for peak_pos, prom in zip(peaks, prominences, strict=True):
        idx = int(peak_pos) - 1
        mag = float(valid_mag[idx])
        snr = mag / bg
        if prom <= 0.0:
            continue
        if snr < min_prominence_ratio and (prom / bg + 1.0) < min_prominence_ratio:
            continue

        period = float(valid_periods[idx])
        rounded = round(period)
        if rounded >= min_period and abs(period - rounded) / period <= integer_snap_tol:
            period = float(int(rounded))

        raw_candidates.append(
            PeriodCandidate(
                period=period,
                magnitude=mag,
                frequency=float(valid_freqs[idx]),
                snr=float(snr),
            )
        )

    if not raw_candidates:
        return []

    # Sort descending by spectral magnitude
    raw_candidates.sort(key=lambda c: c.magnitude, reverse=True)

    selected: list[PeriodCandidate] = []
    for cand in raw_candidates:
        too_close = any(max(cand.period, s.period) / min(cand.period, s.period) < min_period_ratio for s in selected)
        if too_close:
            continue

        if filter_harmonics and any(_is_subharmonic(cand.period, s.period) for s in selected):
            continue

        selected.append(cand)
        if len(selected) >= max_periods:
            break

    return selected


def _is_subharmonic(candidate_p: float, stronger_p: float, tol: float = 0.03) -> bool:
    """Return True if ``candidate_p`` is an integer divisor ``stronger_p / k`` (k >= 2)."""
    if candidate_p >= stronger_p:
        return False
    ratio = stronger_p / candidate_p
    k = round(ratio)
    return k >= 2 and abs(ratio - k) / ratio <= tol


def validate_candidate_periods(
    periods: Sequence[float] | None,
    n_steps: int,
    *,
    min_period: int = 2,
) -> list[float]:
    """Filter user-provided periodicities to valid bounds ``[min_period, n_steps // 2]``."""
    if not periods:
        return []

    max_p = n_steps // 2
    valid: list[float] = []
    for raw_p in periods:
        p = float(raw_p)
        if not np.isfinite(p) or p < float(min_period) or p > float(max_p):
            continue
        # Snap near-integers gently if very close
        rounded = round(p)
        if abs(p - rounded) <= 1e-6:
            p = float(int(rounded))
        if not any(abs(p - prev) <= 1e-6 for prev in valid):
            valid.append(p)
    return valid
