"""Unit tests for Stage 1 spectral periodicity discovery."""

from __future__ import annotations

import numpy as np

from pmsi.periodicity import discover_periodicities, validate_candidate_periods


def test_discover_daily_and_weekly_periods():
    rng = np.random.default_rng(123)
    t = np.arange(672, dtype=np.float64)
    signal = 70.0 + 12.0 * np.sin(2.0 * np.pi * t / 24.0) + 5.0 * np.cos(2.0 * np.pi * t / 168.0)
    cohort = np.vstack([signal + rng.normal(0.0, 1.5, size=t.size) for _ in range(10)])
    # Inject some NaNs
    cohort[0, 10:20] = np.nan
    cohort[3, 100:130] = np.nan

    cands = discover_periodicities(cohort, max_periods=3)
    periods = [c.period for c in cands]
    assert 24.0 in periods
    assert 168.0 in periods
    assert periods[0] == 24.0  # strongest component first


def test_discover_mask_charging_periods():
    t = np.arange(672, dtype=np.float64)
    # Realistic multi-hour daily gap (4h) + 84h (3.5-day) charging window (6h)
    masks = np.zeros((16, t.size), dtype=np.float64)
    for i in range(16):
        phase_24 = i % 3
        phase_84 = (i * 5) % 84
        masks[i, ((t - phase_24) % 24) < 4] = 1.0
        masks[i, ((t - phase_84) % 84) < 6] = 1.0

    cands = discover_periodicities(masks, is_mask=True, max_periods=3, min_prominence_ratio=2.5, filter_harmonics=True)
    periods = [c.period for c in cands]
    assert any(abs(p - 24.0) <= 1.0 for p in periods)
    assert any(abs(p - 84.0) <= 2.0 for p in periods)


def test_discover_edge_cases():
    # Short sequence (PyPOTS CI T=6)
    short = np.random.default_rng(0).normal(size=(8, 6))
    assert discover_periodicities(short, min_period=2) == discover_periodicities(short, min_period=2)

    # Very short T=3 (< 2 * min_period) -> empty
    assert discover_periodicities(np.ones((4, 3))) == []

    # Constant series -> empty
    assert discover_periodicities(np.full((5, 100), 42.0)) == []

    # All-NaN series -> empty
    assert discover_periodicities(np.full((5, 100), np.nan)) == []

    # Pure white noise -> should not hallucinate high-SNR periods
    noise = np.random.default_rng(7).normal(size=(5, 200))
    assert len(discover_periodicities(noise, min_prominence_ratio=4.0)) == 0


def test_validate_candidate_periods():
    assert validate_candidate_periods([1, 24, 24.0, 168, 500, np.nan], n_steps=672) == [24.0, 168.0]
    assert validate_candidate_periods([24, 168], n_steps=6) == []
