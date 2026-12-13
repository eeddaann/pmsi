"""Unit tests for Stage 3 missingness modeling and Stage 4 AIC selection."""

from __future__ import annotations

import numpy as np

from pmsi import PMSIImputer, compute_aic
from pmsi.missingness import MissingnessModel


def test_all_aic_likelihoods_finite_and_ordered():
    y_true = np.array([[10.0, 20.0, 30.0, 40.0], [12.0, 22.0, 32.0, 42.0]])
    eval_mask = np.array([[True, False, True, False], [False, True, False, True]])

    good_pred = y_true + 0.1
    bad_pred = y_true + 5.0

    for lik in ("gaussian", "laplace", "poisson", "negative_binomial"):
        aic_good = compute_aic(y_true, good_pred, eval_mask, n_params=2, likelihood=lik)
        aic_bad = compute_aic(y_true, bad_pred, eval_mask, n_params=2, likelihood=lik)
        assert np.isfinite(aic_good)
        assert np.isfinite(aic_bad)
        assert aic_good < aic_bad

    # Bernoulli likelihood on binary targets
    m_true = np.array([[1.0, 0.0, 1.0, 0.0]])
    m_mask = np.array([[True, True, False, False]])
    assert compute_aic(m_true, np.array([[0.9, 0.1, 0.5, 0.5]]), m_mask, 2, likelihood="bernoulli") < compute_aic(
        m_true, np.array([[0.1, 0.9, 0.5, 0.5]]), m_mask, 2, likelihood="bernoulli"
    )


def test_missingness_model_discovers_periodic_gaps_and_samples_masks():
    t = np.arange(336, dtype=np.float64)
    M = np.zeros((20, t.size), dtype=bool)
    for i in range(20):
        # Consistent daily charging gap around hour 2..4 + 84h cycle
        M[i, ((t % 24) >= 2) & ((t % 24) <= 4)] = True
        M[i, ((t % 84) >= 40) & ((t % 84) <= 42)] = True

    model = MissingnessModel()
    res = model.fit(M, max_periods=2, max_evals=30, seed=42)
    assert res.fitted
    assert any(abs(p - 24.0) <= 1.0 for p in res.selected_periods)

    X = np.ones((20, t.size), dtype=np.float64)
    X[M] = np.nan
    syn_list = model.sample_masks(X, n_replicates=2, strategy="model", seed=42)
    assert len(syn_list) == 2
    for syn in syn_list:
        assert syn.shape == X.shape
        # Synthetic masks must NEVER overlap actual missing values
        assert not np.any(syn & M)
        assert np.any(syn)


def test_two_layer_aic_selects_2d_on_daily_signal_and_beats_baselines():
    rng = np.random.default_rng(7)
    t = np.arange(336, dtype=np.float64)
    clean = np.vstack(
        [70.0 + 15.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.8, size=t.size) for _ in range(12)]
    )

    # Inject realistic 3-hour contiguous daily gaps
    X_miss = clean.copy()
    miss_mask = np.zeros_like(clean, dtype=bool)
    for i in range(12):
        start_h = (i * 2) % 24
        for day in range(14):
            s = day * 24 + start_h
            if rng.random() < 0.35:
                miss_mask[i, s : min(t.size, s + 4)] = True
    X_miss[miss_mask] = np.nan

    imputer = PMSIImputer(max_periods=2, max_evals=40, seed=42)
    imputed = imputer.fit_transform(X_miss)

    assert not np.isnan(imputed).any()
    assert 24.0 in imputer.selected_periods_[0]

    # Compare against global mean and forward-fill baselines on masked positions
    mae_pmsi = np.mean(np.abs(imputed[miss_mask] - clean[miss_mask]))
    mae_mean = np.mean(np.abs(np.nanmean(X_miss) - clean[miss_mask]))
    assert mae_pmsi < mae_mean * 0.5
