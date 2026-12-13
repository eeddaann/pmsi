"""Production edge-case and API tests for PMSIImputer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pmsi import PMSIImputer, summarize_fit


def test_short_sequence_t6():
    # Matches PyPOTS CI N_STEPS=6 fixture
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 6, 5))
    mask = rng.random(X.shape) < 0.2
    X[mask] = np.nan

    imputer = PMSIImputer(max_evals=20, seed=0)
    out = imputer.fit_transform(X)
    assert out.shape == X.shape
    assert not np.isnan(out).any()


def test_zero_missing_train_and_test():
    rng = np.random.default_rng(1)
    t = np.arange(120, dtype=np.float64)
    X_clean = np.vstack([np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.1, size=t.size) for _ in range(5)])
    X_clean_orig = X_clean.copy()

    imputer = PMSIImputer(max_evals=20, seed=1).fit(X_clean)
    assert not imputer.feature_results_[0].missingness.fitted

    # Test with 0% missingness -> exact copy
    out_clean = imputer.transform(X_clean)
    assert np.allclose(out_clean, X_clean_orig)
    assert np.array_equal(X_clean, X_clean_orig)  # input immutability

    # Test with missingness on fitted imputer
    X_test = X_clean.copy()
    X_test[0, 20:25] = np.nan
    out_test = imputer.transform(X_test)
    assert not np.isnan(out_test).any()
    assert np.mean(np.abs(out_test[0, 20:25] - X_clean[0, 20:25])) < 0.3


def test_all_missing_sample_and_all_missing_feature():
    X = np.array(
        [
            [[1.0, np.nan], [2.0, np.nan], [3.0, np.nan], [4.0, np.nan]],
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]],
        ],
        dtype=np.float64,
    )
    imputer = PMSIImputer(max_evals=15, seed=2)
    out = imputer.fit_transform(X)
    assert not np.isnan(out).any()
    # Feature 1 is 100% NaN -> falls back cleanly to 0.0
    assert np.allclose(out[:, :, 1], 0.0)
    # Sample 1, feature 0 is 100% NaN -> falls back to feature 0 cohort mean (2.5)
    assert np.allclose(out[1, :, 0], 2.5)


def test_extreme_missingness_and_single_series():
    rng = np.random.default_rng(3)
    t = np.arange(200, dtype=np.float64)
    X_1d = 10.0 + 3.0 * np.sin(2.0 * np.pi * t / 24.0)
    # Keep only 3% observed (>95% missing)
    keep = rng.random(t.size) < 0.03
    X_1d[~keep] = np.nan
    X_1d[10] = 11.5  # ensure >= 2 observed

    imputer = PMSIImputer(max_evals=15, seed=3)
    out = imputer.fit_transform(X_1d)
    assert out.shape == (200,)
    assert not np.isnan(out).any()
    assert np.allclose(out[keep], X_1d[keep])


def test_pandas_and_dtype_preservation():
    idx = pd.date_range("2026-01-01", periods=48, freq="h")
    df = pd.DataFrame(
        {"hr": np.sin(np.arange(48) * 2 * np.pi / 24) + 70.0, "steps": np.arange(48, dtype=float)},
        index=idx,
    )
    df.iloc[5:8, 0] = np.nan
    df.iloc[12, 1] = np.nan

    imputer = PMSIImputer(max_evals=15, seed=4)
    out_df = imputer.fit_transform(df)
    assert isinstance(out_df, pd.DataFrame)
    assert out_df.index.equals(idx)
    assert list(out_df.columns) == ["hr", "steps"]
    assert not out_df.isna().any().any()

    # Series
    ser = df["hr"].copy()
    out_ser = PMSIImputer(max_evals=15, seed=4).fit_transform(ser)
    assert isinstance(out_ser, pd.Series)
    assert out_ser.index.equals(idx)
    assert not out_ser.isna().any()

    # float32 preservation
    arr32 = df.to_numpy(dtype=np.float32).T  # (2, 48)
    out32 = PMSIImputer(max_evals=15, seed=4).fit_transform(arr32)
    assert out32.dtype == np.float32
    assert not np.isnan(out32).any()


def test_validation_errors_and_determinism_and_save_load(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        PMSIImputer().fit(np.array([]))

    with pytest.raises(ValueError, match="inf"):
        PMSIImputer().fit(np.array([1.0, np.inf, 3.0]))

    with pytest.raises(RuntimeError, match="fitted"):
        PMSIImputer().transform(np.array([1.0, np.nan, 3.0]))

    rng = np.random.default_rng(11)
    X = np.sin(np.arange(96) * 2 * np.pi / 24.0)[None, :] + rng.normal(0, 0.2, size=(4, 96))
    X[0, 10:15] = np.nan

    m1 = PMSIImputer(max_evals=20, seed=99).fit(X)
    m2 = PMSIImputer(max_evals=20, seed=99).fit(X)
    assert m1.selected_periods_ == m2.selected_periods_
    assert m1.optimal_stddevs_ == m2.optimal_stddevs_
    assert np.allclose(m1.transform(X), m2.transform(X))

    # Save / load round-trip
    save_path = tmp_path / "pmsi_model.json"
    m1.save(save_path)
    m_loaded = PMSIImputer.load(save_path)
    assert np.allclose(m1.transform(X), m_loaded.transform(X))
    assert "PMSIImputer" in summarize_fit(m_loaded)


def test_optuna_optimizer_backend_and_shared_feature_mode():
    rng = np.random.default_rng(5)
    t = np.arange(96, dtype=np.float64)
    base = np.sin(2.0 * np.pi * t / 24.0)
    X = np.stack([base, base * 2.0], axis=-1)[None, :, :]
    X = np.repeat(X, 4, axis=0) + rng.normal(0.0, 0.1, size=(4, 96, 2))
    X[:, 10:14, :] = np.nan

    imp = PMSIImputer(optimizer="optuna", feature_mode="shared", max_evals=12, seed=5)
    out = imp.fit_transform(X)
    assert out.shape == X.shape
    assert not np.isnan(out).any()


def test_residual_detrending_improves_drifting_periodic_blocks():
    rng = np.random.default_rng(17)
    t = np.arange(336, dtype=np.float64)
    # Periodic daily signal superposed on a strong non-linear level shift (weather/regime change)
    drift = 12.0 * np.tanh((t - 135.0) / 14.0) + 0.04 * t
    daily = 4.0 * np.sin(2.0 * np.pi * t / 24.0)
    clean = np.vstack([drift + daily + rng.normal(0.0, 0.25, size=t.size) for _ in range(10)])

    miss_mask = np.zeros_like(clean, dtype=bool)
    for i in range(10):
        miss_mask[i, 120 + (i % 4) * 10 : 132 + (i % 4) * 10] = True
    X_miss = np.where(miss_mask, np.nan, clean)

    m_none = PMSIImputer(detrend_mode="none", max_evals=30, seed=17).fit(X_miss)
    m_res = PMSIImputer(detrend_mode="residual", max_evals=30, seed=17).fit(X_miss)
    m_auto = PMSIImputer(detrend_mode="auto", max_evals=30, seed=17).fit(X_miss)

    mae_none = float(np.mean(np.abs(m_none.transform(X_miss)[miss_mask] - clean[miss_mask])))
    mae_res = float(np.mean(np.abs(m_res.transform(X_miss)[miss_mask] - clean[miss_mask])))
    mae_auto = float(np.mean(np.abs(m_auto.transform(X_miss)[miss_mask] - clean[miss_mask])))

    assert mae_res < mae_none * 0.75
    assert mae_auto < mae_none * 0.75


def test_multivariate_cross_feature_and_parallel_determinism(tmp_path):
    rng = np.random.default_rng(29)
    n_samples, n_steps = 18, 168
    t = np.arange(n_steps, dtype=np.float64)
    # Feature 0 & Feature 1 share aperiodic transient shocks + daily cycle
    shock = rng.normal(0.0, 3.0, size=(n_samples, n_steps))
    f0 = 10.0 * np.sin(2.0 * np.pi * t / 24.0)[None, :] + shock + rng.normal(0.0, 0.2, size=(n_samples, n_steps))
    f1 = 2.0 * f0 + 5.0 + rng.normal(0.0, 0.3, size=(n_samples, n_steps))
    # Feature 2 is uncorrelated noise
    f2 = rng.normal(0.0, 1.0, size=(n_samples, n_steps))

    clean = np.stack([f0, f1, f2], axis=-1)
    miss = np.zeros_like(clean, dtype=bool)
    # Mask f0 blocks independently (f1 remains observed -> cross-feature coupling helps f0)
    miss[:, 40:52, 0] = True
    miss[:, 100:108, 1] = True
    # Also test simultaneous all-channel dropout (must stay finite & well-behaved)
    miss[0, 70:74, :] = True
    X_miss = np.where(miss, np.nan, clean)

    m_uni = PMSIImputer(cross_feature="none", n_jobs=1, max_evals=25, seed=29).fit(X_miss)
    m_mv1 = PMSIImputer(cross_feature="auto", n_jobs=1, max_evals=25, seed=29).fit(X_miss)
    m_mv_par = PMSIImputer(cross_feature="auto", n_jobs=-1, max_evals=25, seed=29).fit(X_miss)

    # Parallel n_jobs=-1 must match n_jobs=1 bit-for-bit
    out_mv1 = m_mv1.transform(X_miss)
    out_mv_par = m_mv_par.transform(X_miss)
    assert np.allclose(out_mv1, out_mv_par)
    assert not np.isnan(out_mv1).any()

    # Cross-feature coupling should activate on f0 and significantly reduce MAE
    assert m_mv1.feature_results_[0].cross_feature.enabled
    out_uni = m_uni.transform(X_miss)
    mae_uni_f0 = float(np.mean(np.abs(out_uni[:, 40:52, 0] - clean[:, 40:52, 0])))
    mae_mv_f0 = float(np.mean(np.abs(out_mv1[:, 40:52, 0] - clean[:, 40:52, 0])))
    assert mae_mv_f0 < mae_uni_f0 * 0.5

    # Save / load round-trip preserves detrend + cross-feature coupling
    save_path = tmp_path / "mv_pmsi.json"
    m_mv1.save(save_path)
    reloaded = PMSIImputer.load(save_path)
    assert np.allclose(reloaded.transform(X_miss), out_mv1)
