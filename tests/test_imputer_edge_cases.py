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
