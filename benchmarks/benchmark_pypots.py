"""Fair benchmarks comparing baseline & production PMSI against PyPOTS baselines."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from benchpots.datasets import preprocess_ett, preprocess_italy_air_quality
from pypots.imputation import BRITS, LOCF, SAITS, Lerp, Mean, Median
from pypots.nn.functional import calc_mae, calc_rmse
from pypots.utils.random import set_random_seed

from pmsi.integrations.pypots import PMSI


def _make_wearable_benchmark(seed: int = 42) -> dict[str, Any]:
    """Standardized wearable HR cohort with daily/weekly rhythms and 24h/84h charging gaps."""
    rng = np.random.default_rng(seed)
    n_samples, n_steps = 80, 336  # 14 days hourly
    t = np.arange(n_steps, dtype=np.float64)

    ori = np.zeros((n_samples, n_steps, 1), dtype=np.float64)
    miss = np.zeros((n_samples, n_steps, 1), dtype=bool)

    for i in range(n_samples):
        base_hr = rng.uniform(62.0, 78.0)
        amp_day = rng.uniform(7.0, 14.0)
        amp_wk = rng.uniform(2.0, 5.0)
        phase_d = rng.uniform(-1.5, 1.5)
        phase_w = rng.uniform(0.0, 2.0 * np.pi)
        signal = (
            base_hr
            + amp_day * np.sin(2.0 * np.pi * (t - 6.0 + phase_d) / 24.0)
            + amp_wk * np.cos(2.0 * np.pi * t / 168.0 + phase_w)
            + rng.normal(0.0, 1.2, size=n_steps)
        )
        ori[i, :, 0] = signal

        # Periodic missingness: daily sleep removal (3h) + 84h (3.5-day) charging (5h)
        sleep_h = int(rng.integers(1, 5))
        for d in range(n_steps // 24):
            if rng.random() < 0.45:
                s = d * 24 + sleep_h
                miss[i, s : min(n_steps, s + 3), 0] = True
        chg_offset = int(rng.integers(0, 84))
        for k in range(4):
            s = k * 84 + chg_offset
            if s < n_steps and rng.random() < 0.75:
                miss[i, s : min(n_steps, s + 5), 0] = True

    X_miss = np.where(miss, np.nan, ori)

    # Fit z-score scaler on train observed values (matching benchpots convention for neural baselines)
    train_obs = X_miss[:50][~np.isnan(X_miss[:50])]
    mu, sd = float(np.mean(train_obs)), float(np.std(train_obs))
    ori_std = (ori - mu) / sd
    X_miss_std = (X_miss - mu) / sd

    return {
        "n_steps": n_steps,
        "n_features": 1,
        "train_X": X_miss_std[:50],
        "val_X": X_miss_std[50:65],
        "val_X_ori": ori_std[50:65],
        "test_X": X_miss_std[65:],
        "test_X_ori": ori_std[65:],
    }


def _evaluate_dataset(name: str, data: dict[str, Any], saits_epochs: int = 25) -> list[dict[str, Any]]:
    train_set = {"X": data["train_X"]}
    val_set = {"X": data["val_X"], "X_ori": data["val_X_ori"]}
    test_X = data["test_X"]
    test_ori = data["test_X_ori"]
    ind_mask = (np.isnan(test_X) & (~np.isnan(test_ori))).astype(np.float64)
    n_steps = int(data["n_steps"])
    n_features = int(data["n_features"])

    models: list[tuple[str, Any, bool]] = [
        (
            "PMSI-prod",
            PMSI(detrend_mode="auto", cross_feature="auto", n_jobs=-1, max_evals=40, verbose=False, seed=42),
            True,
        ),
        (
            "PMSI-base",
            PMSI(detrend_mode="none", cross_feature="none", n_jobs=-1, max_evals=40, verbose=False, seed=42),
            True,
        ),
        ("Lerp", Lerp(), False),
        ("LOCF", LOCF(), False),
        ("Mean", Mean(), False),
        ("Median", Median(), False),
        (
            "BRITS",
            BRITS(
                n_steps=n_steps,
                n_features=n_features,
                rnn_hidden_size=64,
                epochs=12,
                batch_size=16,
                device="cpu",
                verbose=False,
            ),
            True,
        ),
        (
            "SAITS",
            SAITS(
                n_steps=n_steps,
                n_features=n_features,
                n_layers=2,
                d_model=64,
                n_heads=2,
                d_k=32,
                d_v=32,
                d_ffn=64,
                dropout=0.1,
                epochs=saits_epochs,
                batch_size=16,
                device="cpu",
                verbose=False,
            ),
            True,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for m_name, model, needs_fit in models:
        try:
            t0 = time.perf_counter()
            if needs_fit:
                if m_name in ("SAITS", "BRITS"):
                    model.fit(train_set, val_set)
                else:
                    model.fit(train_set)
            fit_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                imp = model.impute({"X": test_X})
            pred_s = time.perf_counter() - t1

            if np.isnan(imp).any():
                raise ValueError("Model returned NaN values")

            mae = float(calc_mae(imp, np.nan_to_num(test_ori), ind_mask))
            rmse = float(calc_rmse(imp, np.nan_to_num(test_ori), ind_mask))
            extra = ""
            if m_name.startswith("PMSI"):
                res_list = model.model.imputer.feature_results_
                n_det = sum(1 for r in res_list if r.detrend_period is not None)
                n_cf = sum(1 for r in res_list if r.cross_feature.enabled)
                periods = [r.selected_periods for r in res_list[:3]]
                extra = f"periods={periods} det={n_det}/{len(res_list)} cf={n_cf}/{len(res_list)}"

            rows.append(
                {
                    "Dataset": name,
                    "Model": m_name,
                    "MAE": mae,
                    "RMSE": rmse,
                    "Fit_s": fit_s,
                    "Pred_s": pred_s,
                    "Notes": extra,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive benchmark guard
            rows.append(
                {
                    "Dataset": name,
                    "Model": m_name,
                    "MAE": float("nan"),
                    "RMSE": float("nan"),
                    "Fit_s": 0.0,
                    "Pred_s": 0.0,
                    "Notes": f"SKIPPED ({type(exc).__name__}: {exc})",
                }
            )
    return rows


def main() -> None:
    set_random_seed(42)
    datasets: list[tuple[str, dict[str, Any]]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        datasets.append(
            (
                "ETTh1 (point, 10%)",
                preprocess_ett(subset="ETTh1", rate=0.1, n_steps=168, pattern="point"),
            )
        )
        datasets.append(
            (
                "ETTh1 (subseq=12, 10%)",
                preprocess_ett(subset="ETTh1", rate=0.1, n_steps=168, pattern="subseq", seq_len=12),
            )
        )
        datasets.append(
            (
                "ItalyAirQuality (subseq=12, 10%)",
                preprocess_italy_air_quality(rate=0.1, n_steps=168, pattern="subseq", seq_len=12),
            )
        )
    datasets.append(("WearableHR (24h+84h, z-norm)", _make_wearable_benchmark(seed=42)))

    for ds_name, ds_data in datasets:
        print(f"\n=== {ds_name} | train={ds_data['train_X'].shape}, test={ds_data['test_X'].shape} ===", flush=True)
        rows = _evaluate_dataset(ds_name, ds_data, saits_epochs=25)
        print(f"{'Model':<11} {'MAE':>8} {'RMSE':>8} {'Fit(s)':>8} {'Pred(s)':>8}  Notes", flush=True)
        print("-" * 82, flush=True)
        for r in rows:
            print(
                f"{r['Model']:<11} {r['MAE']:8.4f} {r['RMSE']:8.4f} {r['Fit_s']:8.3f} {r['Pred_s']:8.4f}  {r['Notes']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
