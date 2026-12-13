# PMSI: Periodic Multi-Scale Imputation

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/Scientific%20Reports-2026-green.svg)](https://www.nature.com/articles/s41598-026-71659-z)

**`pmsi`** is a production-ready Python library implementing **Periodic Multi-Scale Imputation (PMSI)** from Ling, Shahmoon, Brandeau, & Yamin (*"Missing data imputation for wearable time series"*, *Scientific Reports*, 2026, DOI: [`10.1038/s41598-026-71659-z`](https://doi.org/10.1038/s41598-026-71659-z)), together with native **PyPOTS** (`BaseImputer`) integration.

![PMSI Multi-Scale Periodic Kernel Imputation](https://raw.githubusercontent.com/eeddaann/pmsi/main/assets/pmsi_hero.png)

---

## Overview

Real-world physiological and sensor time series frequently contain multi-scale periodicities in **both** the observations (e.g., 24 h circadian and 168 h weekly cycles) and the missingness mechanism (e.g., 24 h sleep removal and 84 h / 3.5-day device charging). PMSI models both explicitly in four stages, enhanced with production-grade non-stationary and multivariate extensions:

1. **Spectral Periodicity Discovery:** Identifies dominant periodicities on detrended observations and binary missingness masks via cohort-averaged DFT spectra (`discover_periodicities`).
2. **Periodic Tensor Folding & Lattice Convolution:** Reshapes nested periodic series (`1 | P_1 | ... | P_q`) into multi-dimensional tensors for fast $O(\sum_d s_d)$ separable masked 1D Gaussian convolutions (`scipy.ndimage.convolve1d`), and automatically falls back to a pruned vectorized strided lattice for non-nested or fractional periods (such as `24 h + 84 h`).
3. **Missingness Mechanism Modeling:** Fits a Bernoulli-AIC model on held-out mask entries to estimate time-varying missingness probabilities and sample realistic synthetic masks (`MissingnessModel`).
4. **Two-Layer AIC Optimization:** Calibrates per-dimension Gaussian kernel bandwidths $\boldsymbol{\sigma}$ and selects optimal periodicity dimensionality $q'^*$ via greedy forward minimization of penalized AIC across modular likelihoods (`gaussian`, `bernoulli`, `laplace`, `poisson`, `negative_binomial`).
5. **Production Extensions:**
   - **Period-Scale Residual Detrending (`detrend_mode="auto"`):** Separates slow multi-day drifts/regime shifts from periodic oscillations when AIC improves, keeping PMSI sharp on drifting real-world sensors.
   - **AIC-Gated Cross-Feature Coupling (`cross_feature="auto"`):** Learns 2-fold cross-validated Ridge couplings from contemporaneous companion features' levels and temporal innovations when multiple correlated channels exist.
   - **Parallel Feature Fitting (`n_jobs=-1`):** Uses multi-threaded feature fitting across multivariate channels.

---

## Installation

```bash
pip install pmsi
```

Optional extras:

```bash
pip install "pmsi[optuna]"   # Optuna TPE inner optimizer backend
pip install "pmsi[pandas]"   # pandas Series/DataFrame support
pip install "pmsi[sklearn]"  # scikit-learn pipeline compatibility
pip install "pmsi[pypots]"   # PyPOTS BaseImputer adapter
```

---

## Quickstart

### Standalone `PMSIImputer`

Accepts 1D `(T,)`, 2D `(N, T)`, 3D `(N, T, F)` NumPy arrays, or `pandas.Series` / `pandas.DataFrame` (preserving index, columns, and floating dtypes):

```python
import numpy as np
from pmsi import PMSIImputer, summarize_fit

# Synthetic daily + weekly periodic signal with missing gaps
t = np.arange(336, dtype=float)
X = np.vstack([70 + 10 * np.sin(2 * np.pi * t / 24) + 3 * np.cos(2 * np.pi * t / 168) for _ in range(10)])
X[:, 100:112] = np.nan

imputer = PMSIImputer(
    max_periods=3,
    detrend_mode="auto",
    cross_feature="auto",
    n_jobs=-1,
)
imputed = imputer.fit_transform(X)

print(summarize_fit(imputer))
```

### PyPOTS (`BaseImputer`) Integration

Use the built-in PyPOTS adapter directly (`from pmsi.integrations.pypots import PMSI`) or copy the self-contained upstream PR bundle in [`pypots_pr/`](pypots_pr/README_PR.md) into a `WenjieDu/PyPOTS` checkout:

```python
from pmsi.integrations.pypots import PMSI

model = PMSI(max_periods=3, detrend_mode="auto", cross_feature="auto", n_jobs=-1, saving_path="./checkpoints")
model.fit({"X": train_X}, {"X": val_X, "X_ori": val_X_ori})
imputed_X = model.impute({"X": test_X})  # supports dict, ndarray, torch.Tensor, and HDF5 paths
```

---

## Production Guarantees & Edge Cases

- **Zero `NaN`s guaranteed:** Combines iterative masked-convolution dilation, 1D linear interpolation, per-series observed mean, cohort/feature mean, and `0.0` fallback.
- **Short & non-divisible sequences:** Gracefully handles short windows (e.g., `T = 6` in PyPOTS CI) via clamped odd kernels and 1D fallback, and right-pads non-divisible lengths cleanly with zero-weight `NaN`s.
- **Degenerate inputs:** Handles 0% missing train/test sets, 100% missing samples or features, single series (`N = 1`), constant series, simultaneous all-feature dropouts, and non-nested/fractional periods.
- **Numerical safety & immutability:** Float64 kernel normalization (`1e-300` mask floor prevents small-$\sigma$ underflow), local `np.random.Generator` isolation, no in-place input mutation, and pickle-free JSON checkpointing (`save()` / `load()`).

---

## PyPOTS & BenchPOTS Benchmarks

Measured on CPU using [`benchmarks/benchmark_pypots.py`](benchmarks/benchmark_pypots.py) comparing **`PMSI-prod`** (`detrend_mode="auto"`, `cross_feature="auto"`, `n_jobs=-1`, `max_evals=40`) and **`PMSI-base`** (`detrend_mode="none"`, `cross_feature="none"`) against PyPOTS **`SAITS`** (`epochs=25`, `batch_size=16`, `d_model=64`), **`BRITS`** (`epochs=12`, `batch_size=16`, `rnn_hidden_size=64`), **`Lerp`**, **`LOCF`**, **`Mean`**, and **`Median`** (`WearableHR` z-score standardized on train observations for fair neural comparison):

| Benchmark | Model | MAE | RMSE | Fit (s) | Predict (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ETTh1 (subseq=12, 10%)** | **PMSI-prod** | **0.2823** | **0.4399** | 11.957 | 0.0055 |
| `train=(61, 168, 7), test=(20, 168, 7)` | SAITS | 0.3652 | 0.5665 | 10.354 | 0.0313 |
| | PMSI-base | 0.3654 | 0.5961 | 9.311 | 0.0029 |
| | Lerp | 0.5432 | 0.8810 | 0.000 | 0.0013 |
| | Median / LOCF / Mean | 0.7208–0.7524 | 1.0197–1.2253 | 0.000 | 0.0003–0.0008 |
| | BRITS | 0.8163 | 1.1419 | 33.284 | 0.5624 |
| **ETTh1 (point, 10%)** | **PMSI-prod** | **0.1837** | **0.2990** | 7.465 | 0.0062 |
| `train=(61, 168, 7), test=(20, 168, 7)` | Lerp | 0.1947 | 0.3178 | 0.000 | 0.0016 |
| | PMSI-base | 0.2008 | 0.3296 | 4.413 | 0.0017 |
| | LOCF | 0.3003 | 0.4920 | 0.000 | 0.0003 |
| | SAITS | 0.3273 | 0.4804 | 8.597 | 0.0277 |
| | BRITS | 0.6613 | 0.9384 | 31.314 | 0.5153 |
| **ItalyAirQuality (subseq=12, 10%)** | **PMSI-prod** | **0.3627** | 0.7047 | 23.882 | 0.0078 |
| `train=(33, 168, 13), test=(11, 168, 13)` | Lerp | 0.3670 | **0.6707** | 0.000 | 0.0014 |
| | PMSI-base | 0.3803 | 0.7440 | 17.513 | 0.0055 |
| | LOCF | 0.4743 | 0.9079 | 0.000 | 0.0003 |
| | SAITS | 0.5129 | 1.0431 | 6.063 | 0.0190 |
| | BRITS | 0.7074 | 1.1814 | 22.483 | 0.2885 |
| **WearableHR (24 h + 84 h, z-norm)** | **PMSI-prod** | **0.1240** | **0.1536** | 1.821 | 0.0007 |
| `train=(50, 336, 1), test=(15, 336, 1)` | PMSI-base | 0.1509 | 0.1884 | 0.980 | 0.0007 |
| | Lerp | 0.1772 | 0.2261 | 0.000 | 0.0002 |
| | SAITS | 0.3916 | 0.4805 | 22.403 | 0.0750 |
| | BRITS | 0.4986 | 0.6288 | 58.387 | 0.6099 |
| | LOCF | 0.5252 | 0.6385 | 0.000 | 0.0001 |

---

## Development

```bash
ruff check src tests pypots_pr benchmarks scripts
ruff format --check src tests pypots_pr benchmarks scripts
pytest -v tests/
python scripts/generate_hero_figure.py
```

---

## Citation

If you use this package in your research, please cite:

```bibtex
@article{ling2026pmsi,
  title     = {Missing data imputation for wearable time series},
  author    = {Ling, Yuewei and Shahmoon, Edan and Brandeau, Margaret L. and Yamin, Dan},
  journal   = {Scientific Reports},
  year      = {2026},
  publisher = {Nature Publishing Group UK},
  doi       = {10.1038/s41598-026-71659-z},
  url       = {https://www.nature.com/articles/s41598-026-71659-z}
}
```

## License

BSD-3-Clause. See [LICENSE](LICENSE).
