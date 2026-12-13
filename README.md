# PMSI: Periodic Multi-Scale Imputation

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/Scientific%20Reports-2026-green.svg)](https://www.nature.com/articles/s41598-026-71659-z)

**`pmsi`** is a production-ready Python library implementing **Periodic Multi-Scale Imputation (PMSI)** from Ling, Shahmoon, Brandeau, & Yamin (*"Missing data imputation for wearable time series"*, *Scientific Reports*, 2026, DOI: [`10.1038/s41598-026-71659-z`](https://doi.org/10.1038/s41598-026-71659-z)), together with native **PyPOTS** (`BaseImputer`) integration.

---

## Overview

Real-world physiological and sensor time series frequently contain multi-scale periodicities in **both** the observations (e.g., 24 h circadian and 168 h weekly cycles) and the missingness mechanism (e.g., 24 h sleep removal and 84 h / 3.5-day device charging). PMSI models both explicitly in four stages:

1. **Spectral Periodicity Discovery:** Identifies dominant periodicities on detrended observations and binary missingness masks via cohort-averaged DFT spectra (`discover_periodicities`).
2. **Periodic Tensor Folding & Lattice Convolution:** Reshapes nested periodic series (`1 | P_1 | ... | P_q`) into multi-dimensional tensors for fast $O(\sum_d s_d)$ separable masked 1D Gaussian convolutions (`scipy.ndimage.convolve1d`), and automatically falls back to a vectorized strided lattice for non-nested or fractional periods (e.g., `24 h + 84 h`).
3. **Missingness Mechanism Modeling:** Fits a Bernoulli-AIC model on held-out mask entries to estimate time-varying missingness probabilities and sample realistic synthetic masks (`MissingnessModel`).
4. **Two-Layer AIC Optimization:** Calibrates per-dimension Gaussian kernel bandwidths $\boldsymbol{\sigma}$ and selects optimal periodicity dimensionality $q'^*$ via greedy forward minimization of penalized AIC across modular likelihoods (`gaussian`, `bernoulli`, `laplace`, `poisson`, `negative_binomial`).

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

Accepts 1D `(T,)`, 2D `(N, T)`, 3D `(N, T, F)` NumPy arrays, or `pandas.Series` / `pandas.DataFrame` (preserving index, columns, and floating dtype):

```python
import numpy as np
from pmsi import PMSIImputer, summarize_fit

# Synthetic daily + weekly periodic signal with missing gaps
t = np.arange(336, dtype=float)
X = np.vstack([70 + 10 * np.sin(2 * np.pi * t / 24) + 3 * np.cos(2 * np.pi * t / 168) for _ in range(10)])
X[:, 100:112] = np.nan

imputer = PMSIImputer(max_periods=3, likelihood="gaussian", gap_fallback="iterative")
imputed = imputer.fit_transform(X)

print(summarize_fit(imputer))
```

### PyPOTS (`BaseImputer`) Integration

Use the built-in PyPOTS adapter directly (`from pmsi.integrations.pypots import PMSI`) or copy the self-contained upstream PR bundle in [`pypots_pr/`](pypots_pr/README_PR.md) into a `WenjieDu/PyPOTS` checkout:

```python
from pmsi.integrations.pypots import PMSI

model = PMSI(max_periods=3, saving_path="./checkpoints", device="cpu")
model.fit({"X": train_X}, {"X": val_X, "X_ori": val_X_ori})
imputed_X = model.impute({"X": test_X})  # supports dict, ndarray, torch.Tensor, and HDF5 paths
```

---

## Production Guarantees & Edge Cases

- **Zero `NaN`s guaranteed:** Combines iterative masked-convolution dilation, 1D linear interpolation, per-series observed mean, cohort/feature mean, and `0.0` fallback.
- **Short & non-divisible sequences:** Gracefully handles short windows (e.g., `T = 6` in PyPOTS CI) via clamped odd kernels and 1D fallback, and right-pads non-divisible lengths cleanly with zero-weight `NaN`s.
- **Degenerate inputs:** Handles 0% missing train/test sets, 100% missing samples or features, single series (`N = 1`), constant series, and non-nested/fractional periods.
- **Numerical safety & immutability:** Float64 kernel normalization (`1e-300` mask floor prevents small-$\sigma$ underflow), local `np.random.Generator` isolation, no in-place input mutation, and pickle-free JSON checkpointing (`save()` / `load()`).

---

## PyPOTS & BenchPOTS Benchmarks

Measured on CPU using `benchmarks/benchmark_pypots.py` (`python benchmarks/benchmark_pypots.py`) comparing `PMSI` (`max_evals=50`) against PyPOTS `Lerp`, `LOCF`, `Mean`, `Median`, and `SAITS` (`epochs=15`, `batch_size=16`, `d_model=64`):

| Benchmark | Model | MAE | RMSE | Fit (s) | Predict (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ETTh1 (subseq=12, 10%)** | **PMSI** | **0.3657** | **0.6003** | 16.074 | 0.0057 |
| `train=(61, 168, 7), test=(20, 168, 7)` | SAITS | 0.4603 | 0.6948 | 6.388 | 0.0357 |
| | Lerp | 0.5432 | 0.8810 | 0.000 | 0.0023 |
| | Median | 0.7208 | 1.0466 | 0.000 | 0.0009 |
| | LOCF | 0.7456 | 1.2253 | 0.000 | 0.0005 |
| | Mean | 0.7524 | 1.0197 | 0.000 | 0.0006 |
| **ETTh1 (point, 10%)** | Lerp | **0.1947** | **0.3178** | 0.000 | 0.0017 |
| `train=(61, 168, 7), test=(20, 168, 7)` | **PMSI** | 0.2007 | 0.3276 | 7.509 | 0.0012 |
| | LOCF | 0.3003 | 0.4920 | 0.000 | 0.0007 |
| | SAITS | 0.4399 | 0.6393 | 6.551 | 0.0372 |
| | Median | 0.6984 | 1.0061 | 0.000 | 0.0010 |
| | Mean | 0.7282 | 0.9805 | 0.000 | 0.0007 |
| **ItalyAirQuality (subseq=12, 10%)** | Lerp | **0.3670** | **0.6707** | 0.000 | 0.0031 |
| `train=(33, 168, 13), test=(11, 168, 13)` | **PMSI** | 0.3792 | 0.7396 | 19.371 | 0.0100 |
| | LOCF | 0.4743 | 0.9079 | 0.000 | 0.0004 |
| | SAITS | 0.5637 | 1.1296 | 3.927 | 0.0170 |
| | Median | 0.5998 | 1.1986 | 0.000 | 0.0012 |
| | Mean | 0.6362 | 1.1860 | 0.000 | 0.0006 |
| **WearableHR (24 h + 84 h gaps)** | **PMSI** | **1.3657** | **1.7050** | 2.336 | 0.0007 |
| `train=(50, 336, 1), test=(15, 336, 1)` | Lerp | 1.6034 | 2.0466 | 0.000 | 0.0004 |
| | LOCF | 4.7531 | 5.7787 | 0.000 | 0.0002 |
| | Median | 7.6203 | 9.1547 | 0.000 | 0.0002 |
| | Mean | 7.6243 | 9.1587 | 0.000 | 0.0002 |
| | SAITS | 61.6799 | 62.2465 | 15.284 | 0.1180 |

---

## Development

```bash
ruff check src tests pypots_pr benchmarks
ruff format --check src tests pypots_pr benchmarks
pytest -v tests/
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
