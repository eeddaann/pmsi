## Summary

Adds **PMSI (Periodic Multi-Scale Imputation)** (`pypots.imputation.PMSI`) to `pypots.imputation`, implementing the framework from:

> Ling, Y., Shahmoon, E., Brandeau, M. L., & Yamin, D. (2026). *Missing data imputation for wearable time series*. **Scientific Reports**. DOI: [`10.1038/s41598-026-71659-z`](https://doi.org/10.1038/s41598-026-71659-z)

Reference standalone package & benchmarks: https://github.com/eeddaann/pmsi

### Architecture & Integration Notes
- **Non-NN stateful path (`BaseImputer`):** Follows `docs/dev_non_nn.rst` (no PyTorch optimizer or fake training loop; wraps state in `_PMSI(nn.Module)` via `get_extra_state`/`set_extra_state` so `.pypots` `save()` / `load()` and `_auto_save_model_if_necessary()` work natively).
- **Zero new dependencies:** Uses only `numpy`, `scipy`, `torch`, and `h5py` (already required by PyPOTS).
- **Four-stage algorithm + production extensions:**
  1. Cohort-averaged DFT periodicity discovery (with linear detrending) for observations and binary missingness masks.
  2. Fast separable `float64` `scipy.ndimage.convolve1d` over nested periodic folded tensors (plus pruned strided lattice fallback for non-nested/fractional periods such as 24 h + 84 h).
  3. Bernoulli-AIC missingness mechanism modeling and synthetic mask generation.
  4. Greedy forward two-layer AIC minimization across bandwidths and periodic dimensions, with optional AIC-gated period-scale residual detrending (`detrend_mode="auto"`) and entity-CV Ridge cross-feature coupling (`cross_feature="auto"`).

### Verification
- `ruff check` & `ruff format --check` with PyPOTS's `pyproject.toml`: **passed** (0 errors).
- `python tests/global_test_config.py && pytest -rA tests/imputation/pmsi.py -n 1`: **5/5 passed** (`test_0_fit`, `test_1_impute`, `test_2_parameters`, `test_3_saving_path`, `test_4_lazy_loading`).

### Benchmark Snapshot (CPU, BenchPOTS & WearableHR)
| Benchmark | PMSI (MAE / RMSE) | Lerp (MAE / RMSE) | SAITS 25ep (MAE / RMSE) | BRITS 12ep (MAE / RMSE) |
| :--- | :---: | :---: | :---: | :---: |
| ETTh1 (`subseq=12`, 10%) | **0.2823 / 0.4399** | 0.5432 / 0.8810 | 0.3652 / 0.5665 | 0.8163 / 1.1419 |
| ETTh1 (`point`, 10%) | **0.1837 / 0.2990** | 0.1947 / 0.3178 | 0.3273 / 0.4804 | 0.6613 / 0.9384 |
| ItalyAirQuality (`subseq=12`, 10%) | **0.3627** / 0.7047 | 0.3670 / **0.6707** | 0.5129 / 1.0431 | 0.7074 / 1.1814 |
| WearableHR (24h+84h, z-norm) | **0.1240 / 0.1536** | 0.1772 / 0.2261 | 0.3916 / 0.4805 | 0.4986 / 0.6288 |
