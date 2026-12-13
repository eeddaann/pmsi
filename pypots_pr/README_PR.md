# Upstream PyPOTS Pull Request Integration Guide

This directory contains a self-contained drop-in implementation of **PMSI** (`pypots.imputation.PMSI`) following PyPOTS's Non-NN `BaseImputer` contract (`docs/dev_non_nn.rst` and `docs/dev_testing.rst`).

## Files to Copy into `WenjieDu/PyPOTS`

1. Copy `pypots/imputation/pmsi/` -> `<PyPOTS>/pypots/imputation/pmsi/`
2. Copy `tests/imputation/pmsi.py` -> `<PyPOTS>/tests/imputation/pmsi.py`

## Wiring Patches

### 1. `pypots/imputation/__init__.py`
Add:
```python
from .pmsi import PMSI
```
and include `"PMSI"` in `__all__`.

### 2. `docs/pypots.imputation.rst`
Add a section for `pypots.imputation.pmsi`:
```rst
pypots.imputation.pmsi
----------------------

.. automodule:: pypots.imputation.pmsi
   :members:
   :undoc-members:
   :show-inheritance:
```

### 3. `docs/references.bib`
```bibtex
@article{ling2026pmsi,
  title     = {Missing data imputation for wearable time series},
  author    = {Ling, Yuewei and Shahmoon, Edan and Brandeau, Margaret L. and Yamin, Dan},
  journal   = {Scientific Reports},
  year      = {2026},
  doi       = {10.1038/s41598-026-71659-z},
  url       = {https://www.nature.com/articles/s41598-026-71659-z}
}
```

## Local Verification in PyPOTS Clone

```bash
python tests/global_test_config.py
pytest -rA tests/imputation/pmsi.py -n 1
ruff check pypots/imputation/pmsi tests/imputation/pmsi.py
```
