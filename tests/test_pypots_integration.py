"""Integration tests for PMSI PyPOTS adapter and upstream PR bundle."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from pypots.imputation.base import BaseImputer
from pypots.nn.functional import calc_mse

from pmsi.integrations.pypots import PMSI as AdapterPMSI


def _load_pr_pmsi_class():
    """Dynamically load pypots_pr/pypots/imputation/pmsi as if inside a PyPOTS checkout."""
    pr_pkg_dir = Path(__file__).resolve().parents[1] / "pypots_pr" / "pypots" / "imputation" / "pmsi"

    pkg_name = "pypots.imputation.pmsi"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pr_pkg_dir)]
    sys.modules[pkg_name] = pkg

    for mod_short in ("core", "model"):
        mod_full = f"{pkg_name}.{mod_short}"
        spec = importlib.util.spec_from_file_location(mod_full, pr_pkg_dir / f"{mod_short}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_full] = module
        spec.loader.exec_module(module)

    return sys.modules[f"{pkg_name}.model"].PMSI


UpstreamPMSI = _load_pr_pmsi_class()


@pytest.mark.parametrize("pmsi_cls", [AdapterPMSI, UpstreamPMSI])
def test_pypots_short_fixture_and_all_input_types(pmsi_cls, tmp_path):
    assert issubclass(pmsi_cls, BaseImputer)
    rng = np.random.default_rng(2023)
    # Match PyPOTS global_test_config.py dimensions: N_STEPS=6, N_FEATURES=5
    train_ori = rng.normal(size=(24, 6, 5))
    val_ori = rng.normal(size=(8, 6, 5))
    test_ori = rng.normal(size=(8, 6, 5))

    train_X = np.where(rng.random(train_ori.shape) < 0.15, np.nan, train_ori)
    val_mask = rng.random(val_ori.shape) < 0.15
    val_X = np.where(val_mask, np.nan, val_ori)
    test_mask = rng.random(test_ori.shape) < 0.15
    test_X = np.where(test_mask, np.nan, test_ori)

    saving_dir = tmp_path / "ckpt_dir"
    model = pmsi_cls(max_evals=15, saving_path=str(saving_dir), device="cpu", verbose=False)
    model.fit({"X": train_X}, {"X": val_X, "X_ori": val_ori})

    # dict + ndarray
    res_dict = model.predict({"X": test_X})
    assert "imputation" in res_dict
    assert res_dict["imputation"].shape == test_X.shape
    assert not np.isnan(res_dict["imputation"]).any()

    # impute() convenience wrapper
    imp_arr = model.impute({"X": test_X})
    assert np.allclose(imp_arr, res_dict["imputation"])
    mse = calc_mse(imp_arr, test_ori, test_mask.astype(np.float64))
    assert np.isfinite(mse)

    # list input
    imp_list = model.impute({"X": test_X.tolist()})
    assert np.allclose(imp_list, imp_arr)

    # torch.Tensor input (dtype & device preserved)
    test_tensor = torch.tensor(test_X, dtype=torch.float32)
    imp_tensor = model.impute({"X": test_tensor})
    assert isinstance(imp_tensor, torch.Tensor)
    assert imp_tensor.dtype == torch.float32
    assert imp_tensor.device == test_tensor.device
    assert not torch.isnan(imp_tensor).any()

    # save() / load() .pypots round-trip
    ckpt_path = str(tmp_path / "saved_pmsi.pypots")
    model.save(ckpt_path, overwrite=True)
    reloaded = pmsi_cls(max_evals=15, device="cpu", verbose=False)
    reloaded.load(ckpt_path)
    assert np.allclose(reloaded.impute({"X": test_X}), imp_arr)

    # HDF5 lazy-loading input
    h5_train = str(tmp_path / "train.h5")
    h5_val = str(tmp_path / "val.h5")
    h5_test = str(tmp_path / "test.h5")
    with h5py.File(h5_train, "w") as f:
        f.create_dataset("X", data=train_X)
    with h5py.File(h5_val, "w") as f:
        f.create_dataset("X", data=val_X)
        f.create_dataset("X_ori", data=val_ori)
    with h5py.File(h5_test, "w") as f:
        f.create_dataset("X", data=test_X)

    h5_model = pmsi_cls(max_evals=15, device="cpu", verbose=False)
    h5_model.fit(h5_train, h5_val)
    h5_imp = h5_model.impute(h5_test)
    assert h5_imp.shape == test_X.shape
    assert not np.isnan(h5_imp).any()


@pytest.mark.parametrize("pmsi_cls", [AdapterPMSI, UpstreamPMSI])
def test_pypots_periodic_dataset(pmsi_cls):
    rng = np.random.default_rng(7)
    t = np.arange(168, dtype=np.float64)
    wave = np.stack(
        [
            70.0 + 10.0 * np.sin(2.0 * np.pi * t / 24.0),
            20.0 + 5.0 * np.cos(2.0 * np.pi * t / 24.0),
        ],
        axis=-1,
    )
    ori = np.repeat(wave[None, :, :], 12, axis=0) + rng.normal(0.0, 0.5, size=(12, 168, 2))
    mask = rng.random(ori.shape) < 0.15
    X_miss = np.where(mask, np.nan, ori)

    model = pmsi_cls(max_evals=25, device="cpu", verbose=False)
    model.fit({"X": X_miss[:8]})
    imp = model.impute({"X": X_miss[8:]})
    assert not np.isnan(imp).any()
    mae = float(np.mean(np.abs(imp[mask[8:]] - ori[8:][mask[8:]])))
    assert mae < 1.5
