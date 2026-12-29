from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_stress_grid", ROOT / "analysis/milestones/M2.0_stress_benchmark/run_stress_grid.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_stress_grid"] = mod
    spec.loader.exec_module(mod)
    return mod


rg = _load_runner()


def test_load_kept_reads_indices(tmp_path):
    (tmp_path / "chrZ_1_2.kept.json").write_text(json.dumps({"prefix": "chrZ_1_2", "kept": [0, 2, 5]}))
    assert rg._load_kept(tmp_path, "chrZ_1_2", n_block=8, synthetic=False) == [0, 2, 5]


def test_load_kept_synthetic_keeps_all_when_absent(tmp_path):
    assert rg._load_kept(tmp_path, "chrZ_1_2", n_block=4, synthetic=True) == [0, 1, 2, 3]


def test_load_kept_missing_is_stop_for_real_run(tmp_path):
    with pytest.raises(SystemExit):
        rg._load_kept(tmp_path, "chrZ_1_2", n_block=4, synthetic=False)


def test_load_kept_out_of_range_is_stop(tmp_path):
    (tmp_path / "chrZ_1_2.kept.json").write_text(json.dumps({"kept": [0, 99]}))
    with pytest.raises(SystemExit):
        rg._load_kept(tmp_path, "chrZ_1_2", n_block=8, synthetic=False)


def test_load_oos_shape_must_match_kept_dim(tmp_path):
    k = 3
    R = np.eye(k)
    np.savez(tmp_path / "chrZ_1_2.1000g_eur.npz", R=R)
    out, maf = rg._load_oos(tmp_path, "chrZ_1_2", "1000g_eur", n_var=k, R_gen=np.eye(k),
                            synthetic=False, rng=np.random.default_rng(0))
    assert out.shape == (k, k) and maf is None


def test_load_oos_shape_mismatch_is_stop(tmp_path):
    np.savez(tmp_path / "chrZ_1_2.1000g_eur.npz", R=np.eye(4))
    with pytest.raises(SystemExit):
        rg._load_oos(tmp_path, "chrZ_1_2", "1000g_eur", n_var=3, R_gen=np.eye(3),
                     synthetic=False, rng=np.random.default_rng(0))
