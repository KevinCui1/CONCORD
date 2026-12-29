"""Recorded trust-score baseline panel tests."""

from __future__ import annotations

import numpy as np
import polars as pl

from concord.trust.baselines import all_baselines, good_cs_pip, raw_pip, slalom_zeroed_pip


def _df():
    return pl.DataFrame({
        "top_pip": [0.9, 0.8, 0.7, 0.6],
        "top_in_good_cs": [True, False, True, False],
        "n_dentist_outliers": [0.0, 0.0, 3.0, 5.0],   # rows 2,3 are SLALOM-suspicious
    })


def test_raw_pip_is_top_pip():
    assert raw_pip(_df()).tolist() == [0.9, 0.8, 0.7, 0.6]


def test_good_cs_pip_zeros_outside_good_cs():
    assert good_cs_pip(_df()).tolist() == [0.9, 0.0, 0.7, 0.0]


def test_slalom_zeroed_pip_zeros_suspicious_loci():
    assert slalom_zeroed_pip(_df()).tolist() == [0.9, 0.8, 0.0, 0.0]


def test_all_baselines_panel_keys():
    out = all_baselines(_df())
    assert set(out) == {"raw_pip", "good_cs_pip", "slalom_zeroed"}
    assert all(isinstance(v, np.ndarray) for v in out.values())
