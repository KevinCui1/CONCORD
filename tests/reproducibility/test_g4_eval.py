"""G4 evaluator tests: calibration-metric math and a small synthetic end-to-end run."""

from __future__ import annotations

import numpy as np
import polars as pl

from concord.features.allowlist import model_features
from concord.trust.evaluate_g4 import (_bound, brier_decomposition, ece, evaluate, mce,
                               reliability_curve)


def test_ece_zero_when_perfectly_calibrated():
    # prob == outcome rate in every bin → ECE 0
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p).astype(int)
    assert ece(p, y) < 0.02


def test_ece_large_when_confidently_wrong():
    p = np.full(1000, 0.9)
    y = np.zeros(1000, dtype=int)            # always predict 0.9, never right
    assert abs(ece(p, y) - 0.9) < 1e-9
    assert abs(mce(p, y) - 0.9) < 1e-9


def test_reliability_curve_counts_sum_to_n():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=500)
    y = rng.integers(0, 2, size=500)
    rc = reliability_curve(p, y)
    assert sum(b["count"] for b in rc) == 500 and len(rc) == 10


def test_brier_decomposition_components_nonneg_and_uncertainty():
    rng = np.random.default_rng(2)
    p = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < p).astype(int)
    d = brier_decomposition(p, y)
    base = float(y.mean())
    assert d["reliability"] >= 0 and d["resolution"] >= 0
    assert abs(d["uncertainty"] - base * (1 - base)) < 1e-9


def test_bound_parser():
    assert _bound(">= 0.02 absolute") == 0.02
    assert _bound(">= 0.78") == 0.78


def _synthetic_table(n=2400, seed=7):
    rng = np.random.default_rng(seed)
    feats = model_features()
    data = {f: rng.normal(size=n) for f in feats}
    data["n_dentist_outliers"] = rng.integers(0, 3, size=n).astype(float)
    data["top_pip"] = rng.uniform(0, 1, size=n)
    data["method"] = rng.choice(["susie_rss", "susie_inf", "rsparsepro"], size=n)
    data["y"] = (rng.uniform(size=n) < data["top_pip"]).astype(int)
    data["top_in_good_cs"] = rng.uniform(size=n) < 0.5
    data["chrom"] = rng.integers(1, 11, size=n)        # 10 chroms → 5 disjoint folds OK
    data["ld_id"] = [f"chr{c}_{i}" for i, c in enumerate(data["chrom"])]
    return pl.DataFrame(data)


def test_evaluate_runs_and_reports_recorded_structure(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    res = evaluate(path, n_splits=5)
    assert res["gate"] == "G4" and res["verdict"] in {"PASS", "FAIL"}
    assert set(res["criteria"]) == {"ece_improvement_over_raw_pip", "conformal_80_coverage"}
    assert res["thresholds"] == {"ece_improvement_min": 0.02, "conformal_80_min": 0.78}
    # leakage controls applied to the real design matrix; CV is chromosome-disjoint
    assert res["leakage_controls"]["design_columns_ok"] is True
    assert res["leakage_controls"]["leaky_columns"] == []
    # conformal coverage reported at all three nominal levels
    assert set(res["conformal_coverage"]) == {"nominal_80", "nominal_90", "nominal_95"}
    # permutation control present (leak detector)
    assert "trust_auroc" in res["permutation_control"]


def test_evaluate_permutation_collapses_discrimination(tmp_path):
    # On synthetic data with NO real feature signal (y depends only on top_pip, which is in the
    # design), a GLOBAL label shuffle must drive trust AUROC toward chance.
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=11).write_parquet(path)
    res = evaluate(path, n_splits=5)
    auroc = res["permutation_control"]["trust_auroc"]
    assert auroc is None or abs(auroc - 0.5) < 0.08
