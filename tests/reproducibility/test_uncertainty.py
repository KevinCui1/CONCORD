"""Tests for the cluster-aware uncertainty + LAC set-composition helpers (audit/uncertainty.py)."""

from __future__ import annotations

import numpy as np

from concord.audit.uncertainty import (
    cluster_bootstrap_ci,
    coverage_ece_uncertainty,
    set_composition,
    weighted_estimands,
)


def test_cluster_bootstrap_ci_point_and_bracket():
    rng = np.random.default_rng(0)
    vals = rng.uniform(size=500)
    clusters = rng.integers(0, 20, size=500)
    res = cluster_bootstrap_ci(lambda r: float(vals[r].mean()), clusters, n_boot=500, seed=1)
    assert abs(res["point"] - float(vals.mean())) < 1e-12       # point uses all rows
    assert res["ci95"][0] <= res["point"] <= res["ci95"][1]     # CI brackets the point estimate
    assert res["n_clusters"] == 20 and res["se"] > 0


def test_cluster_bootstrap_ci_is_deterministic():
    vals = np.linspace(0, 1, 300)
    clusters = np.arange(300) % 15
    a = cluster_bootstrap_ci(lambda r: float(vals[r].mean()), clusters, n_boot=200, seed=7)
    b = cluster_bootstrap_ci(lambda r: float(vals[r].mean()), clusters, n_boot=200, seed=7)
    assert a == b


def test_weighted_estimands_row_vs_locus_differ_under_imbalance():
    # locus A: 100 rows all covered; locus B: 1 row not covered.
    ind = np.concatenate([np.ones(100), np.zeros(1)])
    loc = np.array(["A"] * 100 + ["B"] * 1)
    est = weighted_estimands(ind, loc)
    assert abs(est["row_weighted"] - 100 / 101) < 1e-9         # pooled ~0.990
    assert abs(est["locus_weighted"] - 0.5) < 1e-9            # mean of {1.0, 0.0}
    assert est["n_loci"] == 2


def test_weighted_estimands_drops_nan():
    ind = np.array([1.0, np.nan, 0.0, 1.0])
    loc = np.array(["A", "A", "B", "B"])
    est = weighted_estimands(ind, loc)
    assert abs(est["row_weighted"] - 2 / 3) < 1e-9            # NaN dropped: mean of [1,0,1]


def test_set_composition_partitions_and_size():
    # 4 rows: empty, both, singleton-yes, singleton-no
    c0 = np.array([False, True, False, True])
    c1 = np.array([False, True, True, False])
    comp = set_composition(c0, c1)
    assert comp["empty_rate"] == 0.25
    assert comp["ambiguous_both_rate"] == 0.25
    assert comp["singleton_yes_rate"] == 0.25
    assert comp["singleton_no_rate"] == 0.25
    # rates partition all rows; mean size = (0+2+1+1)/4
    total = (comp["empty_rate"] + comp["ambiguous_both_rate"]
             + comp["singleton_yes_rate"] + comp["singleton_no_rate"])
    assert abs(total - 1.0) < 1e-12
    assert abs(comp["mean_set_size"] - 1.0) < 1e-12


def test_coverage_ece_uncertainty_structure():
    rng = np.random.default_rng(3)
    n = 400
    y = (rng.uniform(size=n) < 0.4).astype(int)
    oof = np.clip(y * 0.6 + rng.uniform(size=n) * 0.4, 0, 1)
    chrom = rng.integers(1, 12, size=n)
    ld_id = np.array([f"loc{c}_{i % 5}" for i, c in enumerate(chrom)])
    alphas = (0.20, 0.10)
    covered = {a: (rng.uniform(size=n) < (1 - a)).astype(float) for a in alphas}
    sets = {a: {"c0": (rng.uniform(size=n) < 0.5), "c1": (rng.uniform(size=n) < 0.7)} for a in alphas}

    def _ece(p, yy):
        return float(np.abs(np.asarray(p) - np.asarray(yy)).mean())

    block = coverage_ece_uncertainty(oof, covered, sets, y, chrom, ld_id, _ece, alphas,
                                     n_boot=100, seed=0)
    for a in alphas:
        lvl = f"nominal_{int((1 - a) * 100)}"
        cov = block["coverage"][lvl]
        assert {"row_weighted", "locus_weighted", "chrom_cluster_ci", "locus_cluster_ci"} <= set(cov)
        assert set(block["set_composition"][lvl]) >= {"empty_rate", "ambiguous_both_rate", "mean_set_size"}
    assert {"point", "chrom_cluster_ci", "locus_cluster_ci"} <= set(block["ece"])
