"""Unit tests for the G2 evaluator + manifest selection."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(modname, relpath):
    import sys
    spec = importlib.util.spec_from_file_location(modname, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod          # register before exec (frozen dataclass needs __module__)
    spec.loader.exec_module(mod)
    return mod


g2 = _load("evaluate_g2", "analysis/milestones/M2.0_stress_benchmark/evaluate_g2.py")
bm = _load("build_stress_manifest", "analysis/milestones/M2.0_stress_benchmark/build_stress_manifest.py")


def test_g2_thresholds_parsed_from_recorded_config():
    thr = g2.g2_thresholds()
    assert thr["delta_coverage"] == pytest.approx(0.05)
    assert thr["delta_fdr"] == pytest.approx(0.10)


def test_benjamini_hochberg_basic():
    p = [0.001, 0.2, 0.03, 0.8]
    rej = g2.benjamini_hochberg(p, q=0.05)
    assert rej[0] is True            # 0.001 clearly rejected
    assert rej[3] is False           # 0.8 not rejected
    # NaN never rejects
    assert g2.benjamini_hochberg([float("nan"), 0.9])[0] is False


def test_benjamini_hochberg_all_null():
    assert g2.benjamini_hochberg([0.9, 0.8, 0.95], q=0.05) == [False, False, False]


def test_paired_diff_boot_detects_real_coverage_gap():
    # method A covers ~0.98 per locus, method B ~0.80 -> big, consistent gap
    a = {"cov": [0.98, 0.97, 0.99, 0.98, 0.96, 0.99]}
    b = {"cov": [0.82, 0.79, 0.81, 0.80, 0.78, 0.83]}
    point, lo, hi, p = g2._paired_diff_boot(a, b, kind="coverage", n_boot=500)
    assert point > 0.10
    assert p < 0.05                  # significant
    assert lo > 0                    # CI excludes 0


def test_paired_diff_boot_no_gap_is_nonsignificant():
    a = {"cov": [0.95, 0.94, 0.96, 0.95, 0.93, 0.95]}
    b = {"cov": [0.95, 0.95, 0.94, 0.96, 0.94, 0.95]}
    point, lo, hi, p = g2._paired_diff_boot(a, b, kind="coverage", n_boot=500)
    assert abs(point) < 0.05
    assert p > 0.05


def test_paired_diff_boot_fdr_pooled():
    # A makes many false high-pip calls; B almost none
    a = {"false": [8, 9, 7, 8], "calls": [10, 10, 9, 10]}
    b = {"false": [0, 1, 0, 0], "calls": [10, 11, 9, 10]}
    point, lo, hi, p = g2._paired_diff_boot(a, b, kind="fdr", n_boot=500)
    assert point > 0.10
    assert p < 0.05


def test_monotone_path_detects_increasing_divergence():
    # construct synthetic tests: a coverage gap that increases across LD tiers, top significant
    def t(tier, mag, sig):
        return {"pair": "a-vs-b", "metric": "coverage", "ld_tier": tier, "tau2_factor": 0.0,
                "delta": mag, "significant_divergence": sig}
    tests = [t("in_sample", 0.01, False), t("1000g_eur", 0.06, True), t("1000g_mixed", 0.12, True)]
    found, detail = g2._monotone_path(tests)
    assert found is True
    assert detail and detail[0]["vary"] == "ld_tier"


def test_evaluate_empty_dir_not_a_fail(tmp_path):
    res = g2.evaluate(tmp_path, n_reps=10)
    assert res["verdict"] == "NOT_EVALUATED"


def test_evaluate_full_path_runs_and_detects_divergence(tmp_path):
    """End-to-end evaluate() on a tiny synthetic results dir (guards the metric/kind call path).

    Builds 3 LD-tier cells x 1 locus x several reps where one method covers the causal and the
    other does not under the OOS tiers -> a real coverage gap the evaluator should surface."""
    from concord.harness.g1_cells import persist_replicate
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.harness.rss_simulate import SimResult
    from concord.methods.base import CredibleSet, FineMapResult

    p = 8
    R = np.eye(p)
    causal = 2
    n_reps = 8
    for tier in ("in_sample", "1000g_eur", "1000g_mixed"):
        cell = make_stress_cell(StressSpec(tier, 0.0), "chrTEST", R, K=1, beta=0.02,
                                n_samples=1000, base_seed=1, r_fit_sha256=tier)
        for rep in range(n_reps):
            beta = np.zeros(p); beta[causal] = 0.02
            sim = SimResult(z=np.zeros(p), beta=beta, causal_idx=np.array([causal]))
            res = {}
            for m in ("susie_rss", "susie_inf", "rsparsepro"):
                pip = np.zeros(p)
                # susie_rss always covers; the others miss under OOS tiers -> divergence
                covers = (m == "susie_rss") or (tier == "in_sample")
                if covers:
                    pip[causal] = 0.97
                    cs = [CredibleSet(indices=np.array([causal]), coverage_level=0.95,
                                      purity_min_abs_corr=1.0, passes_native_threshold=True)]
                else:
                    pip[(causal + 1) % p] = 0.97   # confident but WRONG
                    cs = [CredibleSet(indices=np.array([(causal + 1) % p]), coverage_level=0.95,
                                      purity_min_abs_corr=1.0, passes_native_threshold=True)]
                res[m] = FineMapResult(method=m, pip=pip, credible_sets=cs)
            persist_replicate(tmp_path, cell, rep, sim, res)

    out = g2.evaluate(tmp_path, n_reps=n_reps)
    assert out["verdict"] in ("PASS", "FAIL")     # ran without the metric/kind TypeError
    assert out["n_cells"] == 3
    assert out["n_tests"] == 3 * 3 * 2            # 3 cells x 3 pairs x 2 metrics
    # the OOS cells should show a significant coverage divergence for the susie_rss pairs
    assert out["n_diverging_cells"] >= 1


def test_complete_case_drops_reps_where_any_method_failed(tmp_path):
    from concord.harness.g1_cells import persist_replicate
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.harness.rss_simulate import SimResult
    from concord.methods.base import CredibleSet, FineMapResult, STATUS_ERROR

    p = 8
    causal = 2
    n_reps = 4
    cell = make_stress_cell(StressSpec("in_sample", 0.0), "chrCC", np.eye(p), K=1, beta=0.02,
                            n_samples=1000, base_seed=1, r_fit_sha256="cc")
    for rep in range(n_reps):
        beta = np.zeros(p); beta[causal] = 0.02
        sim = SimResult(z=np.zeros(p), beta=beta, causal_idx=np.array([causal]))
        res = {}
        for m in ("susie_rss", "susie_inf", "rsparsepro"):
            pip = np.zeros(p)
            hit = causal if (m != "susie_rss" or rep < 2) else (causal + 1) % p  # rss wrong on 2,3
            pip[hit] = 0.97
            cs = [CredibleSet(indices=np.array([hit]), coverage_level=0.95,
                              purity_min_abs_corr=1.0, passes_native_threshold=True)]
            status = STATUS_ERROR if (m == "susie_inf" and rep >= 2) else "ok"
            res[m] = FineMapResult(method=m, pip=pip, credible_sets=cs, status=status)
        persist_replicate(tmp_path, cell, rep, sim, res)

    key = "in_sample|tau2x0"
    avail = g2.evaluate(tmp_path, n_reps=n_reps, complete_case=False)
    comp = g2.evaluate(tmp_path, n_reps=n_reps, complete_case=True)

    assert avail["population"] == "availability_conditional"
    assert comp["population"] == "complete_case"
    assert avail["per_cell_metrics"][key]["susie_rss"]["coverage"] == pytest.approx(0.5)
    assert comp["per_cell_metrics"][key]["susie_rss"]["coverage"] == pytest.approx(1.0)


# Manifest selection.
def test_parse_and_exclusions():
    assert bm.parse_prefix("chr6_25000001_28000001") == (6, 25000001, 28000001)
    # MHC overlap excluded
    assert bm.is_excluded("chr6_25000001_28000001") is True
    # 17q21.31 overlap excluded
    assert bm.is_excluded("chr17_44000001_47000001") is True
    # LCT overlap excluded
    assert bm.is_excluded("chr2_135000001_138000001") is True
    # a clean autosomal region kept
    assert bm.is_excluded("chr1_1000001_4000001") is False
    # non-autosomal excluded
    assert bm.is_excluded("chr23_1_3000001") is True


def test_select_is_deterministic_and_excludes():
    prefixes = [f"chr{c}_{s*3000000+1}_{(s+1)*3000000+1}" for c in range(1, 23) for s in range(20)]
    # add some excluded ones
    prefixes += ["chr6_25000001_28000001", "chr17_44000001_47000001"]
    sel1 = bm.select_region_prefixes(prefixes, n=50, seed=20260604)
    sel2 = bm.select_region_prefixes(prefixes, n=50, seed=20260604)
    assert sel1 == sel2                       # deterministic
    assert len(sel1) == 50
    assert all(not bm.is_excluded(p) for p in sel1)
    assert "chr6_25000001_28000001" not in sel1
