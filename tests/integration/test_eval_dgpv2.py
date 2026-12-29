from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from concord.harness.locus_bundle import LocusBundle, read_locus_bundle, write_locus_bundle
from workflow.cluster.campaign import build_campaign
from workflow.cluster.run_locus import run_locus_grid
from workflow.cluster.eval_dgpv2_locus import TRUST_META, evaluate_locus
from concord.features.allowlist import model_features
from concord.methods.base import CredibleSet, FineMapResult

LOCUS_ID = "chr1_1000000_2000000"


class _Peaked:
    """Deterministic fake fine-mapper: a peaked PIP + one native-threshold 95% CS on variant 0."""

    @staticmethod
    def run(z, R, n, maf=None):
        p = len(z)
        pip = np.full(p, 0.02, dtype=float)
        pip[0] = 0.9
        cs = CredibleSet(indices=np.array([0]), coverage_level=0.95,
                         purity_min_abs_corr=1.0, passes_native_threshold=True)
        return FineMapResult(method="peaked", pip=pip, credible_sets=[cs],
                             status="ok", converged=True)


def _ar1(p: int, rho: float = 0.3) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def _setup(tmp_path, *, n_reps: int = 1):
    p = 12
    R = _ar1(p)
    ids = tuple(f"1:{1_000_000 + i}:A:G" for i in range(p))
    raw = LocusBundle(
        index=0, locus_id=LOCUS_ID, chrom=np.ones(p, dtype=int),
        position=np.arange(1_000_000, 1_000_000 + p), a1=("A",) * p, a2=("G",) * p,
        variant_ids=ids, maf_gen=np.full(p, 0.2), R_gen=R,
        R_fit_by_tier={"in_sample": R, "1000g_eur": R, "1000g_mixed": R},
        source_provenance={"kind": "test"},
    )
    bundle_root = tmp_path / "bundles"
    bundle = read_locus_bundle(write_locus_bundle(raw, bundle_root / "locus=000"))
    campaign = build_campaign(
        run_id="evaltest", purpose="test", run_type="unit", base_seed=17, n_reps=n_reps,
        bundles=[{"index": 0, "locus_id": LOCUS_ID, "bundle_sha256": bundle.bundle_sha256,
                  "relative_path": "locus=000", "role": "fit"}],
        code_provenance={"source_release": "working-tree", "dirty": True},
    )
    output_root = tmp_path / "output"
    methods = {name: _Peaked for name in campaign.document["methods"]}
    run_locus_grid(output_root / "concord" / campaign.run_id / "locus=000",
                   bundle, campaign, methods=methods)
    campaign_path = tmp_path / "campaign.json"
    campaign_path.write_text(json.dumps(campaign.document, sort_keys=True, indent=2))
    return bundle_root, output_root, campaign_path, campaign


def test_shard_schema_counts_and_integrity(tmp_path):
    bundle_root, output_root, campaign_path, campaign = _setup(tmp_path)
    shard, report = evaluate_locus(campaign_path, bundle_root, output_root, 0)

    # 36 cells x 1 rep x 3 methods.
    assert shard.height == 36 * 1 * len(campaign.document["methods"])
    assert report["complete_and_clean"] is True
    assert report["integrity"]["n_mismatch"] == 0
    assert report["integrity"]["n_rehashed"] == report["integrity"]["n_recorded_artifacts"] > 0
    assert report["integrity"]["diag_binding_ok"] == 36
    assert report["errors"] == []
    assert report["replicates_read"] == 36

    # Every allowlist feature + the trust-table meta columns are present (frozen-head input contract).
    for col in list(model_features()) + list(TRUST_META):
        assert col in shard.columns, col
    # DGP-law + G2 columns present.
    for col in ("K", "n_causal", "fallback", "realized_vg", "vg_target", "quad_form_sRs",
                "signs_pos", "signs_n", "ncp_abs_sum", "cs95_covers_any_causal",
                "n_pip_ge_0_5", "n_false_pip_ge_0_5", "status"):
        assert col in shard.columns, col


def test_dgp_law_identities(tmp_path):
    bundle_root, output_root, campaign_path, _ = _setup(tmp_path)
    shard, _ = evaluate_locus(campaign_path, bundle_root, output_root, 0)
    rep_level = shard.unique(subset=["cell_hash", "rep"])
    # K matches the number of planted causals and the number of drawn signs, per replicate.
    assert (rep_level["K"] == rep_level["n_causal"]).all()
    assert (rep_level["K"] == rep_level["signs_n"]).all()
    assert set(rep_level["K"].to_list()) <= {2, 3, 5}
    # Non-fallback draws realize the target genetic variance (bᵀ R_CC b = vg_target).
    nonfb = rep_level.filter(~pl.col("fallback"))
    if nonfb.height:
        rel = (nonfb["realized_vg"] - nonfb["vg_target"]).abs() / nonfb["vg_target"]
        assert float(rel.max()) < 1e-6
    # NCP magnitude is finite and positive.
    assert bool((rep_level["ncp_abs_sum"] > 0).all())


def test_ok_rows_have_outcomes_and_are_head_scorable(tmp_path):
    bundle_root, output_root, campaign_path, _ = _setup(tmp_path)
    shard, _ = evaluate_locus(campaign_path, bundle_root, output_root, 0)
    ok = shard.filter(pl.col("status") == "ok")
    assert ok.height == shard.height  # the fake method always returns ok
    assert ok["y"].null_count() == 0 and ok["top_pip"].null_count() == 0
    # top variant is index 0 (the peaked fake), so top_in_good_cs is True (native-threshold CS on 0).
    assert bool(ok["top_in_good_cs"].all())

    # The shard's OK rows satisfy the frozen-head design contract (score with no refit).
    from concord.trust.concord_trust import build_design
    from concord.resolve.concord_resolve import build_resolve_design
    X, y, cols, method_arr = build_design(ok, methods=("rsparsepro", "susie_inf", "susie_rss"))
    assert X.shape[1] == len(model_features()) + 1 + 3  # 29 features + top_pip + 3 method one-hots
    assert np.all(np.isfinite(X))
    Xr, yr, groups, ld_id = build_resolve_design(ok)
    assert Xr.shape[1] == 17
    assert len(yr) == ok.select(["cell_hash", "rep"]).unique().height


def test_integrity_detects_tampered_artifact(tmp_path):
    bundle_root, output_root, campaign_path, campaign = _setup(tmp_path)
    locus = output_root / "concord" / campaign.run_id / "locus=000"
    target = next(locus.glob("cell=*/0.methods_meta.json"))
    target.write_text(target.read_text() + " ")   # byte change not reflected in the completion marker
    shard, report = evaluate_locus(campaign_path, bundle_root, output_root, 0)
    assert report["integrity"]["n_mismatch"] >= 1
    assert report["complete_and_clean"] is False


def test_no_refit_apply_trust_on_frozen_artifact(tmp_path):
    """End-to-end: the multi-causal shard scores the shipped frozen head with no refit."""
    joblib = pytest.importorskip("joblib")
    from pathlib import Path
    art = Path("src/concord/artifacts/concord_trust.joblib")
    if not art.is_file():
        pytest.skip("frozen trust artifact not present")
    from concord.audit.sealed_final_eval import apply_trust
    bundle_root, output_root, campaign_path, _ = _setup(tmp_path)
    shard, _ = evaluate_locus(campaign_path, bundle_root, output_root, 0)
    res = apply_trust(shard.filter(pl.col("status") == "ok"), joblib.load(art))
    assert 0.0 <= res["ece_trust"] <= 1.0
    assert res["n_rows"] == shard.height
    assert np.isfinite(res["auroc_trust"])


# Stage-B (reduce/adjudication) unit tests on small synthetic frames
def _rep_rows(ld_id, cell_hash, K, ld_tier, tau2f, rep, *, fallback=False, realized_vg=6.4e-4,
              methods=("rsparsepro", "susie_inf", "susie_rss"), cover=(1, 1, 1), y=(1, 1, 1),
              nfalse=(0, 0, 0), ncalls=(1, 1, 1), status=("ok", "ok", "ok")):
    rows = []
    for i, m in enumerate(methods):
        rows.append({
            "ld_id": ld_id, "chrom": 1, "ld_tier": ld_tier, "tau2_factor": float(tau2f),
            "cell_hash": cell_hash, "rep": rep, "method": m, "status": status[i],
            "K": K, "n_causal": K, "signs_n": K, "signs_pos": K // 2, "fallback": fallback,
            "fallback_reason": "norm_inflation_cap" if fallback else "",
            "vg_target": 6.4e-4, "realized_vg": realized_vg, "ncp_abs_sum": float(K),
            "y": (y[i] if status[i] == "ok" else None),
            "cs95_covers_any_causal": (bool(cover[i]) if status[i] == "ok" else None),
            "n_false_pip_ge_0_9": (nfalse[i] if status[i] == "ok" else None),
            "n_pip_ge_0_9": (ncalls[i] if status[i] == "ok" else None),
        })
    return rows


def test_stageb_wilson_and_dgp_law():
    from workflow.cluster.eval_dgpv2_reduce import _wilson, validate_dgp_law
    lo, hi = _wilson(8, 10)
    assert 0.0 <= lo < 0.8 < hi <= 1.0
    rows = []
    for K in (2, 3, 5):
        for rep in range(4):
            rows += _rep_rows(f"chr1_{K}_{rep}", f"cell{K}", K, "in_sample", 0.0, rep,
                              realized_vg=6.4e-4)
    df = pl.DataFrame(rows)
    out = validate_dgp_law(df)
    assert out["effect_scaling"]["identity_holds_1e_9"] is True
    assert out["causal_identity"]["holds"] is True
    # ncp_abs_sum=K over n_causal=K -> mean 1.0 for every K (not decreasing) -> monotone False here
    assert out["ncp_by_K"]["values"]["K=2"]["mean_abs_per_causal_ncp"] == 1.0


def test_stageb_g2_divergence_detects_a_planted_gap():
    from workflow.cluster.eval_dgpv2_reduce import evaluate_g2_multicausal
    rows = []
    # Two stress factors vary (ld_tier, tau2_factor) x K, with method A always covering and method C never,
    # across many loci -> a large, consistent coverage gap that must be flagged divergent.
    for K in (2, 3, 5):
        for ld in ("in_sample", "1000g_eur", "1000g_mixed"):
            for t2 in (0.0, 5.0):
                for locus in range(12):
                    rows += _rep_rows(f"chr{locus}_x", f"c{K}{ld}{t2}", K, ld, t2, 0,
                                      cover=(1, 1, 0), y=(1, 1, 0))
    out = evaluate_g2_multicausal(pl.DataFrame(rows))
    assert out["verdict"] == "PASS"
    assert out["n_divergent_cells"] >= 3
    assert out["breadth_path_a_ge3cells_ge2factors"] is True


def test_stageb_pairing_joins_by_ld_id_and_drops_unpaired():
    """Between-method pairing must be an inner join on ld_id, invariant to row order, and must drop
    loci present for only one method of the pair (regression for the unordered-group-by / positional
    -truncation defect)."""
    from workflow.cluster.eval_dgpv2_reduce import _cell_collect, _paired_arrays, METHODS
    m0, m1, m2 = METHODS
    # loci L0..L3 present for all three methods; L4 present for m0 only.
    cov = {"L0": (1, 0, 1), "L1": (1, 0, 0), "L2": (0, 1, 1), "L3": (1, 1, 0)}
    rows = []
    for ld, cvec in cov.items():
        rows += _rep_rows(ld, f"cell_{ld}", 2, "in_sample", 0.0, 0, cover=cvec, y=cvec)
    rows += _rep_rows("L4", "cell_L4", 2, "in_sample", 0.0, 0,
                      methods=(m0,), cover=(1,), y=(1,), nfalse=(0,), ncalls=(1,), status=("ok",))
    df = pl.DataFrame(rows, strict=False)

    collected = _cell_collect(df)
    assert set(collected[m0].keys()) == {"L0", "L1", "L2", "L3", "L4"}
    assert set(collected[m1].keys()) == {"L0", "L1", "L2", "L3"}

    pa, pb, common = _paired_arrays(collected, m0, m1)
    assert common == ["L0", "L1", "L2", "L3"]          # L4 dropped (inner join), not truncated
    # arrays are aligned to the sorted common ld_id order
    assert pa["cov"] == [1.0, 1.0, 0.0, 1.0]           # m0 coverage on L0..L3
    assert pb["cov"] == [0.0, 0.0, 1.0, 1.0]           # m1 coverage on L0..L3

    # Order invariance: scrambling the input rows must not change the paired arrays.
    import random
    scrambled = list(rows)
    random.Random(0).shuffle(scrambled)
    pa2, pb2, common2 = _paired_arrays(_cell_collect(pl.DataFrame(scrambled, strict=False)), m0, m1)
    assert common2 == common and pa2 == pa and pb2 == pb


def test_stageb_pathb_recorded_monotone_rule():
    """Path-B is the recorded rule: fixed (pair, metric) coverage/FDR |delta| monotone across one
    factor's ordered levels with the top level BH-significant. Recovery-spread must NOT drive it."""
    from workflow.cluster.eval_dgpv2_reduce import _monotone_path_multicausal
    base = dict(pair="rsparsepro|susie_rss", metric="coverage", K=2, tau2_factor=0.0)
    ladder = [
        {**base, "ld_tier": "in_sample",   "delta": 0.01, "significant_divergence": False},
        {**base, "ld_tier": "1000g_eur",   "delta": 0.05, "significant_divergence": False},
        {**base, "ld_tier": "1000g_mixed", "delta": 0.12, "significant_divergence": True},
    ]
    found, detail = _monotone_path_multicausal(ladder)
    assert found is True and detail and detail[0]["vary"] == "ld_tier"

    # break top-level significance -> no path-B
    no_sig = [dict(t) for t in ladder]; no_sig[-1]["significant_divergence"] = False
    assert _monotone_path_multicausal(no_sig)[0] is False
    # break monotonicity -> no path-B
    non_mono = [dict(t) for t in ladder]; non_mono[-1]["delta"] = 0.02
    assert _monotone_path_multicausal(non_mono)[0] is False


def test_stageb_complete_case_exclusions_accounting():
    """The complete-case survivorship denominators/exclusions must be recorded machine-readably."""
    from workflow.cluster.eval_dgpv2_reduce import evaluate_g2_multicausal
    rows = []
    rows += _rep_rows("L0", "cellA", 2, "in_sample", 0.0, 0, cover=(1, 1, 0), y=(1, 1, 0))
    # rep1: one method fails -> instance dropped by the symmetric complete-case rule
    rows += _rep_rows("L0", "cellA", 2, "in_sample", 0.0, 1, cover=(1, 1, 1), y=(1, 1, 1),
                      status=("ok", "ok", "fail"))
    df = pl.DataFrame(rows, strict=False)
    prim = evaluate_g2_multicausal(df, complete_case=False)
    cc = evaluate_g2_multicausal(df, complete_case=True)
    assert prim["exclusions"]["policy"] == "availability_conditional"
    assert prim["exclusions"]["n_instances_total"] == 2
    assert cc["exclusions"]["policy"] == "complete_case_all3ok"
    assert cc["exclusions"]["n_instances_all3_methods_ok"] == 1
    assert cc["exclusions"]["n_instances_dropped_by_complete_case"] == 1
    assert cc["exclusions"]["n_method_rows_not_ok"] == 1


def test_committed_m25_artifacts_contract():
    """Contract over the committed M2.5 outputs: prespecified z_gap comparator + locus-clustered CIs,
    trust cluster-bootstrap CIs, and the full complete-case detail file. Regresses if the reducer is
    ever run with the pre-repair code."""
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "results/studies/M2.5_multicausal_gate_adjudication"
    r = json.loads((d / "resolve_multicausal_results.json").read_text())["primary_final40"]["lift"]
    assert r["comparator"] == "prespecified_z_gap"
    lo, hi = r["ci_95_locus_clustered"]
    assert lo <= r["lift_over_prespecified"] <= hi
    assert isinstance(r["clears_delta_0_03_robust"], bool)
    t = json.loads((d / "trust_multicausal_results.json").read_text())["primary_final40"]["cluster_bootstrap"]
    for k in ("ece_improvement_over_raw_pip_ci95", "conformal_80_coverage_ci95", "auroc_trust_ci95"):
        clo, chi = t[k]
        assert clo <= chi
    cc = json.loads((d / "g2_multicausal_complete_case.json").read_text())
    assert cc["all_tests"] and "n_paired_loci" in cc["all_tests"][0]
    assert cc["exclusions"]["policy"] == "complete_case_all3ok"
    xc = json.loads((d / "internal_consistency_crosscheck.json").read_text())
    assert xc["is_independent_of_stage_a_dataframe"] is False


def test_stageb_completeness_counts():
    from workflow.cluster.eval_dgpv2_reduce import adjudicate_completeness
    integ = [{"index": i, "replicates_read": 1800, "complete_and_clean": True, "errors": [],
              "integrity": {"n_recorded_artifacts": 7236, "n_rehashed": 7236, "n_mismatch": 0,
                            "diag_binding_ok": 1800}} for i in range(200)]
    df = pl.DataFrame(_rep_rows("chr1_1_2", "c", 2, "in_sample", 0.0, 0))
    out = adjudicate_completeness(integ, df)
    assert out["loci_complete_and_clean"] == 200
    assert out["integrity"]["n_mismatch"] == 0
