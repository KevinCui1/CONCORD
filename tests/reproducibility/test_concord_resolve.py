from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from concord.audit.evaluate_targets import WITHIN_REGIME_FEATURES
from concord.features.allowlist import model_features
from concord.resolve.baselines import single_feature_names
from concord.resolve.concord_resolve import ConcordResolve, build_resolve_design
from concord.resolve.evaluate_resolve import evaluate


def _synthetic_table(*, n_loci=30, reps=3, seed=7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    feats = model_features()
    methods = ["susie_rss", "susie_inf", "rsparsepro"]
    tiers = ["in_sample", "1000g_eur"]
    taus = [0.0, 2.0]
    rows = []
    for li in range(n_loci):
        chrom = 1 + (li % 10)
        ld_id = f"chr{chrom}_loc{li}"
        for tier in tiers:
            for tau in taus:
                cell_hash = f"{ld_id}|{tier}|{tau:g}"
                for rep in range(reps):
                    fvec = {f: float(rng.normal()) for f in feats}
                    fvec["lead_z"] = float(abs(rng.normal(5, 2)))            # the resolvability driver
                    fvec["frac_dentist_outliers"] = float(rng.uniform(0, 0.2))
                    p_res = 1.0 / (1.0 + np.exp(-0.6 * (fvec["lead_z"] - 5.0)))
                    for m in methods:
                        tp = float(np.clip(rng.beta(2, 2) + 0.05 * (fvec["lead_z"] - 5), 0.01, 0.99))
                        y = int(rng.uniform() < p_res)
                        rows.append({**fvec, "method": m, "top_pip": tp, "y": y,
                                     "top_in_good_cs": bool(rng.uniform() < 0.5),
                                     "chrom": chrom, "ld_id": ld_id, "ld_tier": tier,
                                     "tau2_factor": tau, "cell_hash": cell_hash, "rep": rep})
    return pl.DataFrame(rows)


def test_reconstruction_anchor_fires_on_synthetic(tmp_path):
    # synthetic data cannot match the real-data audited Arm-B AUROC ⇒ the anchor guard must fire,
    # proving the real run is pinned to the committed audit score.
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    with pytest.raises(AssertionError):
        evaluate(path, n_splits=5, n_boot=50, check_audited=True)


def test_report_contract_and_verdicts(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    res = evaluate(path, n_splits=5, n_boot=200, check_audited=False)
    assert res["novelty_verdict"] in {"LEARNED_HEAD_ADDS_VALUE", "COLLAPSES_TO_SINGLE_DIAGNOSTIC"}
    assert res["analysis_thresholds"]["delta"] == 0.03           # target-audit margin
    assert res["analysis_thresholds"]["conformal_80_min"] == 0.78
    sp = res["severity_panel"]
    assert sp["best_single_diagnostic"] in single_feature_names()
    for key in ("arm_b_vs_best_single", "arm_b_vs_depth4_tree", "head_vs_best_single"):
        assert set(sp[key]) >= {"point", "ci95", "boot_p", "passes_delta", "ci_excludes_0"}
    assert "risk_coverage" in res["head"] and len(res["head"]["risk_coverage"]) == 10


def test_head_uses_only_17_within_regime_features():
    assert ConcordResolve.feature_names == sorted(WITHIN_REGIME_FEATURES)
    assert len(ConcordResolve.feature_names) == 17
    assert "top_pip" not in ConcordResolve.feature_names
    assert not any(f.startswith("method") for f in ConcordResolve.feature_names)


def test_build_design_is_instance_level(tmp_path):
    df = _synthetic_table(seed=4)
    X, y, groups, ld_id = build_resolve_design(df)
    n_inst = (df.select((pl.col("cell_hash").cast(str) + "|" + pl.col("rep").cast(str)))
              .unique().height)
    assert X.shape == (n_inst, 17)
    assert y.shape == (n_inst,) and groups.shape == (n_inst,) and ld_id.shape == (n_inst,)
    assert set(np.unique(y)) <= {0, 1}
    # resolvable is ANY method's y (max over the instance's method rows): if any row y==1 → instance 1
    inst = df.with_columns((pl.col("cell_hash").cast(str) + "|" + pl.col("rep").cast(str)).alias("_i"))
    truth = (inst.group_by("_i").agg(pl.col("y").max().alias("r")).sort("_i")["r"].to_numpy())
    assert np.array_equal(y, truth.astype(int))


def test_instance_regime_aligns_to_design_rows():
    # the severity panel's regime baseline is scored per-instance against y/X; both build_resolve_design
    # and _instance_regime group_by `_inst` then sort `_inst`, so they MUST share one row order. Lock it.
    from concord.resolve.concord_resolve import _instance_key
    from concord.resolve.evaluate_resolve import _instance_regime
    df = _synthetic_table(seed=6)
    X, y, groups, ld_id = build_resolve_design(df)
    regime = _instance_regime(df)
    assert regime.shape == (X.shape[0],)
    # independently re-derive the per-instance regime in the design's `_inst`-sorted order and compare.
    work = df.with_columns(_instance_key(df).alias("_inst"))
    ref = (work.group_by("_inst")
           .agg([pl.col("ld_tier").first(), pl.col("tau2_factor").first()])
           .sort("_inst"))
    expected = np.array([f"{t}|{f:g}" for t, f in
                         zip(ref["ld_tier"].to_numpy().astype(str), ref["tau2_factor"].to_numpy())])
    assert np.array_equal(regime, expected)


def test_empirical_set_coverage_is_monotone(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=9).write_parquet(path)
    res = evaluate(path, n_splits=5, n_boot=50, check_audited=False)
    cov = res["head"]["conformal_coverage"]
    # This is a behavioral regression check, not a formal coverage-guarantee test.
    assert cov["nominal_80"] >= 0.70
    assert cov["nominal_90"] >= cov["nominal_80"] - 1e-9      # higher nominal ⇒ ≥ coverage
    assert cov["nominal_95"] >= cov["nominal_90"] - 1e-9


def test_control_collapses_on_synthetic(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=11).write_parquet(path)
    res = evaluate(path, n_splits=5, n_boot=50, check_audited=False)
    assert res["control_global_shuffle"]["collapsed"] is True


def test_baselines_oof_and_within_regime(tmp_path):
    from concord.resolve.baselines import build_resolve_baselines
    df = _synthetic_table(seed=5)
    X, y, groups, _ld = build_resolve_design(df)
    base = build_resolve_baselines(X, list(WITHIN_REGIME_FEATURES), y, groups, n_splits=5)
    assert set(single_feature_names()) <= set(base)
    assert "composite::good_cs_style" in base and "tree::depth4" in base
    for name, score in base.items():
        assert not np.isnan(score).any(), f"{name} has NaN OOF rows"


def test_primary_contrast_is_deterministic(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=3).write_parquet(path)
    r1 = evaluate(path, n_splits=5, n_boot=100, check_audited=False)
    r2 = evaluate(path, n_splits=5, n_boot=100, check_audited=False)
    assert (r1["severity_panel"]["arm_b_vs_best_single"]["point"]
            == r2["severity_panel"]["arm_b_vs_best_single"]["point"])
    assert r1["novelty_verdict"] == r2["novelty_verdict"]
