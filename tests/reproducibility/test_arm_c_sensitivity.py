from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from concord.audit.arm_c_sensitivity import _build_difficulty, _instance_key, run_sensitivity
from concord.features.allowlist import model_features


def _synthetic_table(*, n_loci=24, reps=3, seed=7) -> pl.DataFrame:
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
                    fvec["lead_z"] = float(abs(rng.normal(5, 2)))
                    fvec["n_dentist_outliers"] = float(rng.integers(0, 3))
                    for m in methods:
                        tp = float(np.clip(rng.beta(2, 2) + 0.05 * (fvec["lead_z"] - 5), 0.01, 0.99))
                        y = int(rng.uniform() < tp)
                        rows.append({**fvec, "method": m, "top_pip": tp, "y": y,
                                     "top_in_good_cs": bool(rng.uniform() < 0.5),
                                     "chrom": chrom, "ld_id": ld_id, "ld_tier": tier,
                                     "tau2_factor": tau, "cell_hash": cell_hash, "rep": rep})
    return pl.DataFrame(rows)


def test_reports_contract_and_verdicts(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    res = run_sensitivity(path, n_splits=5, n_boot=200, check_audited=False)
    assert res["primary_verdict"] in {"GUARD_BEATS_DIFFICULTY", "COLLAPSES_TO_DIFFICULTY"}
    assert isinstance(res["guard_claim_licensed"], bool)
    for key in ("primary_contrast_guard_vs_difficulty",
                "severe_contrast_guard_vs_difficulty_plus_method"):
        c = res[key]
        assert set(c) >= {"point", "ci95", "boot_p", "passes_delta", "ci_excludes_0"}
    assert set(res["per_method"]) == {"susie_rss", "susie_inf", "rsparsepro"}
    assert res["analysis_thresholds"]["delta"] == 0.03   # same margin as the target audit


def test_guard_excludes_top_pip_pre_run(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    res = run_sensitivity(path, n_splits=5, n_boot=100, check_audited=False)
    gd = res["guard_design"]
    assert gd["top_pip_excluded"] is True
    # inputs = the 29 allowlist features + one-hot for each method; top_pip is NOT an input
    assert gd["n_inputs"] == gd["n_allowlist_features"] + gd["n_method_onehot"]
    assert "top_pip" not in set(model_features())


def test_difficulty_broadcast_is_method_agnostic(tmp_path):
    # the difficulty baseline must be IDENTICAL across a method-instance's rows (Arm-B is per-locus)
    df = _synthetic_table(seed=5)
    diff = _build_difficulty(df, n_splits=5, seed=20260619)
    work = df.with_columns(_instance_key(df).alias("_inst")).with_columns(
        pl.Series("_d", diff["broadcast"]))
    spread = work.group_by("_inst").agg((pl.col("_d").max() - pl.col("_d").min()).alias("rng"))
    assert float(spread["rng"].max()) == 0.0           # constant within every instance


def test_control_collapses_on_synthetic_noise(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=11).write_parquet(path)
    res = run_sensitivity(path, n_splits=5, n_boot=200, check_audited=False)
    assert res["control_global_shuffle"]["collapsed"] is True


def test_check_audited_guardrail_raises_on_mismatch(tmp_path):
    # synthetic data cannot match the real-data audited AUROC anchors ⇒ the guard rail must fire,
    # proving the real run is pinned to the committed audit scores.
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    with pytest.raises(AssertionError):
        run_sensitivity(path, n_splits=5, n_boot=50, check_audited=True)


def test_primary_contrast_is_deterministic(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=3).write_parquet(path)
    r1 = run_sensitivity(path, n_splits=5, n_boot=100, check_audited=False)
    r2 = run_sensitivity(path, n_splits=5, n_boot=100, check_audited=False)
    assert (r1["primary_contrast_guard_vs_difficulty"]["point"]
            == r2["primary_contrast_guard_vs_difficulty"]["point"])
    assert r1["primary_verdict"] == r2["primary_verdict"]
