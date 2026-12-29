from __future__ import annotations

import numpy as np
import polars as pl

from concord.audit.evaluate_targets import (
    DELTA, SELECTED_ECE_MAX, WITHIN_REGIME_FEATURES, _pick_per_instance, _ranking_scores,
    benjamini_hochberg, evaluate,
)
from concord.features.allowlist import METADATA_COLUMNS, model_features


def _synthetic_table(*, n_loci=24, reps=3, seed=7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    feats = model_features()
    methods = ["susie_rss", "susie_inf", "rsparsepro"]
    tiers = ["in_sample", "1000g_eur"]
    taus = [0.0, 2.0]
    rows = []
    for li in range(n_loci):
        chrom = 1 + (li % 10)                      # 10 chroms → 5 disjoint folds OK
        ld_id = f"chr{chrom}_loc{li}"
        for tier in tiers:
            for tau in taus:
                cell_hash = f"{ld_id}|{tier}|{tau:g}"
                for rep in range(reps):
                    # per-instance feature draw (shared across methods, as in real data)
                    fvec = {f: float(rng.normal()) for f in feats}
                    fvec["lead_z"] = float(abs(rng.normal(5, 2)))      # signal carrier
                    fvec["n_dentist_outliers"] = float(rng.integers(0, 3))
                    for m in methods:
                        # planted: stronger lead_z ⇒ higher top_pip ⇒ more often causal
                        tp = float(np.clip(rng.beta(2, 2) + 0.05 * (fvec["lead_z"] - 5), 0.01, 0.99))
                        y = int(rng.uniform() < tp)
                        rows.append({**fvec, "method": m, "top_pip": tp, "y": y,
                                     "top_in_good_cs": bool(rng.uniform() < 0.5),
                                     "chrom": chrom, "ld_id": ld_id, "ld_tier": tier,
                                     "tau2_factor": tau, "cell_hash": cell_hash, "rep": rep})
    return pl.DataFrame(rows)


def test_pick_per_instance_selects_argmax():
    inst = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.9, 0.5, 0.2, 0.8])
    chosen = _pick_per_instance(inst, score)
    assert list(chosen) == [1, 4]                  # row 1 in inst 0, row 4 in inst 1


def test_ranking_scores_global_vs_keyed():
    method = np.array(["a", "a", "b", "b"])
    key = np.array(["x", "y", "x", "y"])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    keyed = _ranking_scores(method, key, y)
    assert keyed[0] == 1.0 and keyed[3] == 1.0     # method's causal rate within its key group


def test_benjamini_hochberg_basic():
    assert benjamini_hochberg([0.001, 0.5, float("nan")], q=0.05)[0] is True
    assert benjamini_hochberg([0.5, 0.6], q=0.05) == [False, False]


def test_within_regime_features_excludes_regime_and_metadata():
    # the 17 within-regime features must never include the latent stress-regime labels or metadata
    assert "ld_tier" not in WITHIN_REGIME_FEATURES and "tau2_factor" not in WITHIN_REGIME_FEATURES
    assert not (set(WITHIN_REGIME_FEATURES) & METADATA_COLUMNS)
    assert "top_pip" not in WITHIN_REGIME_FEATURES and len(WITHIN_REGIME_FEATURES) == 17


def test_evaluate_reports_three_arms_and_verdicts(tmp_path):
    path = tmp_path / "trust_table.parquet"
    _synthetic_table().write_parquet(path)
    res = evaluate(path, n_splits=5, n_boot=200)
    assert set(res["verdicts"]) == {"arm_a_arbitration", "arm_b_difficulty", "arm_c_guard"}
    for v in res["verdicts"].values():
        assert v in {"PASS", "PARTIAL", "FAIL"}
    assert res["analysis_thresholds"]["delta"] == DELTA
    assert res["analysis_thresholds"]["selected_ece_max"] == SELECTED_ECE_MAX
    assert len(res["bh_regime_contrasts"]["reject"]) == 3
    # Arm A reports the decisive B4 contrast and a selected-output ECE
    assert "contrast_vs_B4_regime" in res["arm_a_arbitration"]
    assert "selected_output_ece" in res["arm_a_arbitration"]
    # Arm C excludes top_pip (a post-run quantity) from the pre-run guard inputs
    assert res["arm_c_guard"]["top_pip_excluded"] is True


def test_controls_collapse_on_synthetic_noise(tmp_path):
    # features carry little real cross-validated signal ⇒ the global-shuffle controls must collapse
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=11).write_parquet(path)
    res = evaluate(path, n_splits=5, n_boot=200)
    assert res["arm_a_arbitration"]["control_global_shuffle"]["collapsed"] is True
    assert res["arm_b_difficulty"]["control_global_shuffle"]["collapsed"] is True
    assert res["arm_c_guard"]["control_global_shuffle"]["collapsed"] is True


def test_arm_a_is_deterministic(tmp_path):
    # argmax-over-trust is parameter-free ⇒ identical precision across repeated evaluation
    path = tmp_path / "trust_table.parquet"
    _synthetic_table(seed=3).write_parquet(path)
    r1 = evaluate(path, n_splits=5, n_boot=100)
    r2 = evaluate(path, n_splits=5, n_boot=100)
    assert (r1["arm_a_arbitration"]["precision"]["argmax_trust"]
            == r2["arm_a_arbitration"]["precision"]["argmax_trust"])
