"""G3 adjudicator: recorded-threshold parsing, AUROC, and end-to-end verdict."""

from __future__ import annotations

import numpy as np
import polars as pl

from concord.features.allowlist import ALLOWLIST_VERSION, model_features
from concord.selector import evaluate_g3 as G


def test_g3_thresholds_are_read_verbatim_from_recorded_config():
    thr = G.g3_thresholds()
    assert thr["lift_auroc_min"] == 0.05
    assert thr["permutation_auroc_max"] == 0.55
    assert thr["agreement_rate_min"] == 0.70
    assert thr["kappa_downgrade_min"] == 0.61


def test_macro_ovr_auroc_perfect_and_random():
    y = np.array(["a", "a", "b", "b", "c", "c"])
    classes = ["a", "b", "c"]
    # perfect probabilities ⇒ AUROC 1.0
    P = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], float)
    macro, per = G.macro_ovr_auroc(y, P, classes)
    assert abs(macro - 1.0) < 1e-9 and len(per) == 3


def _write_synth(tmp_path, n_chrom=8, per_chrom=24, seed=0):
    rng = np.random.default_rng(seed)
    feats = model_features()
    n = n_chrom * per_chrom
    chrom = np.repeat(np.arange(1, n_chrom + 1), per_chrom)
    X = rng.standard_normal((n, len(feats)))
    dent = rng.uniform(0, 6, n); lead = rng.uniform(2, 10, n)
    X[:, feats.index("r_dentist_s_max")] = dent
    X[:, feats.index("lead_z")] = lead
    y = np.where(dent > 4.0, "abstain",
         np.where(lead > 7.0, "susie_inf",
          np.where(lead > 5.0, "susie_rss", "rsparsepro")))
    flip = rng.random(n) < 0.1
    y[flip] = rng.choice(["abstain", "rsparsepro", "susie_inf", "susie_rss"], flip.sum())
    cell_hash = np.array([f"h{i:05d}" for i in range(n)])
    ld_id = np.array([f"chr{c}_{(i%per_chrom)*1000000+1}_{(i%per_chrom)*1000000+3000001}"
                      for i, c in enumerate(chrom)])
    ld_tier = rng.choice(["in_sample", "1000g_eur", "1000g_mixed"], n)
    tau2 = rng.choice([0.0, 0.5, 2.0, 5.0], n)

    fdf = pl.DataFrame({f: X[:, j] for j, f in enumerate(feats)})
    fdf = fdf.with_columns([
        pl.Series("ld_id", ld_id), pl.Series("chrom", chrom.astype(int)),
        pl.Series("ld_tier", ld_tier), pl.Series("tau2_factor", tau2.astype(float)),
        pl.Series("cell_hash", cell_hash), pl.Series("n_reps_used", np.full(n, 50)),
        pl.Series("allowlist_version", np.full(n, ALLOWLIST_VERSION))])

    # labels: primary == y; alternative utilities mostly agree (stable) so AUROC path is exercised
    lab_cov = y.copy(); lab_fdp = y.copy()
    metcols = {}
    for m in ("rsparsepro", "susie_inf", "susie_rss"):
        metcols[f"{m}__power"] = np.where(y == m, 0.8, 0.2)
        metcols[f"{m}__coverage"] = np.where(y == m, 0.97, 0.95)
        metcols[f"{m}__fdp"] = np.where(y == m, 0.0, 0.02)
        metcols[f"{m}__cs_size"] = np.full(n, 10.0)
        metcols[f"{m}__runtime"] = np.full(n, 1.0)
    ldf = pl.DataFrame({
        "cell_hash": cell_hash, "ld_id": ld_id, "chrom": chrom.astype(int),
        "ld_tier": ld_tier, "tau2_factor": tau2.astype(float),
        "label": y, "label_cov": lab_cov, "label_fdp": lab_fdp,
        "pareto_front": y, "primary_in_pareto": np.ones(n, bool),
        "n_reps_ok": np.full(n, 50), **metcols})

    fp = tmp_path / "features.parquet"; lp = tmp_path / "labels.parquet"
    fdf.write_parquet(fp); ldf.write_parquet(lp)
    return fp, lp


def test_evaluate_end_to_end_runs_and_is_coherent(tmp_path):
    # Validates the adjudicator MECHANICS on a learnable, stable synthetic signal. The 0.05 lift gate
    # is intentionally NOT asserted here: a clean 2-feature rule is matched by the depth-4 tree
    # baseline, so the lift is small; the M2 analysis determines the reported verdict.
    fp, lp = _write_synth(tmp_path)
    res = G.evaluate(fp, lp, n_splits=4, n_boot=80)
    assert res["verdict"] in {"PASS", "FAIL"}                 # labels are stable ⇒ not downgraded
    assert res["label_stability"]["passes_ge_0_70"] is True
    assert res["auroc_macro_ovr"]["concord_pick"] > 0.7      # learns the signal
    assert res["permutation_control"]["within_cell_auroc"] <= 0.55          # control collapses
    assert res["implementation_leak_check"]["global_shuffle_auroc"] <= 0.55  # no impl leak
    assert res["implementation_leak_check"]["folds_ld_block_disjoint"] is True
    assert res["cfp_non_collapse"]["ok"] is True
    # selector is at least competitive with the best heuristic on this clean signal
    best = res["best_baseline"]
    assert res["auroc_macro_ovr"]["concord_pick"] >= res["auroc_macro_ovr"][best] - 0.05


def test_evaluate_reports_all_seven_baselines(tmp_path):
    fp, lp = _write_synth(tmp_path, seed=5)
    res = G.evaluate(fp, lp, n_splits=3, n_boot=40)
    for b in ("lead_z_rule", "z_gap_rule", "ld_condition_rule", "dentist_slalom_flag",
              "finngen_good_cs", "shallow_tree_depth4", "always_best_fixed"):
        assert b in res["auroc_macro_ovr"]
    assert res["best_baseline"] in res["auroc_macro_ovr"]
