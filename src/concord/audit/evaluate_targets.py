"""Compare arbitration, resolvability and method-specific reliability against regime baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from concord.features.allowlist import ALLOWLIST, features_for_method, model_features
from concord.selector.concord_pick import make_folds
from concord.trust.concord_trust import build_design
from concord.trust.evaluate_g4 import ece, run_oof_trust

SEED = 20260619

# Analysis thresholds used by this evaluator.
DELTA = 0.03                 # meaningfulness bar: a contrast counts only if its point lift ≥ this
CONTROL_AUROC_MAX = 0.55     # negative controls must collapse a learned score to ≤ this AUROC
SELECTED_ECE_MAX = 0.05      # Arm A: the calibrated trust on the ACTED-ON output must stay ≤ this
N_BOOT = 1000
N_SPLITS = 5

# The 17 features that vary per locus within a fixed (ld_tier, tau2) regime:
# the 8 z-signal features, the residual-variance scale, the 3 DENTIST stats, the 4 block-structure
# features, and the LD condition number. The other 12 allowlist features encode the regime (the LD-
# structure moments, the two S-LDSC heritability proxies) or are degenerate on the headline grid.
WITHIN_REGIME_FEATURES = sorted({
    "lead_z", "second_z", "z_gap", "lead_neglog10p", "n_gws", "lambda_gc_local",
    "z_abs_skew", "z_abs_kurt", "resid_var_scale",
    "r_dentist_s_max", "n_dentist_outliers", "frac_dentist_outliers",
    "locus_span_bp", "snp_density_per_mb", "frac_maf_lt_0_01", "n_variants",
    "ld_condition_number",
})
assert WITHIN_REGIME_FEATURES and set(WITHIN_REGIME_FEATURES) <= set(ALLOWLIST)
assert len(WITHIN_REGIME_FEATURES) == 17

# LightGBM params for the pre-run arms (mirror the concord-trust base learner; depth-bounded leaves).
_LGB_PARAMS = dict(objective="binary", n_estimators=200, num_leaves=15, learning_rate=0.03,
                   min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                   random_state=SEED, n_jobs=1, verbosity=-1, deterministic=True, force_row_wise=True)


def benjamini_hochberg(pvals, q: float = 0.05):
    """Standard BH: boolean reject list at FDR ``q`` (NaN p-values never reject)."""
    idx = [i for i, p in enumerate(pvals) if p == p]
    m = len(idx)
    reject = [False] * len(pvals)
    if m == 0:
        return reject
    order = sorted(idx, key=lambda i: pvals[i])
    thresh_k = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= q * rank / m:
            thresh_k = rank
    for rank, i in enumerate(order, start=1):
        if rank <= thresh_k:
            reject[i] = True
    return reject


def _auroc(score, y) -> float | None:
    y = np.asarray(y, int)
    return float(roc_auc_score(y, np.asarray(score, float))) if len(np.unique(y)) == 2 else None


def _paired_mean_bootstrap(hit_a, hit_b, ld_id, *, n_boot=N_BOOT, seed=SEED):
    """Locus-clustered bootstrap of mean(a) − mean(b) over a PAIRED per-instance contrast.

    ``hit_a``/``hit_b`` are per-instance values (e.g. selected-y under two policies), ``ld_id`` the
    instance's locus. Resamples loci with replacement, pools the instances of the picked loci, and
    recomputes the difference of means. Returns ``(point, lo, hi, p)`` with a two-tailed bootstrap p.
    """
    hit_a = np.asarray(hit_a, float); hit_b = np.asarray(hit_b, float)
    ld_id = np.asarray(ld_id)
    uniq = np.unique(ld_id)
    by = {g: np.flatnonzero(ld_id == g) for g in uniq}
    point = float(hit_a.mean() - hit_b.mean())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([by[g] for g in pick])
        boots.append(hit_a[idx].mean() - hit_b[idx].mean())
    boots = np.asarray(boots)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    p = float(min(1.0, 2.0 * min(np.mean(boots <= 0), np.mean(boots >= 0))))
    return point, lo, hi, p


def _paired_auroc_bootstrap(y, score_a, score_b, ld_id, *, n_boot=N_BOOT, seed=SEED):
    """Locus-clustered bootstrap of AUROC(a) − AUROC(b) on the SAME rows. Returns (point, lo, hi, p)."""
    y = np.asarray(y, int); score_a = np.asarray(score_a, float); score_b = np.asarray(score_b, float)
    ld_id = np.asarray(ld_id)
    uniq = np.unique(ld_id)
    by = {g: np.flatnonzero(ld_id == g) for g in uniq}

    def auroc(idx):
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            return None
        return roc_auc_score(yy, score_a[idx]) - roc_auc_score(yy, score_b[idx])

    point = auroc(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([by[g] for g in pick])
        d = auroc(idx)
        if d is not None:
            boots.append(d)
    boots = np.asarray(boots)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    p = float(min(1.0, 2.0 * min(np.mean(boots <= 0), np.mean(boots >= 0))))
    return (float(point) if point is not None else None), lo, hi, p


def _pick_per_instance(inst_code: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Row index of the max-``score`` row within each instance. Returns one row index per instance,
    ordered by the instance code. Deterministic (ties resolved by stable sort → last in row order)."""
    order = np.lexsort((np.arange(inst_code.size), score, inst_code))  # by inst, then score, then idx
    inst_sorted = inst_code[order]
    last = np.ones(inst_sorted.size, bool)
    last[:-1] = inst_sorted[1:] != inst_sorted[:-1]
    return order[last]


def _ranking_scores(method_arr, key_arr, y):
    """Score each row by the causal-rate RANK of its method within its key group (regime or global).

    Used by the fixed-policy baselines: B1 ranks methods globally, B4 ranks them per regime. The
    per-instance pick then selects the highest-ranked method PRESENT in that instance (graceful
    fallback when a regime's best method is absent), keeping every policy defined on the same
    instance set so the contrasts stay paired.
    """
    method_arr = np.asarray(method_arr); key_arr = np.asarray(key_arr); y = np.asarray(y, float)
    score = np.zeros(method_arr.size, float)
    for key in np.unique(key_arr):
        km = key_arr == key
        rates = {m: y[km & (method_arr == m)].mean() for m in np.unique(method_arr[km])}
        # rank value: higher causal rate → higher score (the method's standing in this key group)
        for m, r in rates.items():
            score[km & (method_arr == m)] = r
    return score


def _oof_proba(X, y, groups, *, n_splits=N_SPLITS, seed=SEED, max_depth=None) -> np.ndarray:
    """Pooled OOF P(y=1) under chromosome-disjoint folds (reusing ``make_folds``)."""
    folds = make_folds(np.asarray(groups), n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        if max_depth is not None:
            clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed).fit(X[tr], y[tr])
        else:
            clf = LGBMClassifier(**{**_LGB_PARAMS, "random_state": seed}).fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def _regime_base_rate(key_arr, y) -> np.ndarray:
    """Constant-per-key predictor: each row gets its key group's mean ``y`` (the regime base rate)."""
    key_arr = np.asarray(key_arr); y = np.asarray(y, float)
    pred = np.zeros(key_arr.size, float)
    for key in np.unique(key_arr):
        m = key_arr == key
        pred[m] = y[m].mean()
    return pred


def _arm_a_arbitration(df: pl.DataFrame, *, n_splits=N_SPLITS, n_boot=N_BOOT, seed=SEED) -> dict:
    methods = sorted(df["method"].unique().to_list())
    X, y, _cols, method_arr = build_design(df, methods=methods)
    groups = df["chrom"].to_numpy().astype(int)
    ld_id = df["ld_id"].to_numpy().astype(str)
    top_pip = df["top_pip"].to_numpy().astype(float)
    regime = np.array([f"{t}|{f:g}" for t, f in
                       zip(df["ld_tier"].to_numpy().astype(str), df["tau2_factor"].to_numpy())])
    inst_str = np.array([f"{c}|{r}" for c, r in
                         zip(df["cell_hash"].to_numpy().astype(str), df["rep"].to_numpy())])
    _, inst_code = np.unique(inst_str, return_inverse=True)

    oof_trust, _covered, _folds = run_oof_trust(X, y, groups, n_splits=n_splits, seed=seed)

    base_rate = float(y.mean())

    # policies (each returns chosen row index per instance, on the SAME instance set)
    chosen_trust = _pick_per_instance(inst_code, oof_trust)
    chosen_b0 = _pick_per_instance(inst_code, y.astype(float))                  # oracle (max y)
    chosen_b1 = _pick_per_instance(inst_code, _ranking_scores(method_arr, np.zeros_like(regime), y))
    chosen_b2 = _pick_per_instance(inst_code, top_pip)                          # argmax raw top-PIP
    chosen_b4 = _pick_per_instance(inst_code, _ranking_scores(method_arr, regime, y))
    chosen_b5 = _pick_per_instance(inst_code, np.random.default_rng(seed).random(y.size))

    inst_ld = ld_id[chosen_trust]                          # locus per instance (same across policies)
    sel = {
        "argmax_trust": y[chosen_trust], "B0_oracle": y[chosen_b0], "B1_best_fixed": y[chosen_b1],
        "B2_argmax_raw_pip": y[chosen_b2], "B4_regime_fixed": y[chosen_b4], "B5_random": y[chosen_b5],
    }
    precision = {k: float(v.mean()) for k, v in sel.items()}
    precision["base_rate"] = base_rate

    # decisive contrast vs B4, and the weak contrast vs max(B1, B2)
    pt4, lo4, hi4, p4 = _paired_mean_bootstrap(sel["argmax_trust"], sel["B4_regime_fixed"],
                                               inst_ld, n_boot=n_boot, seed=seed)
    weak_ref = sel["B1_best_fixed"] if precision["B1_best_fixed"] >= precision["B2_argmax_raw_pip"] \
        else sel["B2_argmax_raw_pip"]
    ptw, low, hiw, pw = _paired_mean_bootstrap(sel["argmax_trust"], weak_ref,
                                               inst_ld, n_boot=n_boot, seed=seed)

    sel_trust = oof_trust[chosen_trust]
    sel_ece = ece(sel_trust, sel["argmax_trust"])

    # risk–coverage curve over the abstention threshold τ (on the per-instance max trust)
    max_trust = oof_trust[chosen_trust]
    rc = []
    for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tau = float(np.quantile(max_trust, q))
        keep = max_trust >= tau
        rc.append({"tau": tau, "coverage": float(keep.mean()),
                   "precision_on_covered": float(sel["argmax_trust"][keep].mean()) if keep.any() else None})

    # decision-curve net benefit at a few act-thresholds pt
    dca = []
    N = sel["argmax_trust"].size
    for pt in (0.3, 0.5, 0.7, 0.9):
        act = sel_trust >= pt
        tp = float(((sel["argmax_trust"] == 1) & act).sum())
        fp = float(((sel["argmax_trust"] == 0) & act).sum())
        dca.append({"pt": pt, "net_benefit": tp / N - fp / N * (pt / (1.0 - pt))})

    # Shuffled labels should remove the association between trust and recovery.
    rng = np.random.default_rng(seed)
    y_perm = y[rng.permutation(y.size)]
    oof_perm, _c, _f = run_oof_trust(X, y_perm, groups, n_splits=n_splits, seed=seed)
    ch_tr_perm = _pick_per_instance(inst_code, oof_perm)
    ch_b4_perm = _pick_per_instance(inst_code, _ranking_scores(method_arr, regime, y_perm))
    perm_contrast = float(y_perm[ch_tr_perm].mean() - y_perm[ch_b4_perm].mean())
    trust_auroc_perm = _auroc(oof_perm, y_perm)
    control_collapsed = bool(trust_auroc_perm is None or trust_auroc_perm <= CONTROL_AUROC_MAX)

    return {
        "unit": "instance (cell_hash, rep)", "n_instances": int(np.unique(inst_code).size),
        "n_loci": int(np.unique(inst_ld).size), "methods": methods,
        "precision": precision,
        "contrast_vs_B4_regime": {"point": pt4, "ci95": [lo4, hi4], "boot_p": p4,
                                  "passes_delta": pt4 >= DELTA, "ci_excludes_0": lo4 > 0},
        "contrast_vs_weak": {"point": ptw, "ci95": [low, hiw], "boot_p": pw,
                             "passes_delta": ptw >= DELTA, "ci_excludes_0": low > 0,
                             "weak_baseline": "B1_best_fixed" if weak_ref is sel["B1_best_fixed"] else "B2_argmax_raw_pip"},
        "selected_output_ece": sel_ece, "selected_ece_ok": sel_ece <= SELECTED_ECE_MAX,
        "risk_coverage": rc, "decision_curve": dca,
        "control_global_shuffle": {"trust_auroc_perm": trust_auroc_perm,
                                   "perm_contrast_vs_B4": perm_contrast, "collapsed": control_collapsed},
    }


def _arm_b_difficulty(df: pl.DataFrame, *, n_splits=N_SPLITS, n_boot=N_BOOT, seed=SEED) -> dict:
    # collapse to one row per instance: resolvable = ANY method's top-PIP causal; features are
    # method-invariant within an instance, so take the first row's 17 within-regime features.
    inst_str = (df["cell_hash"].cast(str) + "|" + df["rep"].cast(str))
    work = df.with_columns(inst_str.alias("_inst"))
    agg = (work.group_by("_inst")
           .agg([pl.col("y").max().alias("resolvable"),
                 pl.col("chrom").first(), pl.col("ld_id").first(),
                 pl.col("ld_tier").first(), pl.col("tau2_factor").first(),
                 *[pl.col(f).first() for f in WITHIN_REGIME_FEATURES]])
           .sort("_inst"))
    y = agg["resolvable"].to_numpy().astype(int)
    groups = agg["chrom"].to_numpy().astype(int)
    ld_id = agg["ld_id"].to_numpy().astype(str)
    regime = np.array([f"{t}|{f:g}" for t, f in
                       zip(agg["ld_tier"].to_numpy().astype(str), agg["tau2_factor"].to_numpy())])
    X = agg.select(WITHIN_REGIME_FEATURES).to_numpy().astype(float)

    oof = _oof_proba(X, y, groups, n_splits=n_splits, seed=seed)
    oof_tree = _oof_proba(X, y, groups, n_splits=n_splits, seed=seed, max_depth=4)
    regime_pred = _regime_base_rate(regime, y)

    auroc_model = _auroc(oof, y); auroc_tree = _auroc(oof_tree, y)
    auroc_regime = _auroc(regime_pred, y)
    pt, lo, hi, p = _paired_auroc_bootstrap(y, oof, regime_pred, ld_id, n_boot=n_boot, seed=seed)

    # control: shuffle labels globally ⇒ OOF AUROC must collapse to ≤ 0.55
    rng = np.random.default_rng(seed)
    y_perm = y[rng.permutation(y.size)]
    auroc_perm = _auroc(_oof_proba(X, y_perm, groups, n_splits=n_splits, seed=seed), y_perm)

    return {
        "unit": "instance (cell_hash, rep)", "n_instances": int(y.size), "n_loci": int(np.unique(ld_id).size),
        "base_rate_resolvable": float(y.mean()), "features": WITHIN_REGIME_FEATURES,
        "auroc_model": auroc_model, "auroc_tree_depth4": auroc_tree, "auroc_regime_base_rate": auroc_regime,
        "ece_model": ece(oof, y),
        "contrast_vs_regime": {"point": pt, "ci95": [lo, hi], "boot_p": p,
                               "passes_delta": (pt is not None and pt >= DELTA),
                               "ci_excludes_0": lo > 0},
        "control_global_shuffle": {"auroc_perm": auroc_perm,
                                   "collapsed": bool(auroc_perm is None or auroc_perm <= CONTROL_AUROC_MAX)},
    }


def _arm_c_guard(df: pl.DataFrame, *, n_splits=N_SPLITS, n_boot=N_BOOT, seed=SEED) -> dict:
    methods = sorted(df["method"].unique().to_list())
    feats = model_features()                                    # 29 allowlist features, no top_pip
    method_arr = df["method"].to_numpy().astype(str)
    for m in methods:
        assert set(features_for_method(m)) <= set(feats)
    Xf = df.select(feats).to_numpy().astype(float)
    onehot = np.column_stack([(method_arr == m).astype(float) for m in methods])
    X = np.hstack([Xf, onehot])                                 # NO top_pip (pre-run guard)
    y = df["y"].to_numpy().astype(int)
    groups = df["chrom"].to_numpy().astype(int)
    ld_id = df["ld_id"].to_numpy().astype(str)
    regime = np.array([f"{t}|{f:g}" for t, f in
                       zip(df["ld_tier"].to_numpy().astype(str), df["tau2_factor"].to_numpy())])
    method_regime = np.array([f"{m}@{r}" for m, r in zip(method_arr, regime)])  # per (method × regime)

    oof = _oof_proba(X, y, groups, n_splits=n_splits, seed=seed)
    regime_pred = _regime_base_rate(method_regime, y)          # per-(method × regime) reliability rate

    auroc_model = _auroc(oof, y); auroc_regime = _auroc(regime_pred, y)
    pt, lo, hi, p = _paired_auroc_bootstrap(y, oof, regime_pred, ld_id, n_boot=n_boot, seed=seed)

    per_method = {}
    for m in methods:
        mm = method_arr == m
        per_method[m] = {"n": int(mm.sum()), "base_rate": float(y[mm].mean()),
                         "auroc_model": _auroc(oof[mm], y[mm])}

    rng = np.random.default_rng(seed)
    y_perm = y[rng.permutation(y.size)]
    auroc_perm = _auroc(_oof_proba(X, y_perm, groups, n_splits=n_splits, seed=seed), y_perm)

    return {
        "unit": "row (method, instance)", "n_rows": int(y.size), "n_loci": int(np.unique(ld_id).size),
        "base_rate_reliable": float(y.mean()), "n_inputs": int(X.shape[1]), "top_pip_excluded": True,
        "auroc_model": auroc_model, "auroc_regime_base_rate": auroc_regime, "ece_model": ece(oof, y),
        "per_method": per_method,
        "contrast_vs_regime": {"point": pt, "ci95": [lo, hi], "boot_p": p,
                               "passes_delta": (pt is not None and pt >= DELTA),
                               "ci_excludes_0": lo > 0},
        "control_global_shuffle": {"auroc_perm": auroc_perm,
                                   "collapsed": bool(auroc_perm is None or auroc_perm <= CONTROL_AUROC_MAX)},
    }


def _verdict_arm_a(a: dict, regime_reject: bool) -> str:
    c4 = a["contrast_vs_B4_regime"]; cw = a["contrast_vs_weak"]
    ctrl = a["control_global_shuffle"]["collapsed"]; ece_ok = a["selected_ece_ok"]
    if c4["passes_delta"] and c4["ci_excludes_0"] and regime_reject and ctrl and ece_ok:
        return "PASS"
    if cw["passes_delta"] and cw["ci_excludes_0"] and ctrl:
        return "PARTIAL"
    return "FAIL"


def _verdict_pre_run(arm: dict, regime_reject: bool) -> str:
    c = arm["contrast_vs_regime"]; ctrl = arm["control_global_shuffle"]["collapsed"]
    beats_chance = (arm["auroc_model"] is not None and arm["auroc_model"] - 0.5 >= DELTA)
    if c["passes_delta"] and c["ci_excludes_0"] and regime_reject and ctrl:
        return "PASS"
    if beats_chance and ctrl:
        return "PARTIAL"
    return "FAIL"


def evaluate(table_path: Path, *, n_splits=N_SPLITS, n_boot=N_BOOT, seed=SEED) -> dict:
    df = pl.read_parquet(table_path)
    arm_a = _arm_a_arbitration(df, n_splits=n_splits, n_boot=n_boot, seed=seed)
    arm_b = _arm_b_difficulty(df, n_splits=n_splits, n_boot=n_boot, seed=seed)
    arm_c = _arm_c_guard(df, n_splits=n_splits, n_boot=n_boot, seed=seed)

    # BH across the three regime contrasts (the primary analysis family)
    pvals = [arm_a["contrast_vs_B4_regime"]["boot_p"], arm_b["contrast_vs_regime"]["boot_p"],
             arm_c["contrast_vs_regime"]["boot_p"]]
    reject = benjamini_hochberg(pvals, q=0.05)

    verdicts = {
        "arm_a_arbitration": _verdict_arm_a(arm_a, reject[0]),
        "arm_b_difficulty": _verdict_pre_run(arm_b, reject[1]),
        "arm_c_guard": _verdict_pre_run(arm_c, reject[2]),
    }
    central = [k for k, v in verdicts.items() if v == "PASS"]
    return {
        "audit": "M3.1_target_viability", "seed": seed,
        "analysis_thresholds": {"delta": DELTA, "control_auroc_max": CONTROL_AUROC_MAX,
                              "selected_ece_max": SELECTED_ECE_MAX, "n_boot": n_boot, "n_splits": n_splits},
        "data": {"n_rows": int(df.height), "methods": sorted(df["method"].unique().to_list()),
                 "base_rate": float(df["y"].mean())},
        "bh_regime_contrasts": {"pvals": pvals, "reject": reject, "q": 0.05},
        "verdicts": verdicts,
        "central_targets": central,
        "interpretation": _interpretation(verdicts),
        "arm_a_arbitration": arm_a, "arm_b_difficulty": arm_b, "arm_c_guard": arm_c,
    }


def _interpretation(verdicts: dict) -> str:
    a, b, c = verdicts["arm_a_arbitration"], verdicts["arm_b_difficulty"], verdicts["arm_c_guard"]
    if a == "PASS":
        return "Arbitration exceeded the regime baseline."
    if b == "PASS" or c == "PASS":
        return "A pre-run predictor exceeded the regime baseline. Arbitration did not."
    return "None of the three targets met the comparison criteria."


def main() -> int:
    ap = argparse.ArgumentParser(description="M3.1 target-viability audit (read-only).")
    ap.add_argument("--table", default="data/derived/trust_table.parquet")
    ap.add_argument("--out", default="results/studies/M3.1_target_audit/target_audit_results.json")
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    res = evaluate(Path(args.table), n_splits=args.n_splits, n_boot=args.n_boot)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"M3.1 target audit → verdicts: {res['verdicts']}")
    print(f"  central targets: {res['central_targets'] or '(none)'}")
    a = res["arm_a_arbitration"]
    print(f"  Arm A precision argmax-trust {a['precision']['argmax_trust']:.4f} vs B4 "
          f"{a['precision']['B4_regime_fixed']:.4f} (Δ={a['contrast_vs_B4_regime']['point']:+.4f}, "
          f"p={a['contrast_vs_B4_regime']['boot_p']:.3f}); selected ECE {a['selected_output_ece']:.4f}")
    print(f"  Arm B AUROC model {res['arm_b_difficulty']['auroc_model']:.4f} vs regime "
          f"{res['arm_b_difficulty']['auroc_regime_base_rate']:.4f}")
    print(f"  Arm C AUROC model {res['arm_c_guard']['auroc_model']:.4f} vs regime "
          f"{res['arm_c_guard']['auroc_regime_base_rate']:.4f}")
    print(f"  → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
