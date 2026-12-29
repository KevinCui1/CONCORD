"""Evaluate method selection against heuristics and permutation controls."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

from concord.harness.gates import load_gate_config
from concord.selector.concord_pick import (
    LightGBMPolicy, default_policies, load_dataset, make_folds, permute_within_cells, run_oof,
)

ABSTAIN = "abstain"
SEED = 20260604


def _bound_after(rule: str, op: str) -> float:
    m = re.search(re.escape(op) + r"\s*([0-9]*\.?[0-9]+)", str(rule))
    return float(m.group(1))


def g3_thresholds(cfg: dict | None = None) -> dict:
    cfg = cfg or load_gate_config()
    g3 = cfg["gates"]["G3"]["criteria"]
    su = cfg["selector_utility"]["label_stability_check"]
    return {
        "lift_auroc_min": _bound_after(g3["selector_lift_auroc"]["rule"], ">="),          # 0.05
        "permutation_auroc_max": _bound_after(g3["permutation_control_auroc"]["rule"], "<="),  # 0.55
        "agreement_rate_min": _bound_after(g3["cross_utility_label_agreement_rate"]["rule"], ">="),  # 0.70
        "kappa_downgrade_min": _bound_after(su["kappa_downgrade_rule"]["rule"], ">="),     # 0.61
    }


def macro_ovr_auroc(y, proba, classes, *, idx=None):
    """Macro one-vs-rest AUROC over classes present (both pos & neg) in the (sub)set ``idx``."""
    y = np.asarray(y)
    if idx is not None:
        y, proba = y[idx], proba[idx]
    per = {}
    for j, c in enumerate(classes):
        yb = (y == c).astype(int)
        if 0 < yb.sum() < yb.size:
            per[c] = float(roc_auc_score(yb, proba[:, j]))
    macro = float(np.mean(list(per.values()))) if per else float("nan")
    return macro, per


def decision_quality(y_pred, cell_hashes, metrics_map):
    """Realized recovery utility of following ``y_pred`` (abstain-aware), averaged over instances.

    u(rec) = power(rec) if rec is a method meeting both constraints; -fdp(rec) if it recommends a
    method that does NOT meet them (false confidence penalty); 0 if it abstains. Oracle u* = best
    qualifying power (0 if none qualifies, i.e. abstaining is oracle-correct). Returns mean u, mean
    oracle u*, and mean (u* - u) regret.
    """
    us, ustars = [], []
    for rec, h in zip(y_pred, cell_hashes):
        met = metrics_map[h]
        quals = {m: d for m, d in met.items() if d["fdp"] <= 0.05 and d["coverage"] >= 0.90}
        ustar = max([d["power"] for d in quals.values()], default=0.0)
        if rec == ABSTAIN:
            u = 0.0
        elif rec in quals:
            u = met[rec]["power"]
        else:
            u = -met[rec]["fdp"]
        us.append(u); ustars.append(ustar)
    return {"mean_utility": float(np.mean(us)), "oracle_utility": float(np.mean(ustars)),
            "mean_regret": float(np.mean(np.array(ustars) - np.array(us)))}


def _locus_bootstrap_lift(y, proba_a, proba_b, classes, ld_id, *, n_boot=1000, seed=SEED):
    """Locus-clustered bootstrap of macro-AUROC(a) - macro-AUROC(b); returns (point, lo, hi, p)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(ld_id)
    by = {g: np.flatnonzero(ld_id == g) for g in uniq}
    pa, _ = macro_ovr_auroc(y, proba_a, classes)
    pb, _ = macro_ovr_auroc(y, proba_b, classes)
    point = pa - pb
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([by[g] for g in pick])
        a, _ = macro_ovr_auroc(y, proba_a, classes, idx=idx)
        b, _ = macro_ovr_auroc(y, proba_b, classes, idx=idx)
        if a == a and b == b:
            boots.append(a - b)
    boots = np.array(boots)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    p = float(min(1.0, 2.0 * min(np.mean(boots <= 0), np.mean(boots >= 0))))
    return point, lo, hi, p


def evaluate(features_path, labels_path, *, n_splits=5, n_boot=1000) -> dict:
    cfg = load_gate_config()
    thr = g3_thresholds(cfg)
    df, X, y, classes, feature_names, meta = load_dataset(features_path, labels_path)
    ld_id, chrom = meta["ld_id"], meta["chrom"]

    # per-instance method metrics for decision-quality (from labels.parquet, aligned by cell_hash)
    labs = pl.read_parquet(labels_path)
    methods = sorted({c.split("__")[0] for c in labs.columns if "__" in c})
    metrics_map = {}
    for row in labs.iter_rows(named=True):
        metrics_map[row["cell_hash"]] = {
            m: {"power": row.get(f"{m}__power") or 0.0,
                "fdp": row.get(f"{m}__fdp") if row.get(f"{m}__fdp") is not None else 0.0,
                "coverage": row.get(f"{m}__coverage") or 0.0} for m in methods}
    cell_hashes = df["cell_hash"].to_numpy().astype(str)

    # Pooled chromosome-disjoint predictions for the selector and baselines.
    policies = default_policies(classes, feature_names)
    oof, _folds = run_oof(policies, X, y, classes, feature_names, chrom, n_splits=n_splits)

    auroc = {name: macro_ovr_auroc(y, oof[name], classes)[0] for name in policies}
    auroc_perclass = {name: macro_ovr_auroc(y, oof[name], classes)[1] for name in policies}
    baselines = [n for n in policies if n != "concord_pick"]
    best_base = max(baselines, key=lambda n: (auroc[n] if auroc[n] == auroc[n] else -1))
    lift_point, lift_lo, lift_hi, lift_p = _locus_bootstrap_lift(
        y, oof["concord_pick"], oof[best_base], classes, ld_id, n_boot=n_boot)

    # Within-cell label permutation is the selector's negative control.
    y_perm = permute_within_cells(y, meta["ld_tier"], meta["tau2_factor"], seed=SEED)
    perm_oof, _ = run_oof({"concord_pick": policies["concord_pick"]}, X, y_perm, classes,
                          feature_names, chrom, n_splits=n_splits)
    perm_auroc = macro_ovr_auroc(y_perm, perm_oof["concord_pick"], classes)[0]

    # Within-cell shuffling preserves base rates. A global shuffle also breaks the cell association.
    rng = np.random.default_rng(SEED)
    y_glob = y.copy(); rng.shuffle(y_glob)
    glob_oof, _ = run_oof({"concord_pick": policies["concord_pick"]}, X, y_glob, classes,
                          feature_names, chrom, n_splits=n_splits)
    global_shuffle_auroc = macro_ovr_auroc(y_glob, glob_oof["concord_pick"], classes)[0]

    cell_key = np.array([f"{t}|{f:g}" for t, f in zip(meta["ld_tier"], meta["tau2_factor"])])
    P_base = np.zeros((len(y), len(classes)))
    for cell in np.unique(cell_key):
        m = cell_key == cell
        for j, c in enumerate(classes):
            P_base[m, j] = (y[m] == c).mean()
    cell_base_rate_auroc = macro_ovr_auroc(y, P_base, classes)[0]

    folds_chk = make_folds(chrom, n_splits=n_splits)
    ld_disjoint = not any(set(ld_id[tr]) & set(ld_id[te]) for tr, te in folds_chk)
    chrom_disjoint = not any(set(chrom[tr]) & set(chrom[te]) for tr, te in folds_chk)

    lab, lab_cov, lab_fdp = y, meta["label_cov"], meta["label_fdp"]
    agree_all = float(np.mean((lab == lab_cov) & (lab == lab_fdp)))
    kappa_cov = float(cohen_kappa_score(lab, lab_cov))
    kappa_fdp = float(cohen_kappa_score(lab, lab_fdp))
    nonabs = lab != ABSTAIN
    pareto_consistency = float(np.mean(meta["primary_in_pareto"][nonabs])) if nonabs.any() else float("nan")

    # Abstain-aware decision quality is secondary when labels are stable.
    dq = {}
    for name in policies:
        pred = np.array([classes[i] for i in np.nanargmax(oof[name], axis=1)])
        d = decision_quality(pred, cell_hashes, metrics_map)
        d["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
        dq[name] = d
    best_base_dq = max(baselines, key=lambda n: dq[n]["mean_utility"])
    dq_lift = dq["concord_pick"]["mean_utility"] - dq[best_base_dq]["mean_utility"]

    # The selector must not collapse to a single constant label.
    cp_pred = np.array([classes[i] for i in np.nanargmax(oof["concord_pick"], axis=1)])
    _vals, _cnts = np.unique(cp_pred, return_counts=True)
    max_label_share = float(_cnts.max() / _cnts.sum())
    cfp_non_collapse = bool(len(_vals) > 1 and max_label_share < 0.95)

    # Leave-one-stress-regime-out is reported as a generalization probe.
    losro = {}
    for factor in ("ld_tier", "tau2_factor"):
        vals = np.unique(meta[factor])
        for v in vals:
            test = meta[factor] == v
            if test.all() or (~test).any() is False or test.sum() < 5:
                continue
            pol = LightGBMPolicy(classes, feature_names).fit(X[~test], y[~test])
            proba = pol.predict_proba(X[test])
            losro[f"{factor}={v}"] = macro_ovr_auroc(y[test], proba, classes)[0]

    stability_ok = agree_all >= thr["agreement_rate_min"]
    lift_ok = lift_point >= thr["lift_auroc_min"]
    perm_ok = perm_auroc <= thr["permutation_auroc_max"]
    # Treat the implementation checks as passed when the global shuffle collapses and folds are disjoint.
    # is the within-cell non-collapse a base-rate artifact rather than a bug.
    leakage_checks_passed = (global_shuffle_auroc <= 0.55) and ld_disjoint and chrom_disjoint
    verdict = "PASS" if (lift_ok and perm_ok and stability_ok) else "FAIL"
    # When labels are unstable, the recorded rule moves the headline to abstain-aware decision-quality;
    # record whether THAT path would have rescued the selector (it requires a positive utility lift).
    downgrade_decision_quality_positive = dq_lift > 0

    return {
        "verdict": verdict,
        "thresholds_verbatim": thr,
        "label_space": sorted(classes),
        "n_instances": int(len(y)),
        "n_loci": int(np.unique(ld_id).size),
        "label_distribution": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "cv": {"scheme": "chromosome-disjoint GroupKFold", "n_splits": int(min(n_splits, np.unique(chrom).size))},
        "auroc_macro_ovr": {k: (None if v != v else v) for k, v in auroc.items()},
        "auroc_per_class": {k: {c: round(a, 4) for c, a in d.items()} for k, d in auroc_perclass.items()},
        "best_baseline": best_base,
        "selector_lift": {"point": lift_point, "ci95": [lift_lo, lift_hi], "boot_p": lift_p,
                          "passes_0_05": bool(lift_ok), "ci_excludes_0": bool(lift_lo > 0)},
        "permutation_control": {
            "within_cell_auroc": perm_auroc, "passes_le_0_55": bool(perm_ok),
            "interpretation": (
                "Within-cell shuffling preserves cell-specific base rates, so AUROC can exceed 0.5."),
            "concord_pick_auroc": auroc["concord_pick"],
            "cell_base_rate_auroc": cell_base_rate_auroc,
            "per_locus_skill_beyond_cell": auroc["concord_pick"] - perm_auroc},
        "implementation_leak_check": {
            "global_shuffle_auroc": global_shuffle_auroc, "expect_approx_0_5": True,
            "checks_passed": bool(leakage_checks_passed), "folds_ld_block_disjoint": bool(ld_disjoint),
            "folds_chromosome_disjoint": bool(chrom_disjoint)},
        "label_stability": {
            "cross_utility_agreement_rate": agree_all, "passes_ge_0_70": bool(stability_ok),
            "kappa_vs_coverage_constrained": kappa_cov, "kappa_vs_fdp_constrained": kappa_fdp,
            "kappa_min": min(kappa_cov, kappa_fdp),
            "kappa_downgrade_ge_0_61": bool(min(kappa_cov, kappa_fdp) >= thr["kappa_downgrade_min"]),
            "pareto_consistency_nonabstain": pareto_consistency},
        "decision_quality_secondary": {
            "best_baseline_by_utility": best_base_dq, "concord_pick_minus_best_lift": dq_lift,
            "downgrade_path_rescues_selector": bool(downgrade_decision_quality_positive),
            "per_policy": dq},
        "cfp_non_collapse": {"ok": cfp_non_collapse, "max_label_share": max_label_share,
                             "predicted_labels": _vals.tolist()},
        "losro_auroc": losro,
        "gate_decision": {
            "lift_ge_0_05": bool(lift_ok), "permutation_le_0_55": bool(perm_ok),
            "label_agreement_ge_0_70": bool(stability_ok),
            "implementation_leakage_checks_passed": bool(leakage_checks_passed),
            "summary": (
                "PASS" if verdict == "PASS" else
                f"FAIL (AUROC gain {lift_point:.3f}, label agreement {agree_all:.2f}).")},
        "notes": (
            "G3 validates a 3-method (+abstain) selector only (gate_config G3.scope_note); the "
            "8-method claim depends solely on G3b. Primary metric = macro-OvR AUROC per recorded "
            "gate_config; decision-quality is secondary unless the label-stability trigger fires."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/derived/features.parquet")
    ap.add_argument("--labels", default="data/derived/labels.parquet")
    ap.add_argument("--out", default="results/studies/M3.0_diagnostics_selector/g3_results.json")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    res = evaluate(args.features, args.labels, n_splits=args.n_splits, n_boot=args.n_boot)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"G3 verdict: {res['verdict']}")
    print(f"  concord_pick AUROC={res['auroc_macro_ovr']['concord_pick']:.4f} "
          f"best baseline={res['best_baseline']} ({res['auroc_macro_ovr'][res['best_baseline']]:.4f})")
    print(f"  lift={res['selector_lift']['point']:.4f} CI{res['selector_lift']['ci95']} "
          f"(>=0.05? {res['selector_lift']['passes_0_05']})")
    print(f"  within-cell permutation AUROC={res['permutation_control']['within_cell_auroc']:.4f} "
          f"(<=0.55? {res['permutation_control']['passes_le_0_55']})")
    print(f"  global-shuffle AUROC={res['implementation_leak_check']['global_shuffle_auroc']:.4f} "
          f"(checks passed? {res['implementation_leak_check']['checks_passed']}) | "
          f"cell-base-rate AUROC={res['permutation_control']['cell_base_rate_auroc']:.4f}")
    print(f"  label agreement={res['label_stability']['cross_utility_agreement_rate']:.3f} "
          f"(>=0.70? {res['label_stability']['passes_ge_0_70']})")
    print(f"  decision: {res['gate_decision']['summary']}")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
