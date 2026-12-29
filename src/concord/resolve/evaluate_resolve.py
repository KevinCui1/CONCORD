"""Compare resolvability with individual diagnostics and a shallow decision tree across chromosome folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from concord.audit.evaluate_targets import (
    CONTROL_AUROC_MAX,
    DELTA,
    SEED,
    SELECTED_ECE_MAX,
    WITHIN_REGIME_FEATURES,
    _auroc,
    _oof_proba,
    _paired_auroc_bootstrap,
    _regime_base_rate,
)
from concord.audit.survivorship import complete_case_subset, survivorship_summary
from concord.audit.frozen_split import development_table
from concord.audit.uncertainty import coverage_ece_uncertainty
from concord.resolve.baselines import build_resolve_baselines, single_feature_names
from concord.resolve.concord_resolve import ConcordResolve, _instance_key, build_resolve_design
from concord.selector.concord_pick import make_folds
from concord.trust.concord_trust import CONFORMAL_ALPHAS
from concord.trust.evaluate_g4 import brier_decomposition, ece, mce, reliability_curve

N_BOOT = 1000
N_SPLITS = 5
CONFORMAL_80_MIN = 0.78           # criterion in results/studies/M1.0_scaffold/gate_config.yaml

# Audited Arm-B value from results/studies/M3.1_target_audit/target_audit_results.json.
AUDITED_ARM_B_AUROC = 0.8683563695155737       # arm_b_difficulty.auroc_model (instance level)
AUDITED_TREE_AUROC = 0.8563120784896631        # arm_b_difficulty.auroc_tree_depth4
RECON_TOL = 1e-6                                # same seed/data/code path ⇒ exact up to float noise


def _instance_regime(df: pl.DataFrame) -> np.ndarray:
    """Per-instance regime ``ld_tier|tau2`` aligned to ``build_resolve_design`` row order (sort _inst)."""
    work = df.with_columns(_instance_key(df).alias("_inst"))
    agg = (work.group_by("_inst")
           .agg([pl.col("ld_tier").first(), pl.col("tau2_factor").first()])
           .sort("_inst"))
    return np.array([f"{t}|{f:g}" for t, f in
                     zip(agg["ld_tier"].to_numpy().astype(str), agg["tau2_factor"].to_numpy())])


def run_oof_resolve(X, y, groups, *, n_splits=N_SPLITS, seed=SEED, return_sets=False):
    """Pooled OOF calibrated prob + per-α conformal coverage from ``ConcordResolve`` (chrom-disjoint).

    With ``return_sets=True`` also returns per-α LAC set membership (contains0/contains1); the return is
    then ``(oof, covered, sets)``.
    """
    folds = make_folds(np.asarray(groups), n_splits=n_splits)
    n = len(y)
    oof = np.full(n, np.nan)
    covered = {a: np.full(n, np.nan) for a in CONFORMAL_ALPHAS}
    sets = {a: {"c0": np.full(n, np.nan), "c1": np.full(n, np.nan)} for a in CONFORMAL_ALPHAS}
    for tr, te in folds:
        model = ConcordResolve(seed=seed).fit(X[tr], y[tr], groups=np.asarray(groups)[tr])
        oof[te] = model.predict_proba(X[te])
        for a in CONFORMAL_ALPHAS:
            if return_sets:
                c0, c1 = model.conformal_sets(X[te], a)
                sets[a]["c0"][te], sets[a]["c1"][te] = c0, c1
                covered[a][te] = np.where(y[te] == 1, c1, c0)
            else:
                covered[a][te] = model.conformal_covered(X[te], y[te], a)
    if return_sets:
        return oof, covered, sets
    return oof, covered


def _calibration_block(prob, y) -> dict:
    return {"auroc": _auroc(prob, y), "ece": ece(prob, y), "mce": mce(prob, y),
            **brier_decomposition(prob, y), "reliability_curve": reliability_curve(prob, y)}


def _risk_coverage(score, y) -> list:
    """Selective precision vs coverage over abstention thresholds (quantiles of the resolvability score).

    Acting only on loci with ``score ≥ τ``: ``coverage`` = fraction acted on, ``precision_on_covered``
    = fraction of acted-on loci that are actually resolvable. The abstention deployment value.
    """
    score = np.asarray(score, float)
    y = np.asarray(y, int)
    rc = []
    for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tau = float(np.quantile(score, q))
        keep = score >= tau
        rc.append({"quantile": q, "tau": tau, "coverage": float(keep.mean()),
                   "precision_on_covered": float(y[keep].mean()) if keep.any() else None})
    return rc


def _contrast(y, score_a, score_b, ld_id, *, n_boot, seed) -> dict:
    """AUROC(a) minus AUROC(b) with a locus-clustered bootstrap CI and margin fields."""
    pt, lo, hi, p = _paired_auroc_bootstrap(y, score_a, score_b, ld_id, n_boot=n_boot, seed=seed)
    return {"point": pt, "ci95": [lo, hi], "boot_p": p,
            "passes_delta": (pt is not None and pt >= DELTA), "ci_excludes_0": lo > 0}


def _complete_case_resolve(df: pl.DataFrame, *, n_splits, n_boot, seed) -> dict:
    """Estimate resolvability on instances where all three methods succeeded."""
    sub = complete_case_subset(df)
    X, y, groups, ld_id = build_resolve_design(sub)
    oof_audit = _oof_proba(X, y, groups, n_splits=n_splits, seed=seed)
    oof_head, covered = run_oof_resolve(X, y, groups, n_splits=n_splits, seed=seed)
    base = build_resolve_baselines(X, list(WITHIN_REGIME_FEATURES), y, groups, n_splits=n_splits, seed=seed)
    singles = {n: _auroc(base[n], y) for n in single_feature_names()}
    best = max(singles, key=lambda k: (singles[k] if singles[k] is not None else -1.0))
    c_single = _contrast(y, oof_audit, base[best], ld_id, n_boot=n_boot, seed=seed)
    adds = bool(c_single["passes_delta"] and c_single["ci_excludes_0"])
    return {"population": "instances where all core methods completed (symmetric drop)",
            "n_instances": int(y.size), "base_rate_resolvable": float(y.mean()),
            "head_auroc": _auroc(oof_head, y), "head_ece": ece(oof_head, y),
            "conformal_80_coverage": float(np.nanmean(covered[0.20])),
            "best_single_diagnostic": best, "arm_b_vs_best_single": c_single,
            "novelty_verdict": "LEARNED_HEAD_ADDS_VALUE" if adds else "COLLAPSES_TO_SINGLE_DIAGNOSTIC"}


def evaluate(table_path: Path, *, n_splits=N_SPLITS, n_boot=N_BOOT, seed=SEED,
             check_audited: bool = True, split_manifest: Path | None = None) -> dict:
    if split_manifest is None:
        df = pl.read_parquet(table_path)
        scope = {"kind": "procedure_level_oof", "population": "supplied table",
                 "final_artifact_evaluation": False}
    else:
        df, frozen = development_table(table_path, split_manifest)
        scope = {"kind": "procedure_level_oof", "population": "frozen 160-locus development set",
                 "split_manifest_sha256": frozen["manifest_sha256"],
                 "final_artifact_evaluation": False, "sealed_final_loci_used": False}
        check_audited = False  # the historical full-200 anchor is inapplicable to the dev-only subset
    X, y, groups, ld_id = build_resolve_design(df)
    regime = _instance_regime(df)

    # Reconstruct the audited Arm-B score from the 17-feature design.
    oof_audit = _oof_proba(X, y, groups, n_splits=n_splits, seed=seed)
    auroc_audit = _auroc(oof_audit, y)
    recon = {"arm_b_auroc_recomputed": auroc_audit,
             "arm_b_auroc_audited": AUDITED_ARM_B_AUROC,
             "historical_full_200_arm_b_auroc": AUDITED_ARM_B_AUROC,
             "applicable": split_manifest is None,
             "matches": (bool(abs(auroc_audit - AUDITED_ARM_B_AUROC) <= RECON_TOL)
                         if split_manifest is None else None),
             "note": ("Historical anchor comparison applies only to the original full-200 procedure; "
                      "the dev-only procedure is freshly recomputed and is not an exact-artifact result.")}
    if check_audited and not recon["matches"]:
        raise AssertionError(
            f"Reconstruction does not match the committed audit (Arm-B AUROC {auroc_audit:.10f} vs "
            f"{AUDITED_ARM_B_AUROC:.10f}). The completion must build on the audited score. Refusing to "
            f"emit a misaligned verdict.")

    # Fit and evaluate the calibrated conformal head.
    oof_head, covered, sets = run_oof_resolve(X, y, groups, n_splits=n_splits, seed=seed, return_sets=True)
    head_cal = _calibration_block(oof_head, y)
    conf_cov = {f"nominal_{int((1 - a) * 100)}": float(np.nanmean(covered[a])) for a in CONFORMAL_ALPHAS}
    risk_coverage = _risk_coverage(oof_head, y)
    # Measure uncertainty and label-set composition by instance,
    # clustered by chromosome (groups) and locus (ld_id).
    uncertainty = coverage_ece_uncertainty(oof_head, covered, sets, y, groups, ld_id, ece,
                                            CONFORMAL_ALPHAS, n_boot=n_boot, seed=seed)

    # Compare against the recorded heuristic baseline panel.
    base_scores = build_resolve_baselines(X, list(WITHIN_REGIME_FEATURES), y, groups,
                                          n_splits=n_splits, seed=seed)
    base_cal = {name: {"auroc": _auroc(s, y), "ece": ece(s, y)} for name, s in base_scores.items()}
    regime_pred = _regime_base_rate(regime, y)
    base_cal["regime_base_rate"] = {"auroc": _auroc(regime_pred, y), "ece": ece(regime_pred, y)}

    # best single diagnostic (the literal "rediscovers power" objection) by OOF AUROC
    singles = {n: base_cal[n]["auroc"] for n in single_feature_names()}
    best_single = max(singles, key=lambda k: singles[k])

    # headline contrast uses the ANCHORED audited Arm-B score (provably the Arm-B result), not the head
    c_single = _contrast(y, oof_audit, base_scores[best_single], ld_id, n_boot=n_boot, seed=seed)
    c_tree = _contrast(y, oof_audit, base_scores["tree::depth4"], ld_id, n_boot=n_boot, seed=seed)
    # for completeness: the deployed head vs the same best single diagnostic
    c_head_single = _contrast(y, oof_head, base_scores[best_single], ld_id, n_boot=n_boot, seed=seed)

    # A global label shuffle must collapse out-of-fold discrimination.
    rng = np.random.default_rng(seed)
    y_perm = y[rng.permutation(y.size)]
    auroc_perm = _auroc(_oof_proba(X, y_perm, groups, n_splits=n_splits, seed=seed), y_perm)
    control_collapsed = bool(auroc_perm is None or auroc_perm <= CONTROL_AUROC_MAX)

    adds_value = bool(c_single["passes_delta"] and c_single["ci_excludes_0"] and control_collapsed)
    novelty_verdict = "LEARNED_HEAD_ADDS_VALUE" if adds_value else "COLLAPSES_TO_SINGLE_DIAGNOSTIC"
    beats_tree = bool(c_tree["passes_delta"] and c_tree["ci_excludes_0"])
    head_calibrated = bool(head_cal["ece"] <= SELECTED_ECE_MAX)
    conformal_80_ok = bool(conf_cov["nominal_80"] >= CONFORMAL_80_MIN)

    return {
        "audit": "M3.1_arm_b_resolvability_head_completion",
        "evidence_scope": scope,
        "augments": "results/studies/M3.1_target_audit/target_audit_results.json (read-only; Arm B PASS promoted)",
        "seed": seed,
        "analysis_thresholds": {"delta": DELTA, "control_auroc_max": CONTROL_AUROC_MAX,
                              "selected_ece_max": SELECTED_ECE_MAX, "conformal_80_min": CONFORMAL_80_MIN,
                              "n_boot": n_boot, "n_splits": n_splits,
                              "note": "Criteria match the original target audit and G4 analysis."},
        "data": {"n_instances": int(y.size), "n_loci": int(np.unique(ld_id).size),
                 "base_rate_resolvable": float(y.mean()), "features": list(WITHIN_REGIME_FEATURES)},
        "reconstruction_anchor": recon,
        "head": {"unit": "instance (cell_hash, rep)", **head_cal,
                 "conformal_coverage": conf_cov, "risk_coverage": risk_coverage,
                 "calibrated_ece_ok": head_calibrated, "conformal_80_ok": conformal_80_ok},
        "uncertainty": uncertainty,
        "baselines": base_cal,
        "severity_panel": {
            "best_single_diagnostic": best_single,
            "best_single_auroc": singles[best_single],
            "arm_b_vs_best_single": c_single,
            "arm_b_vs_depth4_tree": c_tree,
            "head_vs_best_single": c_head_single,
            "beats_depth4_tree": beats_tree,
        },
        "control_global_shuffle": {"auroc_perm": auroc_perm, "collapsed": control_collapsed},
        "survivorship": survivorship_summary(df),
        "complete_case_sensitivity": _complete_case_resolve(df, n_splits=n_splits, n_boot=n_boot, seed=seed),
        "novelty_verdict": novelty_verdict,
        "head_usable": bool((recon["matches"] is not False) and head_calibrated
                            and conformal_80_ok and control_collapsed),
        "interpretation": _interpretation(novelty_verdict, beats_tree, head_calibrated, conformal_80_ok),
    }


def _interpretation(novelty_verdict, beats_tree, calibrated, conformal_ok) -> str:
    single = "met" if novelty_verdict == "LEARNED_HEAD_ADDS_VALUE" else "missed"
    tree = "met" if beats_tree else "missed"
    coverage = "met" if calibrated and conformal_ok else "missed"
    return (f"Resolvability {single} the margin against the best single diagnostic and {tree} "
            f"the margin against a depth-4 tree. Calibration and coverage criteria were {coverage}.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate concord-resolve (M3.1 Arm-B head completion).")
    ap.add_argument("--table", default="data/derived/trust_table.parquet")
    ap.add_argument("--out", default="results/studies/M3.1_target_audit/arm_b_resolve_results.json")
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--split-manifest",
                    default="config/frozen_locus_split.json")
    args = ap.parse_args()
    res = evaluate(Path(args.table), n_splits=args.n_splits, n_boot=args.n_boot,
                   split_manifest=Path(args.split_manifest) if args.split_manifest else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    sp = res["severity_panel"]
    print(f"concord-resolve → novelty {res['novelty_verdict']}; head_usable={res['head_usable']}")
    print(f"  procedure AUROC recomputed {res['reconstruction_anchor']['arm_b_auroc_recomputed']:.10f}; "
          f"historical full-200 anchor {res['reconstruction_anchor']['historical_full_200_arm_b_auroc']:.10f} "
          f"(applicable={res['reconstruction_anchor']['applicable']}, "
          f"matches={res['reconstruction_anchor']['matches']})")
    print(f"  head AUROC {res['head']['auroc']:.4f}, ECE {res['head']['ece']:.4f}, "
          f"conformal-80 {res['head']['conformal_coverage']['nominal_80']:.4f}")
    print(f"  best single = {sp['best_single_diagnostic']} (AUROC {sp['best_single_auroc']:.4f}); "
          f"Arm-B − best-single Δ={sp['arm_b_vs_best_single']['point']:+.4f} "
          f"CI {sp['arm_b_vs_best_single']['ci95']}; vs depth4 Δ={sp['arm_b_vs_depth4_tree']['point']:+.4f}")
    print(f"  control AUROC {res['control_global_shuffle']['auroc_perm']} "
          f"(collapsed={res['control_global_shuffle']['collapsed']})")
    print(f"  → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
