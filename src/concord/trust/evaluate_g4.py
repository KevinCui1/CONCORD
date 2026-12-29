"""Estimate trust calibration, ranking and label-set coverage on held-out chromosome folds."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from concord.audit.survivorship import complete_case_subset, survivorship_summary
from concord.audit.frozen_split import development_table
from concord.audit.uncertainty import coverage_ece_uncertainty
from concord.harness.gates import load_gate_config
from concord.selector.concord_pick import make_folds
from concord.trust.baselines import all_baselines
from concord.trust.concord_trust import CONFORMAL_ALPHAS, ConcordTrust, build_design

OOD_ECE = 0.05                      # maximum held-out ECE for the release flag
N_BINS = 10
SEED = 20260617
UNC_NBOOT = 1000                    # cluster-bootstrap resamples for coverage/ECE CIs


def reliability_curve(prob: np.ndarray, y: np.ndarray, n_bins: int = N_BINS):
    """Per-bin (count, confidence=mean prob, accuracy=frac positive) over equal-width [0,1] bins."""
    prob = np.asarray(prob, float)
    y = np.asarray(y, int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        out.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "count": n,
                    "confidence": float(prob[m].mean()) if n else None,
                    "accuracy": float(y[m].mean()) if n else None})
    return out


def ece(prob, y, n_bins: int = N_BINS) -> float:
    """Expected Calibration Error = Σ (n_b/N) |acc_b − conf_b|."""
    prob, y, n = np.asarray(prob, float), np.asarray(y, int), len(y)
    rc = reliability_curve(prob, y, n_bins)
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["confidence"])
                     for b in rc if b["count"]))


def mce(prob, y, n_bins: int = N_BINS) -> float:
    """Maximum Calibration Error = max_b |acc_b − conf_b|."""
    rc = reliability_curve(prob, y, n_bins)
    gaps = [abs(b["accuracy"] - b["confidence"]) for b in rc if b["count"]]
    return float(max(gaps)) if gaps else 0.0


def brier_decomposition(prob, y, n_bins: int = N_BINS) -> dict:
    """Murphy decomposition: Brier = reliability − resolution + uncertainty (binned estimate)."""
    prob, y, n = np.asarray(prob, float), np.asarray(y, int), len(y)
    base = float(y.mean())
    rc = reliability_curve(prob, y, n_bins)
    reliability = sum(b["count"] / n * (b["confidence"] - b["accuracy"]) ** 2 for b in rc if b["count"])
    resolution = sum(b["count"] / n * (b["accuracy"] - base) ** 2 for b in rc if b["count"])
    return {"brier": float(np.mean((prob - y) ** 2)), "reliability": float(reliability),
            "resolution": float(resolution), "uncertainty": float(base * (1 - base))}


def _auroc(score, y) -> float | None:
    y = np.asarray(y, int)
    return float(roc_auc_score(y, np.asarray(score, float))) if len(np.unique(y)) == 2 else None


def _bound(rule: str) -> float:
    m = re.search(r"([0-9]*\.?[0-9]+)", str(rule))
    return float(m.group(1))


def run_oof_trust(X, y, groups, *, n_splits=5, seed=SEED, return_sets=False):
    """Pooled OOF calibrated prob + per-α conformal coverage (chromosome-disjoint folds).

    With ``return_sets=True`` also returns per-α LAC set membership (contains0/contains1) for the
    empty/ambiguous-set composition report; the return is then ``(oof, covered, folds, sets)``.
    """
    folds = make_folds(np.asarray(groups), n_splits=n_splits)
    n = len(y)
    oof = np.full(n, np.nan)
    covered = {a: np.full(n, np.nan) for a in CONFORMAL_ALPHAS}
    sets = {a: {"c0": np.full(n, np.nan), "c1": np.full(n, np.nan)} for a in CONFORMAL_ALPHAS}
    for tr, te in folds:
        model = ConcordTrust(seed=seed).fit(X[tr], y[tr], groups=np.asarray(groups)[tr])
        oof[te] = model.predict_proba(X[te])
        for a in CONFORMAL_ALPHAS:
            if return_sets:
                c0, c1 = model.conformal_sets(X[te], a)
                sets[a]["c0"][te], sets[a]["c1"][te] = c0, c1
                covered[a][te] = np.where(y[te] == 1, c1, c0)
            else:
                covered[a][te] = model.conformal_covered(X[te], y[te], a)
    if return_sets:
        return oof, covered, folds, sets
    return oof, covered, folds


def _calibration_block(prob, y) -> dict:
    return {"ece": ece(prob, y), "mce": mce(prob, y), "auroc": _auroc(prob, y),
            **brier_decomposition(prob, y), "reliability_curve": reliability_curve(prob, y)}


def _complete_case_trust(df, methods, ece_thresh, conf80_thresh, *, n_splits, seed) -> dict:
    """Headline G4 metrics recomputed on the symmetric complete-case population (all methods succeed)."""
    sub = complete_case_subset(df)
    X, y, _cols, _marr = build_design(sub, methods=methods)
    groups = sub["chrom"].to_numpy().astype(int)
    oof, covered, _folds = run_oof_trust(X, y, groups, n_splits=n_splits, seed=seed)
    base = all_baselines(sub)
    ece_raw, ece_trust = ece(base["raw_pip"], y), ece(oof, y)
    conf80 = float(np.nanmean(covered[0.20]))
    improvement = ece_raw - ece_trust
    return {"population": "instances where all core methods completed (symmetric drop)",
            "n_rows": int(sub.height), "n_instances": int(sub.height // max(1, len(methods))),
            "base_rate": float(y.mean()), "ece_raw": ece_raw, "ece_trust": ece_trust,
            "ece_improvement": improvement, "conformal_80_coverage": conf80,
            "pass_ece": bool(improvement >= ece_thresh), "pass_conformal_80": bool(conf80 >= conf80_thresh),
            "verdict": "PASS" if (improvement >= ece_thresh and conf80 >= conf80_thresh) else "FAIL"}


def evaluate(table_path: Path, *, n_splits=5, seed=SEED,
             split_manifest: Path | None = None) -> dict:
    cfg = load_gate_config()
    g4 = cfg["gates"]["G4"]["criteria"]
    ece_thresh = _bound(g4["ece_improvement_over_raw_pip"]["rule"])     # 0.02
    conf80_thresh = _bound(g4["conformal_80_coverage"]["rule"])         # 0.78

    if split_manifest is None:
        df = pl.read_parquet(table_path)
        scope = {"kind": "procedure_level_oof", "population": "supplied table",
                 "final_artifact_evaluation": False}
    else:
        df, frozen = development_table(table_path, split_manifest)
        scope = {"kind": "procedure_level_oof", "population": "frozen 160-locus development set",
                 "split_manifest_sha256": frozen["manifest_sha256"],
                 "final_artifact_evaluation": False,
                 "sealed_final_loci_used": False}
    methods = sorted(df["method"].unique().to_list())
    X, y, cols, method_arr = build_design(df, methods=methods)
    groups = df["chrom"].to_numpy().astype(int)
    ld_id = df["ld_id"].to_numpy().astype(str)

    # Check the actual design matrix against the leakage contract.
    from concord.features.allowlist import LEAKY_SUBSTRINGS, model_features
    allow = set(model_features())
    feat_cols = [c for c in cols if c in allow]
    onehot_cols = [c for c in cols if c.startswith("method__")]
    leak = [c for c in feat_cols if any(s in c.lower() for s in LEAKY_SUBSTRINGS)]
    design_ok = (set(feat_cols) <= allow and onehot_cols == [f"method__{m}" for m in methods]
                 and cols == feat_cols + ["top_pip"] + onehot_cols and not leak)

    # Fit the trust head and baselines on the same pooled held-out rows.
    oof, covered, folds, sets = run_oof_trust(X, y, groups, n_splits=n_splits, seed=seed, return_sets=True)
    base_scores = all_baselines(df)

    trust_cal = _calibration_block(oof, y)
    base_cal = {name: _calibration_block(s, y) for name, s in base_scores.items()}
    ece_raw = base_cal["raw_pip"]["ece"]
    ece_improvement = ece_raw - trust_cal["ece"]
    conf_cov = {f"nominal_{int((1-a)*100)}": float(np.nanmean(covered[a])) for a in CONFORMAL_ALPHAS}
    conf80 = conf_cov["nominal_80"]

    # Per-method held-out ECE and out-of-distribution flag.
    per_method = {}
    for m in methods:
        mask = method_arr == m
        per_method[m] = {"n": int(mask.sum()), "base_rate": float(y[mask].mean()),
                         "ece_trust": ece(oof[mask], y[mask]), "ece_raw": ece(base_scores["raw_pip"][mask], y[mask]),
                         "auroc_trust": _auroc(oof[mask], y[mask])}
        per_method[m]["release_ok"] = per_method[m]["ece_trust"] <= OOD_ECE

    # A global permutation is the negative control for discrimination leakage.
    rng = np.random.default_rng(seed)
    y_perm = y[rng.permutation(len(y))]
    oof_perm, _cov_perm, _ = run_oof_trust(X, y_perm, groups, n_splits=n_splits, seed=seed)
    perm = {"trust_auroc": _auroc(oof_perm, y_perm),
            "trust_resolution": brier_decomposition(oof_perm, y_perm)["resolution"],
            "ece_improvement": ece(base_scores["raw_pip"], y_perm) - ece(oof_perm, y_perm),
            "note": ("global label shuffle: trust AUROC→≈0.5 and resolution→≈0 is the clean leak "
                     "proof; ECE-improvement may stay >0 because isotonic recalibration legitimately "
                     "fixes raw-PIP miscalibration even against shuffled labels (not a leak).")}

    # Cluster-aware uncertainty and prediction-set composition.
    uncertainty = coverage_ece_uncertainty(oof, covered, sets, y, groups, ld_id, ece,
                                           CONFORMAL_ALPHAS, n_boot=UNC_NBOOT, seed=seed)

    # Symmetric complete-case sensitivity requires instance identifiers.
    # The real trust table has them; minimal synthetic tables may not.
    if {"cell_hash", "rep"} <= set(df.columns):
        survivorship = survivorship_summary(df)
        complete_case = _complete_case_trust(df, methods, ece_thresh, conf80_thresh,
                                             n_splits=n_splits, seed=seed)
    else:
        survivorship = {"note": "table lacks cell_hash/rep. Survivorship sensitivity not computed"}
        complete_case = dict(survivorship)

    pass_ece = ece_improvement >= ece_thresh
    pass_conf = conf80 >= conf80_thresh
    verdict = bool(pass_ece and pass_conf)

    return {
        "gate": "G4", "verdict": "PASS" if verdict else "FAIL",
        "evidence_scope": scope,
        "thresholds": {"ece_improvement_min": ece_thresh, "conformal_80_min": conf80_thresh},
        "criteria": {
            "ece_improvement_over_raw_pip": {"value": ece_improvement, "ece_raw": ece_raw,
                                             "ece_trust": trust_cal["ece"], "pass": bool(pass_ece)},
            "conformal_80_coverage": {"value": conf80, "pass": bool(pass_conf)},
        },
        "conformal_coverage": conf_cov,
        "uncertainty": uncertainty,
        "survivorship": survivorship,
        "complete_case_sensitivity": complete_case,
        "concord_trust": trust_cal,
        "baselines": base_cal,
        "per_method": per_method,
        "permutation_control": perm,
        "leakage_controls": {"design_columns_ok": bool(design_ok), "n_design_cols": len(cols),
                             "n_feature_cols": len(feat_cols), "leaky_columns": leak,
                             "cv": "chromosome-disjoint GroupKFold", "n_folds": len(folds)},
        "data": {"n_rows": int(df.height), "n_methods": len(methods), "methods": methods,
                 "base_rate": float(y.mean()), "n_splits": n_splits},
        "on_fail": cfg["gates"]["G4"]["on_fail"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/derived/trust_table.parquet")
    ap.add_argument("--out", default="results/studies/M4.0_trust_score/g4_results.json")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--split-manifest",
                    default="config/frozen_locus_split.json")
    args = ap.parse_args()
    res = evaluate(Path(args.table), n_splits=args.n_splits,
                   split_manifest=Path(args.split_manifest) if args.split_manifest else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    c = res["criteria"]
    print(f"G4 {res['verdict']}: ECE improvement {c['ece_improvement_over_raw_pip']['value']:.4f} "
          f"(>= {res['thresholds']['ece_improvement_min']}; raw {c['ece_improvement_over_raw_pip']['ece_raw']:.4f} "
          f"-> trust {c['ece_improvement_over_raw_pip']['ece_trust']:.4f}); "
          f"conformal-80 {c['conformal_80_coverage']['value']:.4f} (>= {res['thresholds']['conformal_80_min']})")
    print(f"  permutation: trust AUROC {res['permutation_control']['trust_auroc']}, "
          f"resolution {res['permutation_control']['trust_resolution']:.5f}")
    print(f"  -> {res['out_path'] if 'out_path' in res else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
