"""Compare the method-specific guard with locus difficulty on the same held-out folds."""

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
    WITHIN_REGIME_FEATURES,
    _auroc,
    _oof_proba,
    _paired_auroc_bootstrap,
)
from concord.features.allowlist import features_for_method, model_features

N_BOOT = 1000
N_SPLITS = 5

# Audited values from results/studies/M3.1_target_audit/target_audit_results.json.
AUDITED_GUARD_AUROC = 0.8851171934586926       # arm_c_guard.auroc_model
AUDITED_DIFFICULTY_AUROC = 0.8683563695155737  # arm_b_difficulty.auroc_model (instance level)
RECON_TOL = 1e-6                                # same seed/data/code path ⇒ exact up to float noise


def _instance_key(df: pl.DataFrame) -> pl.Expr:
    """The Arm-B/Arm-A instance key ``cell_hash|rep`` used by the original audit."""
    return df["cell_hash"].cast(str) + "|" + df["rep"].cast(str)


def _build_difficulty(df: pl.DataFrame, *, n_splits: int, seed: int) -> dict:
    """Reconstruct Arm-B OOF resolvability per instance, then broadcast to guard rows (df order).

    Returns the per-instance pieces (for the cross-check against the audited Arm-B AUROC) and the
    per-row broadcast difficulty score aligned to ``df`` rows.
    """
    work = df.with_columns(_instance_key(df).alias("_inst"))
    agg = (work.group_by("_inst")
           .agg([pl.col("y").max().alias("resolvable"),
                 pl.col("chrom").first(), pl.col("ld_id").first(),
                 *[pl.col(f).first() for f in WITHIN_REGIME_FEATURES]])
           .sort("_inst"))
    y_inst = agg["resolvable"].to_numpy().astype(int)
    groups_inst = agg["chrom"].to_numpy().astype(int)
    ld_inst = agg["ld_id"].to_numpy().astype(str)
    X_inst = agg.select(WITHIN_REGIME_FEATURES).to_numpy().astype(float)

    oof_inst = _oof_proba(X_inst, y_inst, groups_inst, n_splits=n_splits, seed=seed)
    recon_auroc = _auroc(oof_inst, y_inst)

    # broadcast instance score → df rows by the instance key (left join preserves df row order)
    score_map = agg.select("_inst").with_columns(pl.Series("_difficulty", oof_inst))
    broadcast = (work.select("_inst").join(score_map, on="_inst", how="left")["_difficulty"]
                 .to_numpy().astype(float))
    assert not np.isnan(broadcast).any(), "every guard row must map to an instance difficulty score"

    return {"oof_inst": oof_inst, "y_inst": y_inst, "ld_inst": ld_inst,
            "recon_auroc": recon_auroc, "broadcast": broadcast}


def _build_guard(df: pl.DataFrame, *, n_splits: int, seed: int) -> dict:
    """Reconstruct the audited Arm-C guard OOF score (29 features + method one-hot, no top_pip)."""
    methods = sorted(df["method"].unique().to_list())
    feats = model_features()
    for m in methods:                                  # per-method mask honoured (v1 masks empty)
        assert set(features_for_method(m)) <= set(feats)
    method_arr = df["method"].to_numpy().astype(str)
    Xf = df.select(feats).to_numpy().astype(float)
    onehot = np.column_stack([(method_arr == m).astype(float) for m in methods])
    X = np.hstack([Xf, onehot])                        # Guard uses pre-run inputs only
    y = df["y"].to_numpy().astype(int)
    groups = df["chrom"].to_numpy().astype(int)
    oof = _oof_proba(X, y, groups, n_splits=n_splits, seed=seed)
    return {"oof": oof, "y": y, "methods": methods, "method_arr": method_arr,
            "groups": groups, "recon_auroc": _auroc(oof, y),
            "n_inputs": int(X.shape[1]), "top_pip_excluded": True}


def _contrast(y, score_a, score_b, ld_id, *, n_boot: int, seed: int) -> dict:
    """Guard-minus-baseline AUROC with a locus-clustered bootstrap CI and margin fields."""
    pt, lo, hi, p = _paired_auroc_bootstrap(y, score_a, score_b, ld_id, n_boot=n_boot, seed=seed)
    return {"point": pt, "ci95": [lo, hi], "boot_p": p,
            "passes_delta": (pt is not None and pt >= DELTA),
            "ci_excludes_0": lo > 0}


def run_sensitivity(table_path: Path, *, n_splits: int = N_SPLITS, n_boot: int = N_BOOT,
                 seed: int = SEED, check_audited: bool = True) -> dict:
    df = pl.read_parquet(table_path)
    ld_id = df["ld_id"].to_numpy().astype(str)

    diff = _build_difficulty(df, n_splits=n_splits, seed=seed)
    guard = _build_guard(df, n_splits=n_splits, seed=seed)
    y = guard["y"]
    g = guard["oof"]
    d = diff["broadcast"]

    # Confirm that the reconstructed scores match the recorded audit.
    recon = {
        "guard_auroc_recomputed": guard["recon_auroc"],
        "guard_auroc_audited": AUDITED_GUARD_AUROC,
        "difficulty_auroc_recomputed": diff["recon_auroc"],
        "difficulty_auroc_audited": AUDITED_DIFFICULTY_AUROC,
        "guard_matches": bool(abs(guard["recon_auroc"] - AUDITED_GUARD_AUROC) <= RECON_TOL),
        "difficulty_matches": bool(abs(diff["recon_auroc"] - AUDITED_DIFFICULTY_AUROC) <= RECON_TOL),
    }
    if check_audited and not (recon["guard_matches"] and recon["difficulty_matches"]):
        raise AssertionError(
            f"Reconstruction does not match the committed audit (guard "
            f"{guard['recon_auroc']:.10f} vs {AUDITED_GUARD_AUROC:.10f}; difficulty "
            f"{diff['recon_auroc']:.10f} vs {AUDITED_DIFFICULTY_AUROC:.10f}). The follow-up "
            f"check must run on the audited scores. Refusing to emit a misaligned verdict.")

    # Baseline 2 combines difficulty with method identity.
    onehot = np.column_stack([(guard["method_arr"] == m).astype(float) for m in guard["methods"]])
    X2 = np.column_stack([d, onehot])
    d2 = _oof_proba(X2, y, guard["groups"], n_splits=n_splits, seed=seed)
    auroc_diff_plus_method = _auroc(d2, y)

    # Compare the guard and both baselines on identical rows.
    c1 = _contrast(y, g, d, ld_id, n_boot=n_boot, seed=seed)
    c2 = _contrast(y, g, d2, ld_id, n_boot=n_boot, seed=seed)            # severe bar

    auroc_guard = _auroc(g, y)
    auroc_diff_on_rows = _auroc(d, y)

    # Report whether the pattern holds within each method.
    per_method = {}
    for m in guard["methods"]:
        mm = guard["method_arr"] == m
        cm = _contrast(y[mm], g[mm], d[mm], ld_id[mm], n_boot=n_boot, seed=seed)
        per_method[m] = {"n": int(mm.sum()),
                         "guard_auroc": _auroc(g[mm], y[mm]),
                         "difficulty_auroc": _auroc(d[mm], y[mm]),
                         "contrast_guard_minus_difficulty": cm}

    # A global label shuffle must collapse guard discrimination.
    rng = np.random.default_rng(seed)
    y_perm = y[rng.permutation(y.size)]
    feats = model_features()
    Xf = df.select(feats).to_numpy().astype(float)
    X_guard = np.hstack([Xf, onehot])
    auroc_perm = _auroc(_oof_proba(X_guard, y_perm, guard["groups"], n_splits=n_splits, seed=seed),
                        y_perm)
    control_collapsed = bool(auroc_perm is None or auroc_perm <= CONTROL_AUROC_MAX)

    beats_difficulty = bool(c1["passes_delta"] and c1["ci_excludes_0"] and control_collapsed)
    beats_severe = bool(c2["passes_delta"] and c2["ci_excludes_0"] and control_collapsed)
    primary_verdict = "GUARD_BEATS_DIFFICULTY" if beats_difficulty else "COLLAPSES_TO_DIFFICULTY"
    guard_claim_licensed = beats_difficulty and beats_severe

    return {
        "audit": "M3.1_arm_c_difficulty_aware_sensitivity",
        "supersedes": None,
        "augments": "results/studies/M3.1_target_audit/target_audit_results.json (read-only; Arm C PASS refined)",
        "seed": seed,
        "analysis_thresholds": {"delta": DELTA, "control_auroc_max": CONTROL_AUROC_MAX,
                              "n_boot": n_boot, "n_splits": n_splits,
                              "note": "DELTA matches the margin used by the original target audit."},
        "data": {"n_rows": int(df.height), "n_loci": int(np.unique(ld_id).size),
                 "methods": guard["methods"], "base_rate_reliable": float(y.mean())},
        "guard_design": {"n_inputs": guard["n_inputs"], "n_allowlist_features": len(model_features()),
                         "n_method_onehot": len(guard["methods"]), "top_pip_excluded": True},
        "reconstruction_cross_check": recon,
        "scores": {
            "auroc_guard": auroc_guard,
            "auroc_difficulty_method_agnostic": auroc_diff_on_rows,
            "auroc_difficulty_plus_method": auroc_diff_plus_method,
        },
        "primary_contrast_guard_vs_difficulty": c1,
        "severe_contrast_guard_vs_difficulty_plus_method": c2,
        "per_method": per_method,
        "control_global_shuffle": {"guard_auroc_perm": auroc_perm, "collapsed": control_collapsed},
        "primary_verdict": primary_verdict,
        "guard_claim_licensed": guard_claim_licensed,
        "interpretation": _interpretation(primary_verdict, guard_claim_licensed, c1, c2),
    }


def _interpretation(primary: str, licensed: bool, c1: dict, c2: dict) -> str:
    if primary == "COLLAPSES_TO_DIFFICULTY":
        return "The method-specific guard missed the margin against locus difficulty."
    if licensed:
        return "The guard exceeded the margin against both difficulty baselines."
    return "Adding method-specific base rates to locus difficulty removed the guard advantage."


def main() -> int:
    ap = argparse.ArgumentParser(description="M3.1 Arm-C difficulty-aware sensitivity analysis (additive).")
    ap.add_argument("--table", default="data/derived/trust_table.parquet")
    ap.add_argument("--out", default="results/studies/M3.1_target_audit/arm_c_sensitivity.json")
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    res = run_sensitivity(Path(args.table), n_splits=args.n_splits, n_boot=args.n_boot)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    c1 = res["primary_contrast_guard_vs_difficulty"]
    c2 = res["severe_contrast_guard_vs_difficulty_plus_method"]
    print(f"M3.1 Arm-C sensitivity → {res['primary_verdict']} "
          f"(guard_claim_licensed={res['guard_claim_licensed']})")
    print(f"  recon OK: guard {res['reconstruction_cross_check']['guard_matches']}, "
          f"difficulty {res['reconstruction_cross_check']['difficulty_matches']}")
    print(f"  guard AUROC {res['scores']['auroc_guard']:.4f} | difficulty(method-agnostic) "
          f"{res['scores']['auroc_difficulty_method_agnostic']:.4f} | difficulty+method "
          f"{res['scores']['auroc_difficulty_plus_method']:.4f}")
    print(f"  Δ vs difficulty {c1['point']:+.4f} CI {c1['ci95']} (passΔ={c1['passes_delta']}, "
          f"CI>0={c1['ci_excludes_0']})")
    print(f"  Δ vs difficulty+method {c2['point']:+.4f} CI {c2['ci95']} (passΔ={c2['passes_delta']}, "
          f"CI>0={c2['ci_excludes_0']})")
    print(f"  control collapsed: {res['control_global_shuffle']['collapsed']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
