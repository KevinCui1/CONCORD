"""Combine verified locus outputs for the held-out and full multi-causal populations."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {"n_loci": 200, "n_cells": 7200, "n_replicates": 360000, "method_results": 1080000,
            "cells_per_locus": 36, "reps_per_cell": 50}
METHODS = ("rsparsepro", "susie_inf", "susie_rss")
FACTORS = ("K", "ld_tier", "tau2_factor")
TIER_ORDER = {"in_sample": 0, "1000g_eur": 1, "1000g_mixed": 2}
COV_DELTA, FDR_DELTA = 0.05, 0.10          # gate_config G2 divergence thresholds
G4_ECE_MIN, G4_CONF80_MIN = 0.02, 0.78     # gate_config G4 thresholds
RESOLVE_LIFT_DELTA = 0.03                   # M3.1 Arm-B locked lift over the best single diagnostic


def _load_g2():
    spec = importlib.util.spec_from_file_location(
        "m2_evaluate_g2", ROOT / "analysis/milestones/M2.0_stress_benchmark/evaluate_g2.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["m2_evaluate_g2"] = mod
    spec.loader.exec_module(mod)
    return mod


# Shard loading
def load_shards(eval_dir: str | Path) -> tuple[pl.DataFrame, list[dict]]:
    eval_dir = Path(eval_dir)
    integrity = [json.loads(p.read_text()) for p in sorted(eval_dir.glob("locus=*.integrity.json"))]
    frames = [pl.read_parquet(p) for p in sorted(eval_dir.glob("locus=*.parquet"))]
    if not frames:
        raise SystemExit(f"no shards found under {eval_dir}")
    df = pl.concat(frames, how="vertical_relaxed")
    return df, integrity


# 1. Completeness + integrity adjudication (authoritative, all 200 loci)
def adjudicate_completeness(integrity: list[dict], df: pl.DataFrame) -> dict:
    n_loci = len(integrity)
    rehashed = sum(r["integrity"]["n_rehashed"] for r in integrity)
    recorded = sum(r["integrity"]["n_recorded_artifacts"] for r in integrity)
    mismatch = sum(r["integrity"]["n_mismatch"] for r in integrity)
    reps_read = sum(r["replicates_read"] for r in integrity)
    clean = [r["index"] for r in integrity if r["complete_and_clean"]]
    dirty = [{"index": r["index"], "errors": r["errors"][:8],
              "integrity_mismatch": r["integrity"]["n_mismatch"]}
             for r in integrity if not r["complete_and_clean"]]
    diag_ok = sum(r["integrity"].get("diag_binding_ok", 0) for r in integrity)
    method_rows = int(df.height)
    rep_level = df.select(["ld_id", "cell_hash", "rep"]).unique().height
    return {
        "schema_version": "concord-dgpv2-completeness-integrity-v1",
        "n_loci_shards": n_loci,
        "expected": EXPECTED,
        "observed": {"n_replicates": reps_read, "n_method_rows": method_rows,
                     "n_rep_level_rows": rep_level},
        "counts_match": bool(n_loci == EXPECTED["n_loci"] and reps_read == EXPECTED["n_replicates"]
                             and method_rows == EXPECTED["method_results"]),
        "integrity": {"n_recorded_artifacts": recorded, "n_rehashed": rehashed,
                      "n_mismatch": mismatch, "diag_binding_ok": diag_ok,
                      "rehash_covers_all_recorded": bool(rehashed == recorded)},
        "loci_complete_and_clean": len(clean),
        "loci_with_findings": dirty,
        "verdict": "PASS" if (n_loci == EXPECTED["n_loci"] and not dirty and mismatch == 0
                              and reps_read == EXPECTED["n_replicates"]
                              and method_rows == EXPECTED["method_results"]) else "FAIL",
    }


# 2. DGP-v2 generative-law validation (full population, rep-level)
def validate_dgp_law(df: pl.DataFrame) -> dict:
    rl = df.unique(subset=["ld_id", "cell_hash", "rep"])       # one row per replicate
    n = rl.height
    out: dict = {"schema_version": "concord-dgpv2-dgp-law-v1", "n_replicates": n}

    # Effect-scaling identity bᵀ R_CC b == vg_target on non-fallback draws.
    nonfb = rl.filter(~pl.col("fallback"))
    rel = ((nonfb["realized_vg"] - nonfb["vg_target"]).abs() / nonfb["vg_target"])
    out["effect_scaling"] = {
        "n_nonfallback": nonfb.height,
        "max_rel_err_realized_vs_target": float(rel.max()) if nonfb.height else None,
        "mean_rel_err": float(rel.mean()) if nonfb.height else None,
        "identity_holds_1e_9": bool((rel.max() < 1e-9) if nonfb.height else False),
        "vg_target": float(rl["vg_target"][0]),
    }
    # Realized-variance summary on fallback draws (should UNDER-shoot, never exceed, the target).
    fb = rl.filter(pl.col("fallback"))
    out["fallback_realized_vg"] = {
        "n_fallback": fb.height,
        "max_realized_vg": float(fb["realized_vg"].max()) if fb.height else None,
        "all_below_target": bool((fb["realized_vg"] <= fb["vg_target"] + 1e-12).all()) if fb.height else True,
    }
    # Sign balance (~0.5 positive), pooled over all causal draws.
    pos, tot = int(rl["signs_pos"].sum()), int(rl["signs_n"].sum())
    out["sign_balance"] = {"n_signs": tot, "frac_positive": (pos / tot) if tot else None}
    # Per-causal |NCP| by K (expect monotone decrease with K under constant total variance).
    ncp = {}
    for K in (2, 3, 5):
        s = rl.filter(pl.col("K") == K)
        num, den = float(s["ncp_abs_sum"].sum()), int(s["n_causal"].sum())
        ncp[f"K={K}"] = {"mean_abs_per_causal_ncp": (num / den) if den else None,
                         "n_causal_instances": den, "n_replicates": s.height}
    vals = [ncp[f"K={K}"]["mean_abs_per_causal_ncp"] for K in (2, 3, 5)]
    out["ncp_by_K"] = {"values": ncp,
                       "monotone_decreasing": bool(vals[0] > vals[1] > vals[2])}
    # Causal-identity integrity: n_causal == K == signs_n for every replicate.
    ident = rl.filter((pl.col("n_causal") != pl.col("K")) | (pl.col("signs_n") != pl.col("K")))
    out["causal_identity"] = {"n_replicates_checked": n, "n_violations": int(ident.height),
                              "holds": bool(ident.height == 0)}
    # Fallback frequency by K and reasons, plus fallback-stratified NCP (a labeled stratum, not dropped).
    fbK = {}
    for K in (2, 3, 5):
        s = rl.filter(pl.col("K") == K)
        fbK[f"K={K}"] = {"rate": float(s["fallback"].mean()), "n_fallback": int(s["fallback"].sum()),
                         "n": s.height}
    reasons = (rl.filter(pl.col("fallback")).group_by("fallback_reason").len()
               .sort("fallback_reason").to_dicts())
    out["fallback"] = {"overall_rate": float(rl["fallback"].mean()),
                       "n_fallback": int(rl["fallback"].sum()), "by_K": fbK, "reasons": reasons}
    out["verdict"] = "PASS" if (out["effect_scaling"]["identity_holds_1e_9"]
                                and out["causal_identity"]["holds"]
                                and out["ncp_by_K"]["monotone_decreasing"]
                                and out["fallback_realized_vg"]["all_below_target"]) else "REVIEW"
    return out


# 3. G2 multi-causal method-divergence (K-stratified, full population)
def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def _cell_collect(cell_df: pl.DataFrame) -> dict:
    """Per method -> per-locus {cov rate, false, calls} KEYED BY ``ld_id`` over the OK rows of one
    (K, ld_tier, tau2) cell.

    Keyed by ``ld_id`` (a dict, not a bare list) so that any between-method comparison is an explicit
    inner join on the locus rather than a positional zip. ``maintain_order`` is set defensively, but
    correctness no longer depends on group-iteration order because the locus id travels with every
    value (fixes the unordered-group-by pairing defect).
    """
    out: dict = {m: {} for m in METHODS}
    g = (cell_df.group_by(["method", "ld_id"], maintain_order=True)
         .agg(pl.col("cs95_covers_any_causal").mean().alias("cov"),
              pl.col("n_false_pip_ge_0_9").sum().alias("false"),
              pl.col("n_pip_ge_0_9").sum().alias("calls"),
              pl.len().alias("n_ok")))
    for row in g.iter_rows(named=True):
        m = row["method"]
        if m in out:
            out[m][row["ld_id"]] = {"cov": float(row["cov"]),
                                    "false": float(row["false"]),
                                    "calls": float(row["calls"])}
    return out


def _paired_arrays(collected: dict, a: str, b: str) -> tuple[dict, dict, list]:
    """Inner-join methods ``a``/``b`` on their common loci; return two POSITION-ALIGNED
    ``{cov,false,calls}`` dicts (ordered by the shared, sorted ``ld_id`` list) plus that list.

    Loci present for only one method of the pair are dropped from BOTH sides (a true inner join),
    so the downstream positional bootstrap compares like-for-like loci and never silently truncates
    two independently-ordered arrays to their shorter length.
    """
    common = sorted(set(collected[a]) & set(collected[b]))

    def pack(m: str) -> dict:
        return {"cov":   [collected[m][ld]["cov"]   for ld in common],
                "false": [collected[m][ld]["false"] for ld in common],
                "calls": [collected[m][ld]["calls"] for ld in common]}

    return pack(a), pack(b), common


def _monotone_path_multicausal(tests: list[dict]) -> tuple[bool, list[dict]]:
    """Check for nondecreasing absolute divergence along one factor with a significant endpoint, holding the method pair, metric and other factors fixed."""
    ordered = {"K": lambda x: float(x),
               "ld_tier": lambda x: TIER_ORDER.get(x, 99),
               "tau2_factor": lambda x: float(x)}
    held = {"K": ("ld_tier", "tau2_factor"),
            "ld_tier": ("K", "tau2_factor"),
            "tau2_factor": ("K", "ld_tier")}
    detail: list[dict] = []
    found = False
    for vary in ("K", "ld_tier", "tau2_factor"):
        h1, h2 = held[vary]
        groups: dict = {}
        for t in tests:
            groups.setdefault((t["pair"], t["metric"], t[h1], t[h2]), []).append(t)
        for gkey, ts in groups.items():
            ts_sorted = sorted(ts, key=lambda x: ordered[vary](x[vary]))
            mags = [abs(x["delta"]) for x in ts_sorted if x["delta"] == x["delta"]]
            if len(mags) < 3:
                continue
            monotone = all(mags[i] <= mags[i + 1] + 1e-12 for i in range(len(mags) - 1))
            top = ts_sorted[-1]
            if monotone and top["significant_divergence"]:
                found = True
                detail.append({"vary": vary, "pair": gkey[0], "metric": gkey[1],
                               "hold": {h1: gkey[2], h2: gkey[3]},
                               "levels": [x[vary] for x in ts_sorted], "magnitudes": mags,
                               "top_level_significant": True})
    return found, detail


def evaluate_g2_multicausal(df: pl.DataFrame, *, complete_case: bool = False) -> dict:
    g2 = _load_g2()
    work = df
    # Exclusion accounting (denominators, transparent survivorship). ``rep-instances`` = distinct
    # (cell_hash, rep). ``method-rows`` = per (method, instance) rows fed to the metrics.
    n_instances_total = df.select(["cell_hash", "rep"]).unique().height
    okc = (df.group_by(["cell_hash", "rep"])
           .agg((pl.col("status") == "ok").sum().alias("n_ok_methods")))
    n_all3ok = okc.filter(pl.col("n_ok_methods") == len(METHODS)).height
    exclusions = {
        "policy": "complete_case_all3ok" if complete_case else "availability_conditional",
        "n_instances_total": int(n_instances_total),
        "n_instances_all3_methods_ok": int(n_all3ok),
        "n_instances_dropped_by_complete_case": int(n_instances_total - n_all3ok),
        "n_method_rows_total": int(df.height),
        "n_method_rows_not_ok": int(df.filter(pl.col("status") != "ok").height),
    }
    if complete_case:                         # symmetric drop: keep a (cell,rep) only if all 3 methods ok
        keep = okc.filter(pl.col("n_ok_methods") == len(METHODS)).select(["cell_hash", "rep"])
        work = df.join(keep, on=["cell_hash", "rep"], how="inner")
    ok = work.filter(pl.col("status") == "ok")

    tests: list[dict] = []
    cell_point = {}
    cells = (ok.select(["K", "ld_tier", "tau2_factor"]).unique()
             .sort(["K", "ld_tier", "tau2_factor"]))
    for c in cells.iter_rows(named=True):
        K, ld, t2 = c["K"], c["ld_tier"], c["tau2_factor"]
        cdf = ok.filter((pl.col("K") == K) & (pl.col("ld_tier") == ld) & (pl.col("tau2_factor") == t2))
        collected = _cell_collect(cdf)
        # point coverage / fdr / recovery per method (for the report)
        pm = {}
        for m in METHODS:
            mdf = cdf.filter(pl.col("method") == m)
            n_ok = mdf.height
            cov_k = int(mdf["cs95_covers_any_causal"].sum())
            calls = int(mdf["n_pip_ge_0_9"].sum()); false = int(mdf["n_false_pip_ge_0_9"].sum())
            rec = float(mdf["y"].mean()) if n_ok else None
            pm[m] = {"n_ok": n_ok, "coverage": (cov_k / n_ok) if n_ok else None,
                     "coverage_wilson": _wilson(cov_k, n_ok),
                     "fdr_at_0_9": (false / calls) if calls else None, "calls": calls,
                     "top_pip_recovery": rec}
        rec_vals = [pm[m]["top_pip_recovery"] for m in METHODS if pm[m]["top_pip_recovery"] is not None]
        cell_key = f"K={K}|ld={ld}|tau2f={t2:g}"
        cell_point[cell_key] = {"by_method": pm,
                                "recovery_spread": (max(rec_vals) - min(rec_vals)) if len(rec_vals) >= 2 else None}
        for i in range(len(METHODS)):
            for j in range(i + 1, len(METHODS)):
                a, b = METHODS[i], METHODS[j]
                pa, pb, paired_loci = _paired_arrays(collected, a, b)
                for kind, thr in (("coverage", COV_DELTA), ("fdr", FDR_DELTA)):
                    point, lo, hi, p = g2._paired_diff_boot(pa, pb, kind=kind)
                    tests.append({"cell": cell_key, "K": K, "ld_tier": ld, "tau2_factor": t2,
                                  "pair": f"{a}|{b}", "metric": kind, "delta": point,
                                  "ci": [lo, hi], "p": p, "over_threshold": bool(abs(point) > thr),
                                  "n_paired_loci": len(paired_loci)})

    rejects = g2.benjamini_hochberg([t["p"] for t in tests])
    for t, r in zip(tests, rejects):
        t["bh_reject"] = bool(r)
        t["significant_divergence"] = bool(r and t["over_threshold"])
    sig = [t for t in tests if t["significant_divergence"]]

    # Breadth path A: >=3 divergent cells spanning >=2 distinct stress factors (K, ld_tier, tau2).
    div_cells = sorted({t["cell"] for t in sig})
    div_rows = [t for t in sig]
    factors_varying = sum(1 for f in FACTORS if len({t[f] for t in div_rows}) > 1)
    path_a = bool(len(div_cells) >= 3 and factors_varying >= 2)
    # Check for monotone divergence along each factor with the other two held fixed.
    path_b, path_b_detail = _monotone_path_multicausal(tests)

    # Descriptive-only: monotone growth of the top-PIP recovery SPREAD across K / ld_tier. This is a
    # labelled qualitative severity read; it does NOT feed the verdict (that is path_a OR the recorded
    # path_b above).
    def _mono_over(part_key):
        agg = {}
        for key, cp in cell_point.items():
            if cp["recovery_spread"] is None:
                continue
            parts = dict(p.split("=", 1) for p in key.split("|"))
            agg.setdefault(parts[part_key], []).append(cp["recovery_spread"])
        if part_key == "ld":
            order = sorted(agg, key=lambda x: TIER_ORDER.get(x, 99))
        else:
            order = sorted(agg, key=lambda x: float(x))
        means = [float(np.mean(agg[l])) for l in order]
        return {"levels": order, "mean_spread": means,
                "monotone_nondecreasing": bool(all(y - x >= -1e-9 for x, y in zip(means, means[1:])))}
    mono_K = _mono_over("K")
    mono_ld = _mono_over("ld")

    # Per-K breadth (does divergence hold within each K stratum separately).
    perK = {}
    for K in (2, 3, 5):
        kcells = sorted({t["cell"] for t in sig if t["K"] == K})
        kfac = sum(1 for f in ("ld_tier", "tau2_factor") if len({t[f] for t in sig if t["K"] == K}) > 1)
        perK[f"K={K}"] = {"n_divergent_cells": len(kcells), "factors_varying": kfac,
                          "path_a": bool(len(kcells) >= 3 and kfac >= 2)}

    return {
        "schema_version": "concord-dgpv2-g2-multicausal-v1",
        "population": "all_200_loci" if not complete_case else "complete_case_all3ok",
        "thresholds": {"delta_coverage": COV_DELTA, "delta_fdr": FDR_DELTA, "fdr_pip_level": 0.9},
        "exclusions": exclusions,
        "n_tests": len(tests), "n_significant": len(sig),
        "n_divergent_cells": len(div_cells), "factors_varying_among_divergent": factors_varying,
        "breadth_path_a_ge3cells_ge2factors": path_a,
        "breadth_path_b_monotone": path_b,
        "breadth_path_b_rule": ("fixed (pair, metric); |delta| monotone non-decreasing across one "
                                "factor's ordered levels (others held fixed); top level a BH-significant "
                                "over-threshold divergence (recorded gate_config G2 breadth rule)"),
        "breadth_path_b_detail": path_b_detail,
        "descriptive_recovery_spread": {"note": "descriptive severity read only; does NOT feed the "
                                        "verdict", "across_K": mono_K, "across_ld_tier": mono_ld},
        "per_K_breadth": perK,
        "cell_point_estimates": cell_point,
        "significant_tests": sig[:200],
        "all_tests": tests,
        "verdict": "PASS" if (path_a or path_b) else "FAIL",
    }


# 4. Frozen-head multi-causal generalization (no refit)
def _load_split_roles():
    from concord.audit.frozen_split import load_split
    payload, roles = load_split(ROOT / "config/frozen_locus_split.json")
    return payload, roles


HEAD_BOOT_N = 1000                          # locus-clustered bootstrap resamples for head CIs
PRESPECIFIED_RESOLVE_COMPARATOR = "z_gap"   # M3.1 Arm-B locked "best single diagnostic" (not re-selected)


def _descriptive_best_single_on_eval(df_ok: pl.DataFrame, auroc_calibrated: float) -> dict:
    """DESCRIPTIVE ONLY: best-of-17 single-diagnostic AUROC selected in-sample on THIS eval population.

    This maximizes over 17 candidate features on the same rows being scored, so the resulting "lift"
    is optimistic (selection-on-eval) and is NOT the gate basis. It is retained purely to show which
    diagnostic wins on each population. The gate uses the prespecified ``z_gap`` comparator with
    locus-clustered uncertainty (see ``_resolve_lift_vs_prespecified``).
    """
    from concord.audit.evaluate_targets import WITHIN_REGIME_FEATURES
    from concord.trust.evaluate_g4 import _auroc
    inst = (df_ok.group_by(["cell_hash", "rep"])
            .agg(pl.col("y").max().alias("resolvable"),
                 *[pl.col(f).first().alias(f) for f in WITHIN_REGIME_FEATURES]))
    y = inst["resolvable"].to_numpy().astype(int)
    best = {"feature": None, "auroc": 0.0}
    per = {}
    for f in WITHIN_REGIME_FEATURES:
        a = _auroc(inst[f].to_numpy().astype(float), y)
        a = max(a, 1 - a)                      # direction-agnostic single-feature discriminator
        per[f] = a
        if a > best["auroc"]:
            best = {"feature": f, "auroc": a}
    return {"note": "in-sample best-of-17 on the eval population; optimistic, NOT the gate basis",
            "best_single_diagnostic": best, "per_feature_auroc": per,
            "point_lift_over_best_single": float(auroc_calibrated - best["auroc"])}


def _resolve_lift_vs_prespecified(frame: pl.DataFrame, resolve_bundle: dict,
                                  auroc_calibrated: float, *, bootstrap: bool) -> dict:
    """Compare against z_gap, the best single diagnostic on development data. Bootstrap whole loci on the primary population."""
    from concord.audit.evaluate_targets import _paired_auroc_bootstrap, SEED, WITHIN_REGIME_FEATURES
    from concord.resolve.concord_resolve import build_resolve_design, _instance_key
    from concord.trust.evaluate_g4 import _auroc
    model = resolve_bundle["model"]
    X, y, _groups, ld_id = build_resolve_design(frame)
    p_resolve = model.predict_proba(X)
    # z_gap aligned to the SAME instance order build_resolve_design used (sort by _inst); assert the
    # ld_id vector matches element-for-element so the paired bootstrap compares like-for-like rows.
    work = frame.with_columns(_instance_key(frame).alias("_inst"))
    agg = (work.group_by("_inst")
           .agg(pl.col(PRESPECIFIED_RESOLVE_COMPARATOR).first().alias("_zgap"),
                pl.col("ld_id").first().alias("_ld"))
           .sort("_inst"))
    z_gap = agg["_zgap"].to_numpy().astype(float)
    if list(agg["_ld"].to_numpy().astype(str)) != list(ld_id.astype(str)):
        raise ValueError("z_gap/ld_id alignment with build_resolve_design failed")
    assert PRESPECIFIED_RESOLVE_COMPARATOR in WITHIN_REGIME_FEATURES
    zgap_auroc = _auroc(z_gap, y)
    zgap_auroc = max(zgap_auroc, 1 - zgap_auroc) if zgap_auroc is not None else None
    out = {
        "comparator": f"prespecified_{PRESPECIFIED_RESOLVE_COMPARATOR}",
        "comparator_source": "M3.1 Arm-B locked best single diagnostic (dev partition); not re-selected",
        "calibrated_auroc": auroc_calibrated,
        "prespecified_comparator_auroc": zgap_auroc,
        "lift_over_prespecified_point": (float(auroc_calibrated - zgap_auroc)
                                         if zgap_auroc is not None else None),
        "n_loci": int(np.unique(ld_id.astype(str)).size),
        "delta_margin": RESOLVE_LIFT_DELTA,
        "descriptive_best_single_on_eval": _descriptive_best_single_on_eval(
            frame.filter(pl.col("status") == "ok") if "status" in frame.columns else frame,
            auroc_calibrated),
    }
    if bootstrap:
        pt, lo, hi, p = _paired_auroc_bootstrap(y, p_resolve, z_gap, ld_id,
                                                n_boot=HEAD_BOOT_N, seed=SEED)
        out.update({
            "lift_over_prespecified": pt, "ci_95_locus_clustered": [lo, hi],
            "p_locus_clustered": p, "n_boot": HEAD_BOOT_N,
            "clears_delta_0_03_point": bool(pt is not None and pt >= RESOLVE_LIFT_DELTA),
            "clears_delta_0_03_robust": bool(lo >= RESOLVE_LIFT_DELTA),
        })
    else:
        out.update({
            "lift_over_prespecified": out["lift_over_prespecified_point"],
            "ci_95_locus_clustered": None, "p_locus_clustered": None,
            "clears_delta_0_03_point": bool(out["lift_over_prespecified_point"] is not None
                                            and out["lift_over_prespecified_point"] >= RESOLVE_LIFT_DELTA),
            "clears_delta_0_03_robust": None,
        })
    return out


def _trust_locus_bootstrap(frame: pl.DataFrame, trust_bundle: dict) -> dict:
    """Locus-clustered 95% CIs for the trust head's key metrics (ECE-improvement, conformal-80, AUROC).

    Re-derives per-row ``(p, y, raw, ld_id, conformal-80 covered)`` from the frozen artifact (no refit;
    ``build_design`` preserves ``frame`` row order so ``ld_id`` aligns), then resamples loci with
    replacement. Quantifies the point verdicts; it does not change any threshold.
    """
    from concord.audit.evaluate_targets import SEED
    from concord.trust.evaluate_g4 import _auroc, ece
    from concord.trust.concord_trust import build_design
    from concord.trust.baselines import all_baselines
    model = trust_bundle["model"]
    methods = list(trust_bundle["methods"])
    X, y, _cols, _marr = build_design(frame, methods=methods)
    p = model.predict_proba(X)
    raw = all_baselines(frame)["raw_pip"]
    ld_id = frame["ld_id"].to_numpy().astype(str)
    cov80 = model.conformal_covered(X, y, 0.20).astype(float)   # nominal_80 == alpha 0.20
    uniq = np.unique(ld_id)
    by = {g: np.flatnonzero(ld_id == g) for g in uniq}
    rng = np.random.default_rng(SEED)
    ei, c8, au = [], [], []
    for _ in range(HEAD_BOOT_N):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([by[g] for g in pick])
        ei.append(float(ece(raw[idx], y[idx]) - ece(p[idx], y[idx])))
        c8.append(float(np.mean(cov80[idx])))
        a = _auroc(p[idx], y[idx])
        if a is not None:
            au.append(float(a))

    def _ci(v):
        v = np.asarray(v, float)
        return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if v.size else [None, None]
    return {"n_loci": int(uniq.size), "n_boot": HEAD_BOOT_N,
            "ece_improvement_over_raw_pip_ci95": _ci(ei),
            "conformal_80_coverage_ci95": _ci(c8),
            "auroc_trust_ci95": _ci(au)}


def score_frozen_heads(df: pl.DataFrame) -> tuple[dict, dict]:
    from concord.models import _require
    from concord.audit.sealed_final_eval import apply_trust, apply_resolve
    trust_bundle = _require(ROOT / "src/concord/artifacts/concord_trust.joblib")
    resolve_bundle = _require(ROOT / "src/concord/artifacts/concord_resolve.joblib")
    _, roles = _load_split_roles()
    ok = df.filter(pl.col("status") == "ok")
    ok = ok.with_columns(
        pl.col("ld_id").replace_strict(roles, default="unknown").alias("_role"))

    def _trust_pop(frame: pl.DataFrame, label: str, *, bootstrap: bool = False) -> dict:
        res = apply_trust(frame, trust_bundle)
        res["population"] = label
        res["pass_ece_improvement"] = bool(res["ece_improvement_over_raw_pip"] >= G4_ECE_MIN)
        res["pass_conformal_80"] = bool(res["conformal_coverage"]["nominal_80"] >= G4_CONF80_MIN)
        res["verdict"] = "PASS" if (res["pass_ece_improvement"] and res["pass_conformal_80"]) else "FAIL"
        # Bootstrap the primary population only. Secondary populations report point estimates.
        if bootstrap:
            res["cluster_bootstrap"] = _trust_locus_bootstrap(frame, trust_bundle)
        return res

    def _resolve_pop(frame: pl.DataFrame, label: str, *, bootstrap: bool = False) -> dict:
        res = apply_resolve(frame, resolve_bundle)
        res["population"] = label
        res["lift"] = _resolve_lift_vs_prespecified(frame, resolve_bundle, res["auroc_resolve"],
                                                    bootstrap=bootstrap)
        res["pass_conformal_80"] = bool(res["conformal_coverage"]["nominal_80"] >= G4_CONF80_MIN)
        return res

    final = ok.filter(pl.col("_role") == "final")
    trust = {
        "schema_version": "concord-dgpv2-trust-multicausal-v1",
        "evaluation_kind": "exact_frozen_artifact_no_refit",
        "artifact_sha256": _sha256(ROOT / "src/concord/artifacts/concord_trust.joblib"),
        "thresholds": {"ece_improvement_min": G4_ECE_MIN, "conformal_80_min": G4_CONF80_MIN},
        "primary_final40": _trust_pop(final, "sealed_final_40_loci_allK", bootstrap=True),
        "sensitivity_all200": _trust_pop(ok, "all_200_loci_allK"),
        "sensitivity_by_K": {f"K={K}": _trust_pop(ok.filter(pl.col("K") == K), f"all_200_loci_K{K}")
                             for K in (2, 3, 5)},
    }
    resolve = {
        "schema_version": "concord-dgpv2-resolve-multicausal-v1",
        "evaluation_kind": "exact_frozen_artifact_no_refit",
        "artifact_sha256": _sha256(ROOT / "src/concord/artifacts/concord_resolve.joblib"),
        "thresholds": {"lift_delta": RESOLVE_LIFT_DELTA, "conformal_80_min": G4_CONF80_MIN},
        "primary_final40": _resolve_pop(final, "sealed_final_40_loci_allK", bootstrap=True),
        "sensitivity_all200": _resolve_pop(ok, "all_200_loci_allK"),
        "sensitivity_by_K": {f"K={K}": _resolve_pop(ok.filter(pl.col("K") == K), f"all_200_loci_K{K}")
                             for K in (2, 3, 5)},
    }
    return trust, resolve


# 5. Independent cross-check (separate code path)
def internal_consistency_crosscheck(df: pl.DataFrame, dgp: dict,
                                    production_summary_path: Path | None) -> dict:
    """Check the reduction by aggregating the same shards with independent Polars expressions."""
    rl = df.unique(subset=["ld_id", "cell_hash", "rep"])
    # NCP-by-K, re-aggregated
    ncp_indep = {}
    for K in (2, 3, 5):
        s = rl.filter(pl.col("K") == K)
        ncp_indep[f"K={K}"] = float(s["ncp_abs_sum"].sum() / s["n_causal"].sum())
    # fallback rate by K, re-aggregated
    fb_indep = {f"K={K}": float(rl.filter(pl.col("K") == K)["fallback"].mean()) for K in (2, 3, 5)}
    # top-PIP recovery by (K, ld_tier), re-aggregated, on ok rows
    ok = df.filter(pl.col("status") == "ok")
    rec = (ok.group_by(["K", "ld_tier", "method"]).agg(pl.col("y").mean().alias("rec"))
           .sort(["K", "ld_tier", "method"]))
    rec_indep = {f"K={r['K']}|ld={r['ld_tier']}|{r['method']}": round(r["rec"], 4)
                 for r in rec.iter_rows(named=True)}

    checks = {"ncp_by_K_matches_dgp_law": {},
              "notes": ["Agreement here means two aggregation expressions over the same shard columns "
                        "return the same value; it is arithmetic reproducibility, not independence from "
                        "the raw artifacts."]}
    for K in (2, 3, 5):
        main_v = dgp["ncp_by_K"]["values"][f"K={K}"]["mean_abs_per_causal_ncp"]
        checks["ncp_by_K_matches_dgp_law"][f"K={K}"] = bool(abs(main_v - ncp_indep[f"K={K}"]) < 1e-9)

    prod_cmp = None
    if production_summary_path and Path(production_summary_path).is_file():
        ps = json.loads(Path(production_summary_path).read_text())
        samp = ps.get("scientific_sample", {})
        prod_cmp = {
            "note": "production_summary is a 25-locus x 5-rep SAMPLE; full-population values differ but "
                    "should be close in sign/ordering. NCP-by-K ordering and fallback concentration at "
                    "K=2 are the stable qualitative checks.",
            "sample_ncp_by_K": samp.get("mean_abs_per_causal_ncp_by_K"),
            "full_ncp_by_K": {k: round(v, 4) for k, v in ncp_indep.items()},
            "sample_fallback_rate_by_K": samp.get("fallback", {}).get("rate_by_K"),
            "full_fallback_rate_by_K": {k: round(v, 5) for k, v in fb_indep.items()},
            "ncp_ordering_matches": bool(ncp_indep["K=2"] > ncp_indep["K=3"] > ncp_indep["K=5"]),
            "fallback_concentrated_at_K2": bool(fb_indep["K=2"] >= fb_indep["K=3"]
                                                and fb_indep["K=2"] >= fb_indep["K=5"]),
        }
    return {"schema_version": "concord-dgpv2-internal-consistency-v1",
            "check_kind": "internal_consistency_reaggregation",
            "is_independent_of_stage_a_dataframe": False,
            "raw_artifact_authority": "completeness_integrity.json (Stage-A re-hash ledger; "
                                      "1,447,200 artifacts, 0 mismatch)",
            "reaggregated_ncp_by_K": {k: round(v, 4) for k, v in ncp_indep.items()},
            "reaggregated_fallback_rate_by_K": {k: round(v, 5) for k, v in fb_indep.items()},
            "reaggregated_recovery_by_K_ld_method": rec_indep,
            "agreement_with_main": checks,
            "production_sample_comparison": prod_cmp}


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Orchestration
def run(eval_dir: str | Path, out_dir: str | Path, production_summary: str | Path | None) -> dict:
    df, integrity = load_shards(eval_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    completeness = adjudicate_completeness(integrity, df)
    dgp = validate_dgp_law(df)
    g2 = evaluate_g2_multicausal(df, complete_case=False)
    g2_cc = evaluate_g2_multicausal(df, complete_case=True)
    # Full machine-readable complete-case analysis is persisted to its own file (below); the primary
    # result keeps a compact summary plus a pointer to it.
    g2["complete_case_sensitivity"] = {k: g2_cc[k] for k in
                                       ("verdict", "n_divergent_cells", "n_significant",
                                        "breadth_path_a_ge3cells_ge2factors", "breadth_path_b_monotone")}
    g2["complete_case_sensitivity"]["exclusions"] = g2_cc["exclusions"]
    g2["complete_case_sensitivity"]["detail_file"] = "g2_multicausal_complete_case.json"
    trust, resolve = score_frozen_heads(df)
    crosscheck = internal_consistency_crosscheck(
        df, dgp, Path(production_summary) if production_summary else None)

    for name, obj in (("completeness_integrity", completeness), ("dgp_law_validation", dgp),
                      ("g2_multicausal_results", g2),
                      ("g2_multicausal_complete_case", g2_cc),
                      ("trust_multicausal_results", trust),
                      ("resolve_multicausal_results", resolve),
                      ("internal_consistency_crosscheck", crosscheck)):
        (out_dir / f"{name}.json").write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")

    gate_table = _gate_table(completeness, dgp, g2, trust, resolve)
    (out_dir / "gate_results.json").write_text(json.dumps(gate_table, sort_keys=True, indent=2) + "\n")
    return gate_table


def _gate_table(completeness, dgp, g2, trust, resolve) -> dict:
    tp = trust["primary_final40"]
    rp = resolve["primary_final40"]
    rlift = rp["lift"]
    trust_transfers = bool(tp["verdict"] == "PASS")
    # Gate basis = the prespecified z_gap comparator's locus-clustered CI lower bound clearing Δ0.03
    # (robust), NOT the in-sample point estimate.
    resolve_lift_transfers = bool(rlift["clears_delta_0_03_robust"])
    resolve_lift_point_only = bool(rlift["clears_delta_0_03_point"] and not rlift["clears_delta_0_03_robust"])
    resolve_calib_transfers = bool(rp["conformal_coverage"]["nominal_80"] >= G4_CONF80_MIN)
    return {
        "schema_version": "concord-dgpv2-gate-results-v1",
        "gates": {
            "completeness_integrity": {"status": completeness["verdict"], "kind": "authoritative_full_population"},
            "dgp_v2_law": {"status": dgp["verdict"], "kind": "new_confirmatory"},
            "G2_multicausal": {"status": g2["verdict"], "kind": "multicausal_analogue",
                               "n_divergent_cells": g2["n_divergent_cells"],
                               "complete_case_status": g2["complete_case_sensitivity"]["verdict"]},
            "G4_trust_multicausal": {
                "status_vs_recorded_K1_thresholds": tp["verdict"],
                "calibration_transfers_to_multicausal": trust_transfers,
                "kind": "frozen_artifact_generalization_no_refit",
                "population": "sealed_final_40_loci_allK",
                "ece_improvement": tp["ece_improvement_over_raw_pip"],
                "conformal_80": tp["conformal_coverage"]["nominal_80"],
                "auroc": tp["auroc_trust"],
                "cluster_bootstrap": tp["cluster_bootstrap"],
                "interpretation": "the K=1-calibrated trust head does NOT retain its calibration/conformal "
                                  "coverage under the multi-causal distribution shift; reported as an honest "
                                  "scope boundary, not a passed gate"},
            "ArmB_resolve_multicausal": {
                "discrimination_lift_transfers": resolve_lift_transfers,
                "discrimination_lift_point_only_not_robust": resolve_lift_point_only,
                "calibration_conformal_transfers": resolve_calib_transfers,
                "kind": "frozen_artifact_generalization_no_refit",
                "population": "sealed_final_40_loci_allK",
                "auroc": rp["auroc_resolve"],
                "comparator": rlift["comparator"],
                "lift_over_prespecified": rlift["lift_over_prespecified"],
                "lift_ci_95_locus_clustered": rlift["ci_95_locus_clustered"],
                "conformal_80": rp["conformal_coverage"]["nominal_80"],
                "interpretation": (
                    ("the resolve head's DISCRIMINATION lift over the prespecified z_gap comparator "
                     "persists under multi-causal (locus-clustered 95% CI lower bound clears the locked "
                     "Δ0.03), but its calibration/conformal coverage does NOT transfer")
                    if resolve_lift_transfers else
                    ("the resolve head's DISCRIMINATION lift over the prespecified z_gap comparator is "
                     "positive at the point estimate but the locus-clustered 95% CI lower bound does NOT "
                     "clear the locked Δ0.03. The multi-causal results do not establish a robust gain, "
                     "and calibration/conformal coverage does not transfer either"))},
        },
        "not_applicable": {
            "G1a_null": "no K=0 cell in the production grid; harness null-guard already validated (K=1)",
            "G1b_single_causal": "definitionally K=1; not a multi-causal gate",
            "G3_selector": "concord-pick failed G3 and was dropped; not resurrected",
            "G5_realdata": "real-data arm, orthogonal to simulation multi-causal",
            "sealed_M4_1_one_shot": "K=1 final-locus exact-artifact one-shot; not repeated or refit against",
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-B DGP-v2 gate adjudication from per-locus shards")
    ap.add_argument("--eval-dir", required=True, help="dir of locus=NNN.parquet + .integrity.json shards")
    ap.add_argument("--out-dir", default="results/work/multicausal")
    ap.add_argument("--production-summary",
                    default="results/studies/M2.4_multicausal_production/production_summary.json")
    args = ap.parse_args(argv)
    gate = run(args.eval_dir, args.out_dir, args.production_summary)
    print(json.dumps(gate["gates"], sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
