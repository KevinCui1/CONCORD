"""Reproduce Pan-UKBB retention using the original returned runs and stored-order tie ranks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from concord.models import (_quiet_sklearn, MANIFEST, RESOLVE_ARTIFACT, TRUST_ARTIFACT,
                            load_resolve, load_trust)
from concord.trust.concord_trust import TOP_PIP_COL, design_columns

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "results/realdata/realdata_method_rows.parquet"
OUT_JSON = ROOT / "results/work/g5_results.json"
OUT_PRED = ROOT / "results/work/realdata_predictions.parquet"

P90 = 0.9


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _auroc(y, s):
    """Historical retention statistic. Equal scores follow the original row order."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, float); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _real_trust_X(rows: pl.DataFrame, feat_names: list[str], methods: list[str]) -> np.ndarray:
    """Build the trust design matrix for real rows in the EXACT trained column order."""
    cols = design_columns(feat_names, methods)
    method_arr = rows["method"].to_numpy().astype(str)
    blocks = [rows.select(feat_names).to_numpy().astype(float),
              rows.select(TOP_PIP_COL).to_numpy().astype(float)]
    blocks.append(np.column_stack([(method_arr == m).astype(float) for m in sorted(methods)]))
    X = np.hstack(blocks)
    assert X.shape[1] == len(cols)
    return X


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", default=str(ROWS))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--predictions", type=Path, default=OUT_PRED)
    args = ap.parse_args()

    rows = pl.read_parquet(args.rows).filter(pl.col("ok"))
    trust_loaded = load_trust()
    resolve_loaded = load_resolve()
    trust, resolve = trust_loaded.model, resolve_loaded.model
    methods = trust_loaded.methods
    feat_names = trust_loaded.feature_names
    if sorted(rows["method"].unique().to_list()) != methods:
        raise ValueError("real-data method set does not match shipped trust artifact")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recorded_hashes = manifest["artifact_sha256"]
    actual_hashes = {TRUST_ARTIFACT.name: _sha256(TRUST_ARTIFACT),
                     RESOLVE_ARTIFACT.name: _sha256(RESOLVE_ARTIFACT)}
    if actual_hashes != recorded_hashes:
        raise ValueError("shipped artifact hashes do not match model_manifest.json")

    # Apply concord-trust to every real method row.
    Xreal = _real_trust_X(rows, feat_names, methods)
    with _quiet_sklearn():
        trust_score = trust.predict_proba(Xreal)
        c0_80, c1_80 = trust.conformal_sets(Xreal, 0.20)
    rows = rows.with_columns([
        pl.Series("trust_score", trust_score),
        pl.Series("trust_set80_contains_causal", c1_80),
        pl.Series("trust_set80_singleton_causal", c1_80 & ~c0_80),
    ])

    loc = rows.unique(subset=["trait", "prefix", "ld_tier"], keep="first").sort(["trait", "prefix", "ld_tier"])
    Xloc = loc.select(resolve_loaded.feature_names).to_numpy().astype(float)
    with _quiet_sklearn():
        resolvability = resolve.predict_proba(Xloc)
        rc0, rc1 = resolve.conformal_sets(Xloc, 0.20)
    loc = loc.select(["trait", "prefix", "ld_tier"]).with_columns([
        pl.Series("resolvability", resolvability),
        pl.Series("resolve_set80_singleton_resolvable", rc1 & ~rc0),
    ])
    rows = rows.join(loc, on=["trait", "prefix", "ld_tier"], how="left")

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(args.predictions)

    # Consistency metrics.
    res: dict = {"data_source": "Pan-UKBB EUR (s3://pan-ukb-us-east-1)",
                 "framing": "limited consistency only; not coverage, accuracy, or causal recovery",
                 "artifact_evaluation": {"kind": "exact_shipped_artifacts_on_unlabelled_real_data",
                                         "artifact_sha256": actual_hashes,
                                         "simulation_training_scope": manifest["training_table"]["scope"],
                                         "frozen_split_manifest_sha256":
                                             manifest["frozen_split"]["manifest_sha256"],
                                         "sealed_final_loci_used": False},
                 "n_method_rows": rows.height,
                 "traits": sorted(rows["trait"].unique().to_list()),
                 "n_loci_total": rows.select(["trait", "prefix"]).unique().height}

    # (b) cross-method top-PIP agreement per (trait, prefix, ld_tier)
    agree = (rows.group_by(["trait", "prefix", "ld_tier"])
             .agg(pl.struct(["top_idx"]).len().alias("nm"),
                  pl.col("top_idx").n_unique().alias("n_unique_top")))
    agree = agree.with_columns((pl.col("n_unique_top") == 1).alias("all_agree"))
    res["cross_method_topvariant_full_agreement_frac"] = float(agree["all_agree"].mean())
    res["cross_method_topvariant_full_disagreement_frac"] = float((agree["n_unique_top"] == agree["nm"]).mean())

    # CS size by method / tier
    res["cs_size_sum_median_by_method"] = {
        m: float(rows.filter(pl.col("method") == m)["cs_size_sum"].median()) for m in methods}

    # UKBB vs 1000G: per (trait,prefix,method) does the top variant move; trust shift
    piv = (rows.pivot(values=["top_idx", "trust_score"], index=["trait", "prefix", "method"],
                      on="ld_tier", aggregate_function="first"))
    tcols = [c for c in piv.columns if c.startswith("top_idx")]
    if len(tcols) == 2:
        piv = piv.with_columns((pl.col(tcols[0]) == pl.col(tcols[1])).alias("top_same_across_ld"))
        res["ld_mismatch_top_variant_stable_frac"] = float(piv["top_same_across_ld"].mean())

    # (a) RFR consistency: among confident full-N ukbb calls, do retained ones carry higher trust?
    ukbb = rows.filter((pl.col("ld_tier") == "ukbb_highoverlap") & pl.col("rfr_top_pip_full").is_not_null())
    conf = ukbb.filter(pl.col("rfr_top_pip_full") >= P90)
    res["rfr"] = {"n_ukbb_with_probe": ukbb.height,
                  "n_confident_full_p90": conf.height,
                  "n_confident_trait_loci":
                      conf.select(["trait", "prefix"]).unique().height}
    if conf.height >= 10 and conf["rfr_retained_p90"].n_unique() == 2:
        ret = conf["rfr_retained_p90"].to_numpy().astype(int)
        res["rfr"]["trust_auroc_predicts_retention"] = _auroc(ret, conf["trust_score"].to_numpy())
        res["rfr"]["resolvability_auroc_predicts_retention"] = _auroc(ret, conf["resolvability"].to_numpy())
        res["rfr"]["mean_trust_retained"] = float(conf.filter(pl.col("rfr_retained_p90"))["trust_score"].mean())
        res["rfr"]["mean_trust_dropped"] = float(conf.filter(~pl.col("rfr_retained_p90"))["trust_score"].mean())
        res["rfr"]["retention_rate"] = float(ret.mean())

    # heads distributions (sanity)
    res["trust_score_summary"] = {"mean": float(rows["trust_score"].mean()),
                                  "min": float(rows["trust_score"].min()),
                                  "max": float(rows["trust_score"].max())}
    res["resolvability_summary"] = {"mean": float(loc["resolvability"].mean()),
                                    "min": float(loc["resolvability"].min()),
                                    "max": float(loc["resolvability"].max())}

    # Descriptive G5 summary.
    a_ok = res.get("rfr", {}).get("trust_auroc_predicts_retention")
    a_pass = (a_ok is not None and not np.isnan(a_ok) and a_ok >= 0.5) or \
             (res["rfr"].get("mean_trust_retained", 0) >= res["rfr"].get("mean_trust_dropped", 1))
    b_pass = 0.0 < res["cross_method_topvariant_full_agreement_frac"] < 1.0
    res["G5"] = {"framing": "real-data consistency observation for concord-trust and concord-resolve",
                 "criterion_a_heads_track_rfr_stability": bool(a_pass),
                 "criterion_b_cross_method_agreement_nondegenerate": bool(b_pass),
                 "verdict": "PASS" if (a_pass and b_pass) else "PARTIAL/DOCUMENTED",
                 "note": "A failure indicates discordance that must be reported. The FinnGen "
                         "cross-cohort comparison is follow-on work and was not run."}

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\npredictions -> {args.predictions}\nG5 results -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
