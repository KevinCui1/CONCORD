"""Reduce multi-causal replicates to per-locus counts and scores using the frozen models."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from concord.features.allowlist import ALLOWLIST_VERSION, model_features
from concord.features.diagnostics import RFeatures, r_only_features, rep_features
from concord.harness.gates import CS_COVERAGE_LEVEL, causal_covered, cs_union_indices
from concord.harness.locus_bundle import read_locus_bundle
from workflow.cluster.campaign import read_campaign
from concord.methods.base import CredibleSet, FineMapResult

SHARD_SCHEMA_VERSION = "concord-dgpv2-eval-shard-v1"
INTEGRITY_SCHEMA_VERSION = "concord-dgpv2-eval-integrity-v1"
# Columns that mirror trust/build_trust_table.TRUST_META so the frozen heads score with no refit.
TRUST_META = ("ld_id", "chrom", "ld_tier", "tau2_factor", "cell_hash", "rep", "method",
              "top_pip", "y", "top_in_good_cs", "n_samples", "allowlist_version")


def _bp_bounds_from_locus_id(locus_id: str) -> tuple[int, int, int]:
    """Parse ``chrN_start_end`` -> (chrom, bp_start, bp_end); the window bounds used at train time."""
    head, start, end = locus_id.rsplit("_", 2)
    return int(head[3:]), int(start), int(end)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _stable_ids_sha256(variant_ids: list[str]) -> str:
    """Mirror harness.io_intermediates._stable_ids_sha256 (stable-ID binding of the diag sidecar)."""
    payload = json.dumps(variant_ids, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _top_pip_outcome(pip: np.ndarray, credible_sets, causal_idx: set[int]) -> tuple[float, int, int, bool]:
    """Return the maximum PIP, first maximizing index, recovery and credible-set indicator."""
    top = int(np.argmax(pip))
    top_pip = float(pip[top])
    y = int(top in causal_idx)
    good = any(top in {int(i) for i in cs.indices} and cs.passes_native_threshold
               for cs in credible_sets)
    return top_pip, top, y, good


def _high_pip_counts(pip: np.ndarray, causal_idx: set[int], level: float) -> tuple[int, int]:
    """Count all calls above the threshold and those that are noncausal."""
    high = np.flatnonzero(pip >= level)
    n_high = int(high.size)
    n_false = int(sum(1 for i in high.tolist() if i not in causal_idx))
    return n_high, n_false


def _reconstruct_from_frames(methods_df: pl.DataFrame, meta: dict) -> dict[str, FineMapResult]:
    """Reconstruct method results from per-variant and credible-set records."""
    out: dict[str, FineMapResult] = {}
    for name, m in meta.items():
        sub = methods_df.filter(pl.col("method") == name).sort("variant_index")
        css = [CredibleSet(indices=np.asarray(cs["indices"], dtype=int),
                           coverage_level=cs["coverage_level"],
                           purity_min_abs_corr=cs["purity_min_abs_corr"],
                           passes_native_threshold=cs["passes_native_threshold"])
               for cs in m["credible_sets"]]
        out[name] = FineMapResult(
            method=name, pip=sub["pip"].to_numpy(), credible_sets=css,
            converged=m["converged"], status=m["status"], runtime_s=m["runtime_s"])
    return out


def _process_rep(cell_dir: Path, cell_hash: str, rep: int, *, tier: str, K: int,
                 tau2_factor: float, n_samples: float, locus_id: str, chrom: int,
                 R_fit: np.ndarray, maf_fit: np.ndarray, rf: RFeatures, n_var: int,
                 methods: tuple[str, ...], feat_names: list[str],
                 recorded: dict[str, str]) -> dict:
    """Read one replicate's 4 artifacts once each, verify integrity, and emit its method rows.

    ``recorded`` maps ``cell=<hash>/<file>`` -> sha256 from the locus completion marker. Returns a
    dict with ``rows`` (method-grain), ``hash_ok`` / ``hash_bad`` (per-file integrity), and ``error``.
    """
    prefix = f"cell={cell_hash}"
    files = {
        "sim": f"{rep}.parquet", "methods": f"{rep}.methods.parquet",
        "meta": f"{rep}.methods_meta.json", "diag": f"{rep}.diag.json",
    }
    raw: dict[str, bytes] = {}
    hash_ok, hash_bad = 0, []
    for kind, fname in files.items():
        b = (cell_dir / fname).read_bytes()          # the single read of each artifact
        raw[kind] = b
        rel = f"{prefix}/{fname}"
        if rel in recorded:
            if _sha256_bytes(b) == recorded[rel]:
                hash_ok += 1
            else:
                hash_bad.append(rel)

    sim = pl.read_parquet(io.BytesIO(raw["sim"]))
    methods_df = pl.read_parquet(io.BytesIO(raw["methods"]))
    meta = json.loads(raw["meta"])
    diag = json.loads(raw["diag"])

    vids = sim["variant_id"].to_list()
    is_causal = sim["is_causal"].to_numpy()
    causal_pos = np.flatnonzero(is_causal).tolist()
    # DGP-v2 sidecar checksum bindings (mirrors io_intermediates.read_replicate_diag validate=True).
    binding_ok = (
        diag["parquet_sha256"] == _sha256_bytes(raw["sim"])
        and diag["variant_ids_sha256"] == _stable_ids_sha256(vids)
        and [int(i) for i in diag["causal_indices"]] == causal_pos
        and list(diag["causal_variant_ids"]) == [vids[i] for i in causal_pos]
        and diag["cell_hash"] == cell_hash and int(diag["rep"]) == rep
    )
    if set(meta) != set(methods):
        return {"rows": [], "hash_ok": hash_ok, "hash_bad": hash_bad,
                "error": f"{cell_hash}/{rep}: method membership mismatch", "binding_ok": binding_ok}
    for m in methods:                                # stable-ID alignment of every method block
        sub = methods_df.filter(pl.col("method") == m)
        if sub.height != n_var or sub["variant_id"].to_list() != vids:
            return {"rows": [], "hash_ok": hash_ok, "hash_bad": hash_bad,
                    "error": f"{cell_hash}/{rep}/{m}: stable-ID/row alignment mismatch",
                    "binding_ok": binding_ok}

    z = sim["z"].to_numpy()
    causal = set(causal_pos)
    feats = rep_features(z, R_fit, maf_fit, n_samples, rf)

    signs = np.asarray(diag["signs"], dtype=float)
    ncp = np.abs(np.asarray(diag["per_causal_ncp"], dtype=float))
    ld_summ = diag.get("causal_pair_ld_summary") or {}
    dgp_cols = {
        "K": K, "n_causal": int(len(diag["causal_indices"])),
        "fallback": bool(diag["scaling_fallback"]),
        "fallback_reason": diag["fallback_reason"] if diag["fallback_reason"] else "",
        "vg_target": float(diag["vg_target"]), "realized_vg": float(diag["realized_vg"]),
        "quad_form_sRs": float(diag["quad_form_sRs"]), "magnitude": float(diag["magnitude"]),
        "norm_cap": float(diag["norm_cap"]),
        "signs_pos": int(np.sum(signs > 0)), "signs_n": int(signs.size),
        "ncp_abs_sum": float(np.sum(ncp)), "ncp_abs_max": float(np.max(ncp)) if ncp.size else float("nan"),
        "causal_pair_max_abs_r": float(ld_summ.get("max_abs_r", float("nan"))),
        "causal_pair_mean_abs_r": float(ld_summ.get("mean_abs_r", float("nan"))),
        "tau2": float(diag["tau2"]),
    }

    res = _reconstruct_from_frames(methods_df, meta)
    rows = []
    for m in methods:
        r = res[m]
        row = {name: float(feats[name]) for name in feat_names}
        row.update({"ld_id": locus_id, "chrom": chrom, "ld_tier": tier,
                    "tau2_factor": tau2_factor, "cell_hash": cell_hash, "rep": rep,
                    "method": m, "n_samples": n_samples, "allowlist_version": ALLOWLIST_VERSION,
                    "status": r.status, **dgp_cols})
        if r.status == "ok":
            pip = np.asarray(r.pip, dtype=float)
            top_pip, top_idx, y, good = _top_pip_outcome(pip, r.credible_sets, causal)
            union = cs_union_indices(r, CS_COVERAGE_LEVEL)
            n_high5, n_false5 = _high_pip_counts(pip, causal, 0.5)
            n_high9, n_false9 = _high_pip_counts(pip, causal, 0.9)
            row.update({"top_pip": top_pip, "top_variant_idx": top_idx, "y": y,
                        "top_in_good_cs": good, "cs95_covers_any_causal": bool(union & causal),
                        "cs95_covers_all_causal": bool(causal_covered(r, sorted(causal))),
                        "cs95_union_size": int(len(union)),
                        "n_pip_ge_0_5": n_high5, "n_false_pip_ge_0_5": n_false5,
                        "n_pip_ge_0_9": n_high9, "n_false_pip_ge_0_9": n_false9,
                        "mean_pip": float(np.mean(pip)) if pip.size else 0.0,
                        "max_pip": float(np.max(pip)) if pip.size else 0.0})
        else:
            row.update({"top_pip": None, "top_variant_idx": None, "y": None, "top_in_good_cs": None,
                        "cs95_covers_any_causal": None, "cs95_covers_all_causal": None,
                        "cs95_union_size": None, "n_pip_ge_0_5": None, "n_false_pip_ge_0_5": None,
                        "n_pip_ge_0_9": None, "n_false_pip_ge_0_9": None, "mean_pip": None,
                        "max_pip": None})
        rows.append(row)
    return {"rows": rows, "hash_ok": hash_ok, "hash_bad": hash_bad,
            "error": None if binding_ok else f"{cell_hash}/{rep}: diag checksum binding failed",
            "binding_ok": binding_ok}


def evaluate_locus(
    campaign_path: str | Path, bundle_root: str | Path, results_root: str | Path,
    index: int, *, reps: int | None = None, workers: int = 12,
) -> tuple[pl.DataFrame, dict]:
    """Read one locus's full grid and return (per-(cell,rep,method) shard, integrity report)."""
    campaign = read_campaign(campaign_path)
    ref = campaign.bundle_ref(index)
    locus_id = str(ref["locus_id"])
    reps = int(campaign.document["n_reps"]) if reps is None else int(reps)
    methods = tuple(sorted(campaign.document["methods"]))
    run_id = campaign.run_id

    bundle = read_locus_bundle(Path(bundle_root) / str(ref["relative_path"]), mmap=True)
    n_var = bundle.n_variants
    chrom, bp_start, bp_end = _bp_bounds_from_locus_id(locus_id)
    locus_meta = {"bp_start": bp_start, "bp_end": bp_end, "chrom": chrom}

    locus_dir = Path(results_root) / "concord" / run_id / f"locus={index:03d}"
    errors: list[str] = []

    completion = json.loads((locus_dir / "locus.complete.json").read_text(encoding="utf-8"))
    recorded: dict[str, str] = dict(completion.get("artifacts", {}))
    if completion.get("status") != "complete":
        errors.append("completion marker status is not 'complete'")
    if str(completion.get("run_id")) != run_id:
        errors.append("completion marker run_id mismatch")
    if str(completion.get("campaign_sha256")) != campaign.campaign_sha256:
        errors.append("completion marker not bound to this campaign")
    if str(completion.get("bundle_sha256")) != bundle.bundle_sha256:
        errors.append("completion marker not bound to this bundle")

    # Cache R_fit + R-only features per tier (shared across the 4 tau2 cells and 50 reps).
    tier_rf: dict[str, tuple[np.ndarray, np.ndarray, RFeatures]] = {}
    for tier, R_fit in bundle.R_fit_by_tier.items():
        R_fit = np.asarray(R_fit, dtype=float)
        maf_fit = np.asarray(bundle.maf_gen, dtype=float)   # bundle policy: reuse_maf_gen_all_tiers
        tier_rf[tier] = (R_fit, maf_fit, r_only_features(R_fit, locus_meta, maf_fit))

    feat_names = model_features()
    cell_dirs = sorted(locus_dir.glob("cell=*"))
    tasks = []
    manifest_hash_ok, manifest_hash_bad = 0, []
    for cdir in cell_dirs:
        man_bytes = (cdir / "manifest.json").read_bytes()
        rel = f"{cdir.name}/manifest.json"
        if rel in recorded:
            if _sha256_bytes(man_bytes) == recorded[rel]:
                manifest_hash_ok += 1
            else:
                manifest_hash_bad.append(rel)
        man = json.loads(man_bytes)
        cell_hash = cdir.name.removeprefix("cell=")
        tier = str(man["ld_tier"])
        if int(man["n_variants"]) != n_var:
            errors.append(f"n_variants mismatch at {cell_hash}: {man['n_variants']} != {n_var}")
            continue
        if tier not in tier_rf:
            errors.append(f"unknown ld_tier {tier!r} at {cell_hash}")
            continue
        R_fit, maf_fit, rf = tier_rf[tier]
        for rep in range(reps):
            tasks.append(dict(cell_dir=cdir, cell_hash=cell_hash, rep=rep, tier=tier,
                              K=int(man["K"]), tau2_factor=float(man["tau2_factor"]),
                              n_samples=float(man["n_samples"]), locus_id=locus_id, chrom=chrom,
                              R_fit=R_fit, maf_fit=maf_fit, rf=rf, n_var=n_var, methods=methods,
                              feat_names=feat_names, recorded=recorded))

    rows: list[dict] = []
    file_hash_ok, file_hash_bad, binding_ok_count, reps_seen = 0, [], 0, 0

    def _run(t):
        return _process_rep(**t)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for out in pool.map(_run, tasks):
            reps_seen += 1
            file_hash_ok += out["hash_ok"]
            file_hash_bad.extend(out["hash_bad"])
            binding_ok_count += int(out["binding_ok"])
            if out["error"]:
                errors.append(out["error"])
            rows.extend(out["rows"])

    shard = pl.DataFrame(rows) if rows else pl.DataFrame()
    expected_cells = int(campaign.document["expected"]["cells_per_locus"])
    expected_reps = len(cell_dirs) * reps
    total_hash_checked = file_hash_ok + len(file_hash_bad) + manifest_hash_ok + len(manifest_hash_bad)
    integrity = {
        "n_recorded_artifacts": len(recorded),
        "n_rehashed": total_hash_checked,
        "n_mismatch": len(file_hash_bad) + len(manifest_hash_bad),
        "mismatches": sorted(file_hash_bad + manifest_hash_bad)[:32],
        "diag_binding_ok": binding_ok_count,
    }
    report = {
        "schema_version": INTEGRITY_SCHEMA_VERSION,
        "run_id": run_id, "index": int(index), "locus_id": locus_id,
        "campaign_sha256": campaign.campaign_sha256, "bundle_sha256": bundle.bundle_sha256,
        "n_variants": int(n_var), "n_cells": len(cell_dirs), "expected_cells": expected_cells,
        "reps_per_cell": reps, "expected_replicates": expected_reps, "replicates_read": reps_seen,
        "n_method_rows": int(shard.height), "completion_marker_present": True,
        "integrity": integrity, "errors": errors,
        "complete_and_clean": bool(
            not errors and reps_seen == expected_reps and len(cell_dirs) == expected_cells
            and integrity["n_mismatch"] == 0
            and integrity["n_rehashed"] == integrity["n_recorded_artifacts"]),
    }
    return shard, report


def _write_outputs(out_dir: Path, index: int, shard: pl.DataFrame, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"locus={index:03d}"
    if shard.height:
        shard.write_parquet(out_dir / f"{stem}.parquet")
    (out_dir / f"{stem}.integrity.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def locus_index(n_bundles: int) -> int:
    raw = os.environ.get("JOB_COMPLETION_INDEX")
    if raw is None:
        raise SystemExit("JOB_COMPLETION_INDEX is unset and --locus-index not provided")
    idx = int(raw)
    if not 0 <= idx < n_bundles:
        raise SystemExit(f"locus index {idx} out of range [0,{n_bundles})")
    return idx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-A per-locus read-back of a finished DGP-v2 campaign")
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--bundle-root", required=True)
    ap.add_argument("--results-root", required=True, help="dir containing concord/<run_id>/locus=NNN")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--locus-index", type=int, default=None,
                    help="locus index; defaults to JOB_COMPLETION_INDEX for an Indexed Job")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)

    campaign = read_campaign(args.campaign)
    index = args.locus_index if args.locus_index is not None else locus_index(len(campaign.bundle_refs))
    shard, report = evaluate_locus(
        args.campaign, args.bundle_root, args.results_root, index,
        reps=args.reps, workers=args.workers)
    _write_outputs(Path(args.out_dir), index, shard, report)
    print(json.dumps({"index": index, "locus_id": report["locus_id"],
                      "n_method_rows": report["n_method_rows"],
                      "replicates_read": report["replicates_read"],
                      "complete_and_clean": report["complete_and_clean"],
                      "integrity_mismatch": report["integrity"]["n_mismatch"],
                      "n_errors": len(report["errors"])}, sort_keys=True))
    # Exit 0 once the shard + integrity report are durably written: a completeness/integrity FINDING
    # is DATA the reduce stage adjudicates, not a process failure. Non-zero is reserved for genuine
    # read/crash failures (which raise before this point). The Job reaching 200/200 therefore means
    # "all 200 shards written", and the reduce stage reads the integrity JSONs to adjudicate.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
