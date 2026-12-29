"""Structural reducer for checksum-bound DGP-v2 campaigns.

This reducer inventories completeness, survivorship, statuses, and fallback strata.  It deliberately
does not calculate headline scientific metrics: an incomplete campaign is never promoted into a
training or publication input.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping

import polars as pl

from concord.harness.cell import Cell
from concord.harness.g1_cells import validate_replicate
from concord.harness.io_intermediates import atomic_write_text, read_replicate_diag
from concord.harness.locus_bundle import read_locus_bundle
from workflow.cluster.campaign import CampaignManifest, read_campaign
from workflow.cluster.run_locus import validate_completion

REDUCTION_SCHEMA_VERSION = "concord-campaign-inventory-v1"


def _cell_from_manifest(manifest: Mapping[str, Any]) -> Cell:
    base = {"regime", "K", "beta", "tau2", "n_samples", "n_variants", "base_seed", "ld_id"}
    missing = base - set(manifest)
    if missing:
        raise ValueError(f"cell manifest missing fields: {sorted(missing)}")
    return Cell(
        regime=str(manifest["regime"]), K=int(manifest["K"]), beta=float(manifest["beta"]),
        tau2=float(manifest["tau2"]), n_samples=int(manifest["n_samples"]),
        n_variants=int(manifest["n_variants"]), base_seed=int(manifest["base_seed"]),
        ld_id=str(manifest["ld_id"]), extra={k: v for k, v in manifest.items() if k not in base},
    )


def _stratum_key(diag: Mapping[str, Any]) -> str:
    return "|".join((
        f"K={int(diag['K'])}", f"ld={diag['ld_tier']}", f"tau2={float(diag['tau2']):.17g}",
        f"fallback={str(bool(diag['scaling_fallback'])).lower()}",
    ))


def reduce_campaign(
    campaign: CampaignManifest, *, bundle_root: str | Path, output_root: str | Path,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    bundle_root, output_root = Path(bundle_root), Path(output_root)
    run_dir = output_root / "concord" / campaign.run_id
    errors: list[str] = []
    complete_loci: list[int] = []
    observed_cells: set[str] = set()
    observed_reps = 0
    method_results = 0
    fallback_reps = 0
    strata: Counter[str] = Counter()
    statuses: Counter[str] = Counter()

    expected_locus_dirs = {f"locus={int(ref['index']):03d}" for ref in campaign.bundle_refs}
    if run_dir.exists():
        extras = {p.name for p in run_dir.glob("locus=*") if p.is_dir()} - expected_locus_dirs
        if extras:
            errors.append(f"unexpected locus directories: {sorted(extras)}")

    for ref in campaign.bundle_refs:
        index = int(ref["index"])
        locus_dir = run_dir / f"locus={index:03d}"
        complete_path = locus_dir / "locus.complete.json"
        if not complete_path.is_file():
            errors.append(f"locus {index} is incomplete: completion marker absent")
            continue
        try:
            bundle = read_locus_bundle(bundle_root / str(ref["relative_path"]), mmap=True)
            completion = validate_completion(locus_dir, campaign, bundle)
            cell_dirs = sorted(locus_dir.glob("cell=*"))
            if len(cell_dirs) != int(completion["n_cells"]):
                raise ValueError("cell-directory count disagrees with locus completion")
            local_hashes: set[str] = set()
            for cell_dir in cell_dirs:
                manifest = json.loads((cell_dir / "manifest.json").read_text(encoding="utf-8"))
                cell = _cell_from_manifest(manifest)
                if cell.hash != cell_dir.name.removeprefix("cell="):
                    raise ValueError(f"cell content hash mismatch: {cell_dir.name}")
                if cell.hash in local_hashes:
                    raise ValueError(f"duplicate cell hash in locus {index}: {cell.hash}")
                local_hashes.add(cell.hash); observed_cells.add(cell.hash)
                if manifest.get("campaign_sha256") != campaign.campaign_sha256:
                    raise ValueError("cell is not bound to this campaign")
                if manifest.get("bundle_sha256") != bundle.bundle_sha256:
                    raise ValueError("cell is not bound to this bundle")
                for rep in range(int(campaign.document["n_reps"])):
                    if not validate_replicate(
                        locus_dir, cell, rep, bundle.n_variants,
                        expected_methods=campaign.document["methods"],
                    ):
                        raise ValueError(f"invalid replicate {cell.hash}/{rep}")
                    diag = read_replicate_diag(locus_dir, cell, rep, validate=True)
                    strata[_stratum_key(diag)] += 1
                    fallback_reps += int(bool(diag["scaling_fallback"]))
                    meta = json.loads((cell_dir / f"{rep}.methods_meta.json").read_text())
                    if set(meta) != set(campaign.document["methods"]):
                        raise ValueError(f"method membership mismatch at {cell.hash}/{rep}")
                    method_frame = pl.read_parquet(cell_dir / f"{rep}.methods.parquet")
                    for method in campaign.document["methods"]:
                        rows = method_frame.filter(pl.col("method") == method)
                        if rows.height != bundle.n_variants:
                            raise ValueError(f"method row/alignment mismatch at {cell.hash}/{rep}/{method}")
                        if "variant_id" not in rows.columns or rows["variant_id"].to_list() != list(bundle.variant_ids):
                            raise ValueError(f"method stable-ID alignment mismatch at {cell.hash}/{rep}/{method}")
                        statuses[f"{method}|{meta[method]['status']}"] += 1
                        method_results += 1
                    observed_reps += 1
            if set(completion["cell_hashes"]) != local_hashes:
                raise ValueError("completion cell hashes disagree with disk")
            complete_loci.append(index)
        except Exception as exc:
            errors.append(f"locus {index} validation failed: {type(exc).__name__}: {exc}")

    expected = dict(campaign.document["expected"])
    counts_match = (
        len(complete_loci) == expected["n_loci"]
        and len(observed_cells) == expected["n_cells"]
        and observed_reps == expected["n_replicates"]
        and method_results == expected["method_results"]
    )
    for method in campaign.document["methods"]:
        if not any(key.startswith(f"{method}|") for key in statuses):
            errors.append(f"expected method is globally absent: {method}")
    is_complete = bool(counts_match and not errors)
    report = {
        "schema_version": REDUCTION_SCHEMA_VERSION, "run_id": campaign.run_id,
        "campaign_sha256": campaign.campaign_sha256,
        "status": "complete" if is_complete else "incomplete",
        "expected": expected,
        "observed": {
            "n_loci": len(complete_loci), "n_cells": len(observed_cells),
            "n_replicates": observed_reps, "method_results": method_results,
        },
        "complete_locus_indices": sorted(complete_loci), "errors": errors,
        "method_status_counts": dict(sorted(statuses.items())),
        "replicate_strata": dict(sorted(strata.items())),
        "fallback_replicates": fallback_reps,
        "needs_fallback_sensitivity": bool(fallback_reps),
        "headline_metrics_allowed": is_complete,
        "training_allowed": False,
        "publication_tables_allowed": False,
    }
    if report_path is not None:
        atomic_write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inventory a local DGP-v2 campaign")
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--bundle-root", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args(argv)
    report = reduce_campaign(
        read_campaign(args.campaign), bundle_root=args.bundle_root,
        output_root=args.output_root, report_path=args.report,
    )
    print(json.dumps({"status": report["status"], "observed": report["observed"]}, sort_keys=True))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
