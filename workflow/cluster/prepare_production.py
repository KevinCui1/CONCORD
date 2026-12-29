"""Build checksum-verified locus bundles for the multi-causal simulation workers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from concord.audit.frozen_split import load_split
from concord.harness.io_intermediates import atomic_write_text
from concord.harness.locus_bundle import (load_real_locus, read_locus_bundle, sha256_file,
                                  write_locus_bundle)

PRODUCTION_INVENTORY_SCHEMA = "concord-dgp-v2-production-inventory-v1"
ROLES = ("fit", "cal_iso", "cal_conf", "final")


def build_production_bundles(
    source_manifest: str | Path, split_path: str | Path, output_root: str | Path,
    *, ld_dir="data/ukbb_ld", oos_dir="data/oos_ld", info_dir="data/ukbb_ld/baselineLF_info",
    limit: int | None = None,
) -> dict:
    source_manifest, split_path = Path(source_manifest), Path(split_path)
    output_root = Path(output_root)
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    _payload, roles = load_split(split_path)
    output_root.mkdir(parents=True, exist_ok=True)
    loci = source["loci"][:limit]
    refs = []
    for index, row in enumerate(loci):
        locus_id = str(row["prefix"])
        role = roles[locus_id]
        dest = output_root / f"locus={index:03d}"
        if dest.exists():
            bundle = read_locus_bundle(dest, mmap=True)
            if bundle.index != index or bundle.locus_id != locus_id:
                raise ValueError(f"existing bundle does not match production index {index}")
        else:
            bundle = load_real_locus(
                row, index=index, ld_dir=ld_dir, oos_dir=oos_dir, info_dir=info_dir,
                frozen_split_path=split_path, allow_final=True,
            )
            write_locus_bundle(bundle, dest)
            bundle = read_locus_bundle(dest, mmap=True)
        refs.append({
            "index": index, "locus_id": bundle.locus_id, "bundle_sha256": bundle.bundle_sha256,
            "relative_path": f"locus={index:03d}", "role": role, "n_variants": bundle.n_variants,
        })
    return {
        "schema_version": PRODUCTION_INVENTORY_SCHEMA,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
        "frozen_split": str(split_path), "frozen_split_sha256": sha256_file(split_path),
        "n_bundles": len(refs), "complete": len(refs) == len(source["loci"]),
        "role_counts": {r: sum(x["role"] == r for x in refs) for r in ROLES},
        "bundles": refs,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="results/studies/M2.0_stress_benchmark/manifest.json")
    ap.add_argument("--split", default="config/frozen_locus_split.json")
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    inv = build_production_bundles(args.source, args.split, args.output_root, limit=args.limit)
    atomic_write_text(json.dumps(inv, sort_keys=True, indent=2) + "\n", args.inventory)
    print(json.dumps({"n_bundles": inv["n_bundles"], "complete": inv["complete"],
                      "role_counts": inv["role_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
