"""Development-only SuSiE-RSS version-bridge harness.

Each environment writes one runtime-free snapshot from the same checksum-bound fixture.  Comparing
0.16.3 and 0.16.5 is descriptive; the bridge intentionally defines no equivalence threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from concord.harness.io_intermediates import atomic_write_text
from concord.harness.locus_bundle import sha256_file
from workflow.cluster.method_checks import compare_susie_versions, result_signature
from concord.methods.base import CredibleSet, FineMapResult
from concord.methods import susie_rss

BRIDGE_FIXTURE_SCHEMA = "concord-susie-bridge-fixture-v1"
BRIDGE_SNAPSHOT_SCHEMA = "concord-susie-bridge-snapshot-v1"


def validate_fixture_manifest(document: Mapping[str, Any], fixture_path: str | Path) -> None:
    if document.get("schema_version") != BRIDGE_FIXTURE_SCHEMA:
        raise ValueError("unsupported SuSiE bridge fixture schema")
    if document.get("frozen_split_role") == "final":
        raise PermissionError("SuSiE bridge fixtures must be development-only")
    if document.get("fixture_sha256") != sha256_file(fixture_path):
        raise ValueError("SuSiE bridge fixture checksum mismatch")


def run_snapshot(fixture_path: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    fixture_path = Path(fixture_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    validate_fixture_manifest(manifest, fixture_path)
    if fixture_path.suffix == ".json":
        data = json.loads(fixture_path.read_text(encoding="utf-8"))
        z = np.asarray(data["z"], dtype=float); R = np.asarray(data["R"], dtype=float)
        maf = np.asarray(data["maf"], dtype=float); n = float(data["n"])
    else:
        with np.load(fixture_path, allow_pickle=False) as data:
            z = np.asarray(data["z"], dtype=float); R = np.asarray(data["R"], dtype=float)
            maf = np.asarray(data["maf"], dtype=float); n = float(np.asarray(data["n"]).item())
    if z.ndim != 1 or R.shape != (z.size, z.size) or maf.shape != z.shape or n <= 0:
        raise ValueError("invalid SuSiE bridge fixture dimensions/sample size")
    first = susie_rss.run(z, R, n=n, maf=maf)
    second = susie_rss.run(z, R, n=n, maf=maf)
    a, b = result_signature(first), result_signature(second)
    exact_repeat = (
        a["status"] == b["status"] and a["converged"] == b["converged"]
        and np.array_equal(a["pip"], b["pip"], equal_nan=True)
        and a["credible_sets"] == b["credible_sets"]
    )
    if not exact_repeat:
        raise RuntimeError("SuSiE-RSS is not exactly repeatable within this environment")
    version = "unknown"
    try:
        import subprocess
        version = subprocess.run(
            [susie_rss._find_rscript(), "--vanilla", "-e",
             'cat(as.character(packageVersion("susieR")))'],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        pass
    return {
        "schema_version": BRIDGE_SNAPSHOT_SCHEMA, "fixture_sha256": sha256_file(fixture_path),
        "susieR_version": version, "exact_within_version_repeat": True,
        "result": {**a, "pip": a["pip"].tolist(),
                   "credible_sets": [list(x) for x in a["credible_sets"]]},
    }


def _result_from_snapshot(snapshot: Mapping[str, Any]) -> FineMapResult:
    result = snapshot["result"]
    css = [CredibleSet(indices=np.asarray(x, dtype=int), coverage_level=0.95,
                       purity_min_abs_corr=float("nan"), passes_native_threshold=False)
           for x in result["credible_sets"]]
    return FineMapResult(
        method="susie_rss", pip=np.asarray(result["pip"], dtype=float), credible_sets=css,
        status=str(result["status"]), converged=bool(result["converged"]),
    )


def compare_snapshots(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if left.get("fixture_sha256") != right.get("fixture_sha256"):
        raise ValueError("bridge snapshots do not reference the same fixture")
    report = compare_susie_versions(_result_from_snapshot(left), _result_from_snapshot(right))
    report.update({"fixture_sha256": left["fixture_sha256"],
                   "versions": [left.get("susieR_version"), right.get("susieR_version")]})
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Capture or compare SuSiE bridge snapshots")
    sub = ap.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--fixture", required=True); capture.add_argument("--manifest", required=True)
    capture.add_argument("--output", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--left", required=True); compare.add_argument("--right", required=True)
    compare.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if args.command == "capture":
        document = run_snapshot(args.fixture, args.manifest)
    else:
        left = json.loads(Path(args.left).read_text()); right = json.loads(Path(args.right).read_text())
        document = compare_snapshots(left, right)
    atomic_write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
