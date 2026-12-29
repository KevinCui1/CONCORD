"""Merge disjoint pilot shards after checking coverage and configuration identity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("results/studies/M1.4_gate_eval")
MANIFEST = ROOT / "phase2a" / "manifest.json"
DEFAULT_RESULTS = ROOT / "phase2b" / "results"

# Fields every shard must agree on (frozen run identity).
_CONSISTENT = ("reps", "frozen_z", "frozen_beta", "base_seed",
               "manifest_sha256", "gate_config_sha256", "cells", "methods")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, required=True, help="number of shards N")
    ap.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS))
    args = ap.parse_args()
    rd = Path(args.results_dir)
    n = args.shards

    summaries = []
    for i in range(n):
        p = rd / f"run_summary.shard{i}of{n}.json"
        if not p.exists():
            raise SystemExit(f"STOP: missing shard summary {p}. Shard {i} did not finish "
                             f"(STOP guard or crash); refusing to aggregate a partial grid")
        s = json.loads(p.read_text())
        if s.get("status") != "complete":
            raise SystemExit(f"STOP: shard {i} status={s.get('status')} != complete")
        if s.get("shard") != f"{i}/{n}":
            raise SystemExit(f"STOP: {p} shard field {s.get('shard')!r} != {i}/{n}")
        summaries.append(s)

    ref = summaries[0]
    for i, s in enumerate(summaries[1:], 1):
        for k in _CONSISTENT:
            if s.get(k) != ref.get(k):
                raise SystemExit(f"STOP: shard {i} disagrees on {k!r}: {s.get(k)} != {ref.get(k)}")

    manifest_loci = len(json.loads(MANIFEST.read_text())["loci"])
    total_loci = sum(int(s["n_loci"]) for s in summaries)
    if total_loci != manifest_loci:
        raise SystemExit(f"STOP: shard loci sum {total_loci} != manifest {manifest_loci} "
                         f"(shards not disjoint/complete)")

    # Merge non-OK pooled counts across shards.
    nonok_pooled: dict[str, list[int]] = {}
    for s in summaries:
        for k, (a, b) in s.get("nonok_pooled", {}).items():
            cur = nonok_pooled.setdefault(k, [0, 0])
            cur[0] += a
            cur[1] += b
    worst = max((s.get("nonok_per_cell_max", {"fraction": 0.0}) for s in summaries),
                key=lambda d: d.get("fraction", 0.0))

    combined = {
        "status": "complete",
        "parallel": True,
        "n_shards": n,
        "command": f"sharded run_grid.py --shard I/{n} x{n} + combine_shard_summaries.py",
        "git_commit": ref.get("git_commit"),
        "timestamp_utc": max(s.get("timestamp_utc", "") for s in summaries),
        "hostname": ref.get("hostname"),
        "platform": ref.get("platform"),
        "python": ref.get("python"),
        "frozen_z": ref["frozen_z"], "frozen_beta": ref["frozen_beta"],
        "base_seed": ref["base_seed"],
        "manifest_sha256": ref["manifest_sha256"],
        "gate_config_sha256": ref["gate_config_sha256"],
        "n_loci": total_loci, "reps": ref["reps"], "cells": ref["cells"],
        "methods": ref["methods"], "results_dir": str(rd),
        "nonok_pooled": nonok_pooled,
        "nonok_per_cell_max": worst,
        "reps_skipped_already_valid": sum(int(s.get("reps_skipped_already_valid", 0)) for s in summaries),
        "reps_recomputed": sum(int(s.get("reps_recomputed", 0)) for s in summaries),
        "partial_reps_cleaned": sum(int(s.get("partial_reps_cleaned", 0)) for s in summaries),
        "runtime_min_per_locus": [r for s in summaries for r in s.get("runtime_min_per_locus", [])],
        "wallclock_min_max_shard": max(float(s.get("elapsed_min", 0.0)) for s in summaries),
        "compute_min_sum_shards": round(sum(float(s.get("elapsed_min", 0.0)) for s in summaries), 1),
        "peak_ram_gb": max(float(s.get("peak_ram_gb", 0.0)) for s in summaries),
        "shard_summaries": [f"run_summary.shard{i}of{n}.json" for i in range(n)],
    }
    (rd / "run_summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    print(f"combined {n} shards -> {rd/'run_summary.json'}: n_loci={total_loci} reps={ref['reps']} "
          f"wallclock~{combined['wallclock_min_max_shard']:.0f}min "
          f"(compute {combined['compute_min_sum_shards']:.0f}min) peakRAM={combined['peak_ram_gb']:.2f}GB")
    print(f"nonok_pooled: {nonok_pooled}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
