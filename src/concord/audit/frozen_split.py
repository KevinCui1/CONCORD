"""Validate the stored locus roles and canonical split digest before fitting or evaluation."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import polars as pl

DEFAULT_SEED = 20260718
ROLES = ("fit", "cal_iso", "cal_conf", "final")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _key(seed: int, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{seed}|{namespace}|{value}".encode("utf-8")).hexdigest()


def _allocate_final(by_chrom: dict[int, list[str]], n_final: int) -> dict[int, int]:
    n_total = sum(map(len, by_chrom.values()))
    quota = {c: len(ids) * n_final / n_total for c, ids in by_chrom.items()}
    alloc = {c: int(math.floor(q)) for c, q in quota.items()}
    remaining = n_final - sum(alloc.values())
    order = sorted(by_chrom, key=lambda c: (-(quota[c] - alloc[c]), c))
    for chrom in order[:remaining]:
        alloc[chrom] += 1
    return alloc


def _calibration_chromosomes(dev_counts: dict[int, int], seed: int,
                             target: int = 20) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Choose deterministic disjoint chromosome sets closest to ``target`` dev loci each."""
    chroms = sorted(dev_counts)
    candidates = []
    for size in range(1, min(6, len(chroms) + 1)):
        for subset in itertools.combinations(chroms, size):
            n = sum(dev_counts[c] for c in subset)
            tie = _key(seed, "calibration-chromosomes", ",".join(map(str, subset)))
            candidates.append((abs(n - target), tie, subset, n))
    candidates.sort()
    best = None
    for iso in candidates:
        iso_set = set(iso[2])
        conf = next(c for c in candidates if not (iso_set & set(c[2])))
        score = (iso[0] + conf[0], max(iso[0], conf[0]), iso[1], conf[1])
        if best is None or score < best[0]:
            best = (score, iso, conf)
    assert best is not None
    return tuple(best[1][2]), tuple(best[2][2])


def build_split(locus_manifest: Path, *, seed: int = DEFAULT_SEED, n_final: int = 40) -> dict:
    source = json.loads(locus_manifest.read_text(encoding="utf-8"))
    loci = source["loci"]
    if len(loci) != 200 or len({x["prefix"] for x in loci}) != len(loci):
        raise ValueError("frozen split expects the unique 200-locus M2 manifest")
    by_chrom: dict[int, list[str]] = {}
    for locus in loci:
        by_chrom.setdefault(int(locus["chrom"]), []).append(str(locus["prefix"]))

    alloc = _allocate_final(by_chrom, n_final)
    final: set[str] = set()
    for chrom, ids in by_chrom.items():
        final.update(sorted(ids, key=lambda x: _key(seed, "final", x))[:alloc[chrom]])
    dev_counts = {c: sum(x not in final for x in ids) for c, ids in by_chrom.items()}
    iso_chrom, conf_chrom = _calibration_chromosomes(dev_counts, seed)

    rows = []
    for locus in sorted(loci, key=lambda x: str(x["prefix"])):
        prefix, chrom = str(locus["prefix"]), int(locus["chrom"])
        if prefix in final:
            role = "final"
        elif chrom in iso_chrom:
            role = "cal_iso"
        elif chrom in conf_chrom:
            role = "cal_conf"
        else:
            role = "fit"
        rows.append({"ld_id": prefix, "chrom": chrom, "role": role})
    counts = {role: sum(r["role"] == role for r in rows) for role in ROLES}
    if counts != {"fit": 120, "cal_iso": 20, "cal_conf": 20, "final": 40}:
        raise RuntimeError(f"unexpected frozen split counts: {counts}")

    payload = {
        "schema_version": "concord-frozen-locus-split-v1",
        "seed": int(seed),
        # This original logical path is part of the published split's canonical hash.
        "source_locus_manifest": "phase0/M2.0_stress_benchmark/manifest.json",
        "source_locus_manifest_sha256": _sha256_file(locus_manifest),
        "selection": "chromosome-stratified SHA-256 ordering; no outcomes consulted",
        "development_role_rule": "whole-chromosome fit/cal_iso/cal_conf assignments",
        "counts": counts,
        "cal_iso_chromosomes": list(iso_chrom),
        "cal_conf_chromosomes": list(conf_chrom),
        "final_evaluation_status": "SEALED_NOT_EVALUATED",
        "approval_required_before_final_evaluation": True,
        "loci": rows,
    }
    payload["manifest_sha256"] = _canonical_sha(payload)
    return payload


def validate_split(payload: dict, *, expected_sha256: str | None = None) -> dict[str, str]:
    if payload.get("schema_version") != "concord-frozen-locus-split-v1":
        raise ValueError("unsupported frozen-split schema")
    actual = _canonical_sha(payload)
    if payload.get("manifest_sha256") != actual:
        raise ValueError("frozen-split manifest self-hash mismatch")
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("frozen-split manifest does not match the expected recorded hash")
    rows = payload.get("loci", [])
    if len(rows) != 200 or len({r["ld_id"] for r in rows}) != 200:
        raise ValueError("frozen split must contain 200 unique loci")
    counts = {role: sum(r["role"] == role for r in rows) for role in ROLES}
    if counts != payload.get("counts") or counts["final"] != 40:
        raise ValueError("frozen-split role counts are inconsistent")
    return {str(r["ld_id"]): str(r["role"]) for r in rows}


def load_split(path: Path, *, expected_sha256: str | None = None) -> tuple[dict, dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload, validate_split(payload, expected_sha256=expected_sha256)


def development_table(table_path: Path, split_path: Path) -> tuple[pl.DataFrame, dict]:
    """Load only recorded development loci and attach their frozen training role.

    The final-locus outcomes are neither scored nor returned. A left-semi-style join against the
    160-id development allowlist is applied before collection so downstream code cannot accidentally
    evaluate the sealed final stratum.
    """
    payload, roles = load_split(split_path)
    dev = [(ld_id, role) for ld_id, role in roles.items() if role != "final"]
    role_df = pl.DataFrame({"ld_id": [x[0] for x in dev], "_split_role": [x[1] for x in dev]})
    df = (pl.scan_parquet(table_path)
          .join(role_df.lazy(), on="ld_id", how="inner", validate="m:1")
          .collect())
    if df["ld_id"].n_unique() != 160 or set(df["_split_role"].unique().to_list()) != {
            "fit", "cal_iso", "cal_conf"}:
        raise ValueError("development table does not match the frozen 160-locus role manifest")
    return df, payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/studies/M2.0_stress_benchmark/manifest.json")
    ap.add_argument("--out", default="config/frozen_locus_split.json")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    payload = build_split(Path(args.manifest), seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"frozen split -> {out} sha256={payload['manifest_sha256']} counts={payload['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
