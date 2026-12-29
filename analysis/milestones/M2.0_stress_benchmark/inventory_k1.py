"""Check replicate completeness, row alignment and method availability for K = 1."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

# Import lazily-friendly: only cell_hash is needed and it pulls no heavy deps.
from concord.harness.cell import cell_hash

EXPECTED_K = 1
EXPECTED_BETA = 0.02529822128134703
EXPECTED_REGIME = "neutral"
EXPECTED_LD_TIERS = {"in_sample", "1000g_eur", "1000g_mixed"}
EXPECTED_TAU2_FACTORS = {0.0, 0.5, 2.0, 5.0}
EXPECTED_METHODS = {"susie_rss", "susie_inf", "rsparsepro"}
EXPECTED_N = 100_000
EXPECTED_BASE_SEED = 20260604
ARTIFACT_KINDS = ("parquet", "methods.parquet", "methods_meta.json")

_CELL_RE = re.compile(r"^cell=([0-9a-f]{64})$")
_REP_RE = re.compile(r"^(\d+)\.(parquet|methods\.parquet|methods_meta\.json)$")


def _sha256_file(path: Path, _buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


def _inventory_cell(cell_dir: Path, reps: int, *, do_hashes: bool, do_status: bool,
                    do_deep: bool) -> dict:
    """Verify one cell directory; return a per-cell record (never raises on data problems)."""
    dir_hash = _CELL_RE.match(cell_dir.name).group(1)
    rec: dict = {"cell_hash": dir_hash, "problems": []}

    man_path = cell_dir / "manifest.json"
    if not man_path.exists():
        rec["problems"].append("missing manifest.json")
        return rec
    manifest = json.loads(man_path.read_text())
    rec["ld_id"] = manifest.get("ld_id")
    rec["ld_tier"] = manifest.get("ld_tier")
    rec["tau2_factor"] = manifest.get("tau2_factor")
    rec["K"] = manifest.get("K")
    rec["beta"] = manifest.get("beta")
    rec["regime"] = manifest.get("regime")
    rec["n_variants"] = manifest.get("n_variants")

    # (1) content-address self-consistency
    rec["hash_ok"] = cell_hash(manifest) == dir_hash
    if not rec["hash_ok"]:
        rec["problems"].append("manifest hash != dir hash (tampered/inconsistent)")
    # (4) homogeneity
    if rec["K"] != EXPECTED_K:
        rec["problems"].append(f"K={rec['K']} != {EXPECTED_K}")
    if rec["beta"] != EXPECTED_BETA:
        rec["problems"].append(f"beta={rec['beta']} != frozen anchor")
    if rec["regime"] != EXPECTED_REGIME:
        rec["problems"].append(f"regime={rec['regime']} != {EXPECTED_REGIME}")
    if manifest.get("n_samples") != EXPECTED_N:
        rec["problems"].append(f"n_samples={manifest.get('n_samples')} != {EXPECTED_N}")
    if manifest.get("base_seed") != EXPECTED_BASE_SEED:
        rec["problems"].append(f"base_seed={manifest.get('base_seed')} != {EXPECTED_BASE_SEED}")
    if manifest.get("phase") != "M2_stress":
        rec["problems"].append(f"phase={manifest.get('phase')!r} != 'M2_stress'")
    if not isinstance(rec["n_variants"], int) or rec["n_variants"] <= 0:
        rec["problems"].append("n_variants must be a positive integer")
    expected_tau2 = (float(rec["tau2_factor"]) / rec["n_variants"]
                     if rec.get("tau2_factor") is not None and rec.get("n_variants") else None)
    if expected_tau2 is None or not np.isclose(float(manifest.get("tau2", np.nan)), expected_tau2,
                                                rtol=0.0, atol=1e-18):
        rec["problems"].append("tau2 is not exactly tau2_factor/n_variants")
    for key in ("r_gen_sha256", "r_fit_sha256"):
        value = manifest.get(key)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            rec["problems"].append(f"{key} is not a SHA-256 hex digest")

    # (3) replicate completeness + partial/extra detection
    present: dict[str, set[int]] = {k: set() for k in ARTIFACT_KINDS}
    tmp_partials, extras = [], []
    file_hashes: list[tuple[str, str]] = []
    status_hist: Counter = Counter()
    method_runs: Counter = Counter()
    for p in sorted(cell_dir.iterdir()):
        if p.name == "manifest.json":
            continue
        if p.name.startswith(".tmp_"):
            tmp_partials.append(p.name)
            continue
        m = _REP_RE.match(p.name)
        if not m:
            extras.append(p.name)
            continue
        present[m.group(2)].add(int(m.group(1)))
        if do_hashes:
            file_hashes.append((p.name, _sha256_file(p)))
        if do_status and m.group(2) == "methods_meta.json":
            meta = json.loads(p.read_text())
            if set(meta) != EXPECTED_METHODS:
                rec["problems"].append(f"{p.name}: method set {set(meta)} != {EXPECTED_METHODS}")
            for method, info in meta.items():
                method_runs[method] += 1
                status_hist[f"{method}:{info.get('status', 'MISSING')}"] += 1

    expected = set(range(reps))
    for kind in ARTIFACT_KINDS:
        missing = sorted(expected - present[kind])
        extra_reps = sorted(present[kind] - expected)
        if missing:
            rec["problems"].append(f"{kind}: missing reps {missing[:5]}{'...' if len(missing) > 5 else ''}")
        if extra_reps:
            rec["problems"].append(f"{kind}: unexpected reps {extra_reps}")
    if tmp_partials:
        rec["problems"].append(f"{len(tmp_partials)} .tmp_ partial(s)")
    if extras:
        rec["problems"].append(f"unexpected files: {extras[:5]}")

    # Deep structural/content validation: every stored replicate is readable and aligned.
    if do_deep:
        p_expected = rec.get("n_variants")
        for rep in sorted(set.intersection(*(present[k] for k in ARTIFACT_KINDS))):
            try:
                sim = pl.read_parquet(cell_dir / f"{rep}.parquet")
                methods_df = pl.read_parquet(cell_dir / f"{rep}.methods.parquet")
                meta = json.loads((cell_dir / f"{rep}.methods_meta.json").read_text())
                if sim.height != p_expected or sim.columns != [
                        "variant_index", "z", "beta_true", "is_causal"]:
                    raise ValueError(f"sim schema/rows {sim.columns}/{sim.height} != legacy contract/{p_expected}")
                idx = sim["variant_index"].to_numpy()
                if not np.array_equal(idx, np.arange(p_expected)):
                    raise ValueError("simulation variant_index is not 0..p-1")
                z, beta, causal = (sim["z"].to_numpy(), sim["beta_true"].to_numpy(),
                                   sim["is_causal"].to_numpy())
                if not np.all(np.isfinite(z)) or int(np.sum(causal)) != 1:
                    raise ValueError("simulation z non-finite or causal count != 1")
                ci = int(np.flatnonzero(causal)[0])
                if not np.isclose(beta[ci], EXPECTED_BETA, rtol=0.0, atol=0.0) or \
                        np.any(beta[np.arange(p_expected) != ci] != 0.0):
                    raise ValueError("beta_true does not match the frozen K=1 planted effect")
                required = {"method", "variant_index", "pip", "in_cs95"}
                if methods_df.height != len(EXPECTED_METHODS) * p_expected or \
                        not required.issubset(methods_df.columns):
                    raise ValueError("method parquet schema/row-count mismatch")
                if set(methods_df["method"].unique().to_list()) != EXPECTED_METHODS:
                    raise ValueError("method parquet does not contain exactly the core methods")
                if methods_df.select(["method", "variant_index"]).is_duplicated().any():
                    raise ValueError("duplicate method/variant result row")
                for method in EXPECTED_METHODS:
                    sub = methods_df.filter(pl.col("method") == method).sort("variant_index")
                    if not np.array_equal(sub["variant_index"].to_numpy(), idx):
                        raise ValueError(f"{method} variant alignment mismatch")
                    pip = sub["pip"].to_numpy()
                    if not np.all(np.isfinite(pip)) or np.any((pip < 0) | (pip > 1)):
                        raise ValueError(f"{method} PIP outside [0,1] or non-finite")
                if set(meta) != EXPECTED_METHODS:
                    raise ValueError("method metadata does not contain exactly the core methods")
                for method, info in meta.items():
                    if "status" not in info or "credible_sets" not in info:
                        raise ValueError(f"{method} metadata missing status/credible_sets")
                    for cs in info["credible_sets"]:
                        indices = cs.get("indices", [])
                        if any(not isinstance(i, int) or i < 0 or i >= p_expected for i in indices):
                            raise ValueError(f"{method} credible-set index out of range")
            except Exception as exc:
                rec["problems"].append(f"rep {rep} deep validation: {type(exc).__name__}: {exc}")

    rec["n_reps_parquet"] = len(present["parquet"])
    if do_status:
        rec["method_runs"] = dict(method_runs)
        rec["status_hist"] = dict(status_hist)
        if set(method_runs) != EXPECTED_METHODS:
            rec["problems"].append(f"methods {set(method_runs)} != {EXPECTED_METHODS}")
    if do_hashes:
        digest = hashlib.sha256()
        for name, h in sorted(file_hashes):
            digest.update(f"{name}:{h}\n".encode())
        rec["cell_content_sha256"] = digest.hexdigest()
        if do_hashes == "full":
            rec["file_hashes"] = dict(sorted(file_hashes))
    rec["complete"] = (not rec["problems"]) and all(present[k] == expected for k in ARTIFACT_KINDS)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-hashes", action="store_true", help="skip SHA-256 (fast structural check only)")
    ap.add_argument("--full-file-hashes", action="store_true", help="persist every file's SHA-256")
    ap.add_argument("--no-status", action="store_true", help="skip parsing methods_meta status")
    ap.add_argument("--no-deep", action="store_true",
                    help="skip parquet readability/schema/alignment/truth checks")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    manifest = json.loads(Path(args.manifest).read_text())
    expected_loci = {loc["prefix"] for loc in manifest["loci"]}
    input_manifest_sha256 = _sha256_file(Path(args.manifest))
    do_hashes = "full" if args.full_file_hashes else (False if args.no_hashes else True)
    do_status = not args.no_status

    cell_dirs = sorted(d for d in results_dir.iterdir() if d.is_dir() and _CELL_RE.match(d.name))
    t0 = time.perf_counter()
    cells, problems_global = [], []
    for i, d in enumerate(cell_dirs):
        cells.append(_inventory_cell(d, args.reps, do_hashes=do_hashes, do_status=do_status,
                                     do_deep=not args.no_deep))
        if (i + 1) % 400 == 0:
            print(f"  ...{i + 1}/{len(cell_dirs)} cells ({time.perf_counter() - t0:.0f}s)", file=sys.stderr)

    # Grid-level aggregation
    ld_ids = {c.get("ld_id") for c in cells}
    ld_tiers = {c.get("ld_tier") for c in cells}
    tau2s = {c.get("tau2_factor") for c in cells}
    per_locus = Counter(c.get("ld_id") for c in cells)
    n_complete = sum(1 for c in cells if c.get("complete"))
    n_hash_ok = sum(1 for c in cells if c.get("hash_ok"))
    method_runs_total: Counter = Counter()
    status_total: Counter = Counter()
    for c in cells:
        method_runs_total.update(c.get("method_runs", {}))
        status_total.update(c.get("status_hist", {}))

    if ld_ids - expected_loci:
        problems_global.append(f"{len(ld_ids - expected_loci)} loci not in manifest")
    if expected_loci - ld_ids:
        problems_global.append(f"{len(expected_loci - ld_ids)} manifest loci absent from results")
    if ld_tiers != EXPECTED_LD_TIERS:
        problems_global.append(f"ld_tiers {ld_tiers} != {EXPECTED_LD_TIERS}")
    if tau2s != EXPECTED_TAU2_FACTORS:
        problems_global.append(f"tau2_factors {tau2s} != {EXPECTED_TAU2_FACTORS}")
    expected_cells = len(expected_loci) * len(EXPECTED_LD_TIERS) * len(EXPECTED_TAU2_FACTORS)
    if len(cells) != expected_cells:
        problems_global.append(f"cell count {len(cells)} != expected {expected_cells}")
    dup_grid = {loc: n for loc, n in per_locus.items() if n != len(EXPECTED_LD_TIERS) * len(EXPECTED_TAU2_FACTORS)}
    if dup_grid:
        problems_global.append(f"{len(dup_grid)} loci with != 12 cells")
    grid_keys = [(c.get("ld_id"), c.get("ld_tier"), c.get("tau2_factor")) for c in cells]
    if len(set(grid_keys)) != len(grid_keys):
        problems_global.append("duplicate locus×LD-tier×tau2 cell(s)")

    campaign_digest = None
    if do_hashes:
        h = hashlib.sha256()
        for c in sorted(cells, key=lambda x: x["cell_hash"]):
            h.update(f"{c['cell_hash']}:{c.get('cell_content_sha256', '')}\n".encode())
        campaign_digest = h.hexdigest()

    cells_with_problems = [c for c in cells if c.get("problems")]
    complete = (not problems_global) and not cells_with_problems and n_complete == expected_cells

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results_dir": str(results_dir),
        "manifest": str(args.manifest),
        "input_locus_manifest_sha256": input_manifest_sha256,
        "reps_expected": args.reps,
        "verdict": "COMPLETE" if complete else "INCOMPLETE_OR_INCONSISTENT",
        "verdict_scope": ("conditional present-state structural/content integrity; historical "
                           "immutability before this inventory is not independently provable"),
        "deep_validation": not args.no_deep,
        "summary": {
            "n_cells": len(cells),
            "expected_cells": expected_cells,
            "n_loci": len(ld_ids),
            "ld_tiers": sorted(ld_tiers),
            "tau2_factors": sorted(t for t in tau2s if t is not None),
            "n_cells_complete": n_complete,
            "n_cells_hash_ok": n_hash_ok,
            "n_replicates_parquet": sum(c.get("n_reps_parquet", 0) for c in cells),
            "method_runs_total": dict(method_runs_total),
            "status_total": dict(status_total),
            "campaign_content_sha256": campaign_digest,
        },
        "global_problems": problems_global,
        "cells_with_problems": [{"cell_hash": c["cell_hash"], "ld_id": c.get("ld_id"),
                                 "problems": c["problems"]} for c in cells_with_problems],
        "cells": cells,
    }
    out_path = Path(args.out) if args.out else results_dir.parent / "k1_inventory.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    s = out["summary"]
    print(f"VERDICT: {out['verdict']}  ({time.perf_counter() - t0:.0f}s)")
    print(f"  cells={s['n_cells']}/{expected_cells}  loci={s['n_loci']}  "
          f"complete={s['n_cells_complete']}  hash_ok={s['n_cells_hash_ok']}")
    print(f"  replicates(parquet)={s['n_replicates_parquet']}  method_runs={s['method_runs_total']}")
    print(f"  ld_tiers={s['ld_tiers']}  tau2_factors={s['tau2_factors']}")
    if campaign_digest:
        print(f"  campaign_content_sha256={campaign_digest}")
    if problems_global:
        print(f"  GLOBAL PROBLEMS: {problems_global}")
    if cells_with_problems:
        print(f"  {len(cells_with_problems)} cell(s) with problems (see {out_path})")
    print(f"  -> {out_path}")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
