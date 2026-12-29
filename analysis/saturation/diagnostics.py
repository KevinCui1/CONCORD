"""Compute pre-run diagnostics from aligned z-scores, allele frequencies and LD."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

TIE_ATOL = 1e-9


def dev_cells(results_dir: Path, split_path: Path) -> list[dict]:
    """Content-addressed cell dirs for the 160 frozen development loci, with their stress labels."""
    roles = {r["ld_id"]: r["role"] for r in json.loads(split_path.read_text())["loci"]}
    out = []
    for cdir in sorted(results_dir.glob("cell=*")):
        man = json.loads((cdir / "manifest.json").read_text())
        if man.get("phase") != "M2_stress" or roles.get(man["ld_id"]) in (None, "final"):
            continue
        out.append(
            {
                "dir": str(cdir),
                "ld_id": man["ld_id"],
                "ld_tier": man["ld_tier"],
                "tau2_factor": float(man["tau2_factor"]),
                "tau2": float(man["tau2"]),
                "n_variants": int(man["n_variants"]),
            }
        )
    return out


def _one_cell(args) -> list[dict]:
    cell, reps = args
    cdir = Path(cell["dir"])
    rows: list[dict] = []
    for rep in reps:
        mp = cdir / f"{rep}.methods.parquet"
        sp = cdir / f"{rep}.parquet"
        if not mp.exists() or not sp.exists():
            continue
        sim = pl.read_parquet(sp, columns=["variant_index", "is_causal"]).sort("variant_index")
        causal = set(np.flatnonzero(sim["is_causal"].to_numpy()).tolist())
        md = pl.read_parquet(mp)
        # the trust table keeps only status == "ok" runs; carry status so the two can be aligned
        meta = json.loads((cdir / f"{rep}.methods_meta.json").read_text())
        for method, sub in md.partition_by("method", as_dict=True).items():
            method = method[0] if isinstance(method, tuple) else method
            sub = sub.sort("variant_index")
            pip = sub["pip"].to_numpy().astype(float)
            in_cs = sub["in_cs95"].to_numpy().astype(bool)
            if pip.size == 0:
                continue
            top = int(np.argmax(pip))  # identical rule to the trust-table reducer
            top_pip = float(pip[top])
            ci = min(causal) if causal else None
            order = np.argsort(-pip, kind="stable")
            rank = int(np.flatnonzero(order == ci)[0]) + 1 if ci is not None else None
            tied_exact = np.flatnonzero(pip == top_pip)
            tied_atol = np.flatnonzero(pip >= top_pip - TIE_ATOL)
            rows.append(
                {
                    "ld_id": cell["ld_id"],
                    "ld_tier": cell["ld_tier"],
                    "tau2_factor": cell["tau2_factor"],
                    "rep": rep,
                    "method": method,
                    "p": int(pip.size),
                    "status": str(meta.get(method, {}).get("status", "missing")),
                    "converged": bool(meta.get(method, {}).get("converged", False)),
                    "top_pip": top_pip,
                    "top_idx": top,
                    "y": int(top in causal),
                    "n_tied_max_exact": int(tied_exact.size),
                    "n_tied_max_atol": int(tied_atol.size),
                    "causal_in_tied_exact": bool(ci in set(tied_exact.tolist())),
                    "causal_in_tied_atol": bool(ci in set(tied_atol.tolist())),
                    "causal_pip": float(pip[ci]) if ci is not None else None,
                    "causal_rank": rank,
                    "causal_in_cs95": bool(in_cs[ci]) if ci is not None else None,
                    "any_cs": bool(in_cs.any()),
                    "cs_size": int(in_cs.sum()),
                    "pip_sum": float(pip.sum()),
                    "n_pip_gt_099": int((pip > 0.99).sum()),
                    "n_pip_gt_05": int((pip > 0.5).sum()),
                }
            )
    return rows


def collect(results_dir: Path, split_path: Path, reps: list[int], workers: int) -> pl.DataFrame:
    cells = dev_cells(results_dir, split_path)
    if len(cells) != 160 * 12:
        raise ValueError(f"expected 1,920 development cells, found {len(cells)}")
    tasks = [(c, reps) for c in cells]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(_one_cell, tasks, chunksize=8):
            rows.extend(chunk)
    if len(rows) != len(cells) * len(reps) * 3:
        raise ValueError("incomplete development shards")
    return pl.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir", type=Path, default=Path("results/studies/M2.0_stress_benchmark/results")
    )
    ap.add_argument("--split", type=Path, default=Path("config/frozen_locus_split.json"))
    ap.add_argument("--reps", type=int, default=50, help="use replicates 0..reps-1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=Path("results/work"))
    args = ap.parse_args()

    df = collect(args.results_dir, args.split, list(range(args.reps)), args.workers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out_dir / "per_run_diagnostics.parquet")
    print(f"{df.height:,} method-runs -> {args.out_dir}/per_run_diagnostics.parquet")
    print(
        df.group_by("method")
        .agg(
            pl.len().alias("n"),
            pl.col("y").mean().alias("recovery"),
            pl.col("top_pip").mean().alias("mean_top_pip"),
            pl.col("causal_in_cs95").mean().alias("cs95_contains_causal"),
            pl.col("pip_sum").median().alias("median_pip_sum"),
        )
        .sort("method")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
