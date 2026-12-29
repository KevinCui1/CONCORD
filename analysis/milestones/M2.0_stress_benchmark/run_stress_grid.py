"""Run the single-causal benchmark over LD panels and background variance settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.harness.g1_cells import (
    cleanup_partial_replicate, persist_replicate, reconstruct_results,
    replicate_artifact_paths, validate_replicate,
)
from concord.harness.io_intermediates import read_replicate
from concord.harness.rss_simulate import SimResult, precompute_sqrt
from concord.harness.rused import build_R_used, r_used_hash
from concord.harness.stress import (
    LD_TIER_IN_SAMPLE, METHODS, make_stress_cell, run_stress_replicate,
    synthetic_oos_reference,
)
from concord.harness.stress_grid import headline_beta, headline_specs, HEADLINE_K, HEADLINE_N
from concord.harness.ukbb_ld import window_block

BASE_SEED = 20260604
GATE_CONFIG = Path("results/studies/M1.0_scaffold/gate_config.yaml")
LD_DIR = Path("data/ukbb_ld")
INFO_DIR = "data/ukbb_ld/baselineLF_info"
NATIVE_THRESHOLD = {"susie_rss": 0.5, "susie_inf": 0.5, "rsparsepro": 0.7}
NONCONV_NOTE = 0.20    # print an informational note above this non-OK rate (never a STOP)
RAM_BUDGET_GB = 16.0


def _peak_gb() -> float:
    # Cross-platform (Linux ru_maxrss is KiB, macOS bytes); see harness.resources.
    from concord.harness.resources import peak_rss_gb
    return peak_rss_gb()


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else "uncommitted"
    except Exception:
        return "unknown"


def _stop(msg: str) -> "SystemExit":
    return SystemExit(f"STOP: {msg}")


def _check_purity_invariant(results, prefix, cell_label, rep_id):
    for name, res in results.items():
        thr = NATIVE_THRESHOLD[name]
        for cs in res.credible_sets:
            if cs.passes_native_threshold and cs.purity_min_abs_corr < thr - 1e-6:
                raise _stop(f"Purity check failed for locus={prefix} cell={cell_label} "
                            f"method={name} rep={rep_id} purity={cs.purity_min_abs_corr:.4f}<{thr}")


def _load_kept(oos_dir: Path, prefix: str, n_block: int, *, synthetic: bool) -> list[int]:
    """Return the kept variant indices (into the windowed block) for a locus.

    The OOS-build step (``data/build_oos_ld.py``) writes ``{prefix}.kept.json`` = the UKBB-block
    variants that allele-match 1000G and are polymorphic there; EVERY tier of the locus (including
    the in-sample anchor) is restricted to this set so the LD-mismatch contrast is pure. For a
    ``--synthetic-oos`` smoke run with no kept.json, all block variants are kept.
    """
    path = oos_dir / f"{prefix}.kept.json"
    if not path.exists():
        if synthetic:
            return list(range(n_block))
        raise _stop(f"kept index missing for {prefix}: {path} "
                    f"(run data/build_oos_ld.py, or pass --synthetic-oos for a smoke run)")
    kept = json.loads(path.read_text())["kept"]
    if not kept or min(kept) < 0 or max(kept) >= n_block or len(set(kept)) != len(kept):
        raise _stop(f"kept index for {prefix} invalid against block size {n_block}")
    return list(kept)


def _load_oos(oos_dir: Path, prefix: str, tier: str, n_var: int, R_gen, *, synthetic: bool, rng):
    """Return (R_fit, maf_fit_or_None) for an OOS tier, aligned to the kept variant ordering."""
    if synthetic:
        return synthetic_oos_reference(R_gen, rng), None
    path = oos_dir / f"{prefix}.{tier}.npz"
    if not path.exists():
        raise _stop(f"OOS reference missing for {prefix} tier={tier}: {path} "
                    f"(construct 1000G LD or pass --synthetic-oos for a smoke run)")
    R = np.load(path)["R"]
    if R.shape != (n_var, n_var):
        raise _stop(f"OOS reference {path} shape {R.shape} != ({n_var},{n_var}). Realign to locus")
    return build_R_used(R), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--max-loci", type=int, default=None)
    ap.add_argument("--shard", type=str, default=None, help="round-robin 'I/N'")
    ap.add_argument("--tiers", type=str, default=None,
                    help="comma list of LD tiers to run (default: all 3 from the grid)")
    ap.add_argument("--oos-dir", type=str, default="data/oos_ld")
    ap.add_argument("--synthetic-oos", action="store_true",
                    help="SMOKE ONLY: synthesize OOS references; NOT a valid G2 run")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    oos_dir = Path(args.oos_dir)
    beta = headline_beta()
    loci = json.loads(Path(args.manifest).read_text())["loci"]
    if args.max_loci:
        loci = loci[: args.max_loci]
    shard_i = shard_n = None
    if args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        if not (0 <= shard_i < shard_n):
            raise _stop(f"bad --shard {args.shard}")
        loci = loci[shard_i::shard_n]

    specs = headline_specs()
    if args.tiers:
        want = set(args.tiers.split(","))
        specs = [s for s in specs if s.ld_tier in want]
    cell_labels = [f"{s.ld_tier}|tau2x{s.tau2_factor:g}" for s in specs]
    print(f"grid: {len(loci)} loci x {len(specs)} cells x {args.reps} reps x {len(METHODS)} methods "
          f"| beta={beta:.6f} K={HEADLINE_K} N={HEADLINE_N} | cells={cell_labels}")

    nonok = {(c, m): [0, 0] for c in cell_labels for m in METHODS}      # [non_converged+error, total]
    err_pooled = {(c, m): 0 for c in cell_labels for m in METHODS}      # hard STATUS_ERROR only
    nonok_cell: dict[tuple, list[int]] = {}
    err_cell: dict[tuple, int] = {}
    n_skipped = n_recomputed = n_cleaned = 0
    per_locus_min: list[dict] = []
    t_start = time.perf_counter()

    for li, d in enumerate(loci):
        pre = d["prefix"]
        blk = window_block(pre, d["bp_start"], d["bp_end"], validate=True)
        # Restrict EVERY tier of this locus to the UKBB-block variants that 1000G allele-matches
        # (the kept set from build_oos_ld), so the LD-mismatch contrast is over one identical,
        # identically-ordered variant set (pure LD-source contrast; see plan §"variant alignment").
        kept = _load_kept(oos_dir, pre, int(blk.R.shape[0]), synthetic=args.synthetic_oos)
        R_gen = build_R_used(blk.R[np.ix_(kept, kept)])
        n_var = int(R_gen.shape[0])
        sqrt_cov_gen = precompute_sqrt(R_gen)
        windows = [(_chrom_of(pre), d["bp_start"], d["bp_end"])]
        maf_gen_full, _rate = pair_window_maf(blk.snps, load_baselinelf_af_for_windows(INFO_DIR, windows))
        maf_gen = maf_gen_full[kept]
        oos_rng = np.random.default_rng(int.from_bytes(hashlib.sha256(pre.encode()).digest()[:8], "big"))
        t_loc = time.perf_counter()

        for spec, clabel in zip(specs, cell_labels):
            if spec.ld_tier == LD_TIER_IN_SAMPLE:
                R_fit, maf_fit, r_fit_sha = R_gen, maf_gen, r_used_hash(R_gen)
            else:
                R_fit, oos_maf = _load_oos(oos_dir, pre, spec.ld_tier, n_var, R_gen,
                                           synthetic=args.synthetic_oos, rng=oos_rng)
                maf_fit = oos_maf if oos_maf is not None else maf_gen
                r_fit_sha = r_used_hash(R_fit)
            cell = make_stress_cell(spec, pre, R_gen, K=HEADLINE_K, beta=beta,
                                    n_samples=HEADLINE_N, base_seed=BASE_SEED, r_fit_sha256=r_fit_sha)
            sqrt_cov = sqrt_cov_gen  # gen reference is identical across cells of a locus
            nonok_cell.update({(pre, clabel, m): [0, 0] for m in METHODS})
            err_cell.update({(pre, clabel, m): 0 for m in METHODS})
            for rep in range(args.reps):
                if validate_replicate(results_dir, cell, rep, n_var):
                    sim_df = read_replicate(results_dir, cell, rep)
                    sim = SimResult(z=sim_df["z"].to_numpy(), beta=sim_df["beta_true"].to_numpy(),
                                    causal_idx=np.flatnonzero(sim_df["is_causal"].to_numpy()))
                    results = reconstruct_results(results_dir, cell, rep)
                    n_skipped += 1
                else:
                    if cleanup_partial_replicate(results_dir, cell, rep):
                        n_cleaned += 1
                    try:
                        sim, results = run_stress_replicate(
                            cell, R_gen, R_fit, maf_gen, maf_fit, rep, sqrt_cov_gen=sqrt_cov)
                        persist_replicate(results_dir, cell, rep, sim, results)
                    except SystemExit:
                        raise
                    except BaseException as e:
                        arts = ",".join(str(p) for p in replicate_artifact_paths(results_dir, cell, rep))
                        raise _stop(f"Replicate failed for locus={pre} cell={clabel} rep={rep} "
                                    f"error={type(e).__name__}: {e} | artifacts={arts}")
                    n_recomputed += 1
                _check_purity_invariant(results, pre, clabel, rep)
                for name, res in results.items():
                    nonok[(clabel, name)][1] += 1
                    nonok_cell[(pre, clabel, name)][1] += 1
                    if res.status != "ok":
                        nonok[(clabel, name)][0] += 1
                        nonok_cell[(pre, clabel, name)][0] += 1
                    if res.status == "error":
                        err_pooled[(clabel, name)] += 1
                        err_cell[(pre, clabel, name)] += 1
                if _peak_gb() > RAM_BUDGET_GB:
                    raise _stop(f"peak RAM {_peak_gb():.1f}GB > {RAM_BUDGET_GB}GB at {pre}/{clabel}/{rep}")
            # Retain failed runs in the status counts and omit them from recovery metrics.
            for name in METHODS:
                nok, tot = nonok_cell[(pre, clabel, name)]
                err = err_cell[(pre, clabel, name)]
                if tot and (nok / tot > NONCONV_NOTE or err):
                    print(f"  NOTE {pre}/{clabel} {name}: non-OK {nok}/{tot} "
                          f"(error={err}). Excluded from G2 metrics")
        dt = time.perf_counter() - t_loc
        per_locus_min.append({"prefix": pre, "minutes": round(dt / 60, 2)})
        print(f"[{li+1}/{len(loci)}] {pre}: {len(specs)} cells x {args.reps} reps in {dt/60:.1f} min "
              f"(peakRAM {_peak_gb():.2f}GB)")
        del R_gen, sqrt_cov_gen, blk

    summary = {
        "status": "complete",
        "command": " ".join(sys.argv),
        "git_commit": _git_commit(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(), "platform": platform.platform(),
        "python": platform.python_version(),
        "beta": beta, "K": HEADLINE_K, "n_samples": HEADLINE_N, "base_seed": BASE_SEED,
        "manifest_sha256": _sha256_file(Path(args.manifest)),
        "gate_config_sha256": _sha256_file(GATE_CONFIG),
        "n_loci": len(loci), "reps": args.reps, "cells": cell_labels,
        "shard": args.shard, "methods": list(METHODS), "results_dir": str(results_dir),
        "smoke_synthetic_oos": bool(args.synthetic_oos),
        "nonok_pooled": {f"{c}/{m}": nonok[(c, m)] for (c, m) in nonok},
        "error_pooled": {f"{c}/{m}": err_pooled[(c, m)] for (c, m) in err_pooled if err_pooled[(c, m)]},
        "reps_skipped_already_valid": n_skipped, "reps_recomputed": n_recomputed,
        "partial_reps_cleaned": n_cleaned, "runtime_min_per_locus": per_locus_min,
        "elapsed_min": round((time.perf_counter() - t_start) / 60, 1),
        "peak_ram_gb": round(_peak_gb(), 2),
    }
    name = f"run_summary.shard{shard_i}of{shard_n}.json" if args.shard else "run_summary.json"
    (results_dir / name).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"GRID DONE: {summary['elapsed_min']} min, peakRAM {summary['peak_ram_gb']}GB; "
          f"skipped={n_skipped} recomputed={n_recomputed} cleaned={n_cleaned}; -> {results_dir/name}")
    if args.synthetic_oos:
        print("WARNING: --synthetic-oos => PLUMBING ONLY; this run is NOT a valid G2 verdict.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
