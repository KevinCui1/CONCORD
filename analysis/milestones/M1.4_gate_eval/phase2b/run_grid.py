"""Run the matched-LD null and single-causal simulations, optionally by shard."""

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
    GATE_KINDS, METHODS, cleanup_partial_replicate, make_cell, persist_replicate,
    reconstruct_results, replicate_artifact_paths, run_replicate, validate_replicate,
)
from concord.harness.io_intermediates import read_replicate
from concord.harness.rss_simulate import SimResult, precompute_sqrt
from concord.harness.rused import build_R_used, r_used_hash
from concord.harness.ukbb_ld import window_block

BASE_SEED = 20260604
ROOT = Path("results/studies/M1.4_gate_eval")
MANIFEST = ROOT / "phase2a" / "manifest.json"
INVARIANTS = ROOT / "phase2a" / "invariants.json"
BETA_SELECTION = ROOT / "phase2a" / "beta_selection.json"
GATE_CONFIG = Path("results/studies/M1.0_scaffold/gate_config.yaml")
DEFAULT_RESULTS = ROOT / "phase2b" / "results"
LD_DIR = Path("data/ukbb_ld")
INFO_DIR = "data/ukbb_ld/baselineLF_info"
NATIVE_THRESHOLD = {"susie_rss": 0.5, "susie_inf": 0.5, "rsparsepro": 0.7}
NONOK_MAX = 0.05
# Stop a worker if estimated memory use exceeds the host limit.
RAM_BUDGET_GB = 16.0


def _peak_gb() -> float:
    # Cross-platform (Linux ru_maxrss is KiB, macOS bytes); see harness.resources.
    from concord.harness.resources import peak_rss_gb
    return peak_rss_gb()


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else "uncommitted"
    except Exception:
        return "unknown"


def _stop(msg: str) -> "SystemExit":
    """Structured STOP: emit a single-line machine-greppable context (I6) then SystemExit."""
    return SystemExit(f"STOP: {msg}")


def load_frozen_beta() -> tuple[float, float]:
    bs = json.loads(BETA_SELECTION.read_text())
    if bs.get("status") != "done" or bs.get("frozen_z") is None:
        raise _stop(f"beta_selection.json status={bs.get('status')} frozen_z="
                    f"{bs.get('frozen_z')}. Freeze the effect size first")
    return float(bs["frozen_beta"]), float(bs["frozen_z"])


def preflight(loci: list[dict]) -> dict[str, str]:
    """I4: verify every prerequisite exists + is self-consistent BEFORE the expensive loop.

    Returns {prefix: recorded R_used sha256} from invariants.json (checked per locus in the loop).
    Raises a structured STOP on the first missing/contradictory prerequisite.
    """
    for p in (BETA_SELECTION, MANIFEST, INVARIANTS, GATE_CONFIG):
        if not p.exists():
            raise _stop(f"preflight: required file missing: {p}")
    inv = {d["prefix"]: d for d in json.loads(INVARIANTS.read_text())}
    info_dir = Path(INFO_DIR)
    if not info_dir.is_dir():
        raise _stop(f"preflight: baselineLF info dir missing: {info_dir}")
    sha_by_prefix: dict[str, str] = {}
    for d in loci:
        pre = d["prefix"]
        npz, gz = LD_DIR / f"{pre}.npz", LD_DIR / f"{pre}.gz"
        if not npz.exists():
            raise _stop(f"preflight: LD matrix missing for {pre}: {npz}")
        if not gz.exists():
            raise _stop(f"preflight: LD metadata missing for {pre}: {gz}")
        info = info_dir / f"UKBB.{_chrom_of(pre)}.info"
        if not info.exists():
            raise _stop(f"preflight: baselineLF MAF file missing for {pre}: {info}")
        rec = inv.get(pre)
        if rec is None or "sha256" not in rec:
            raise _stop(f"preflight: no recorded R_used sha256 for {pre} in invariants.json")
        sha_by_prefix[pre] = rec["sha256"]
    print(f"preflight OK: {len(loci)} loci have .npz/.gz + baselineLF info + recorded R_used hash")
    return sha_by_prefix


def _check_purity_invariant(results, prefix, kind, rep_id):
    for name, res in results.items():
        thr = NATIVE_THRESHOLD[name]
        for cs in res.credible_sets:
            if cs.passes_native_threshold and cs.purity_min_abs_corr < thr - 1e-6:
                raise _stop(
                    f"Purity check failed for locus={prefix} gate={kind} method={name} "
                    f"rep={rep_id} purity={cs.purity_min_abs_corr:.4f} < native {thr}"
                )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--max-loci", type=int, default=None)
    ap.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS))
    ap.add_argument("--shard", type=str, default=None,
                    help="round-robin shard 'I/N' (0-based I): process loci[I::N] only. "
                         "Pure scheduling. Disjoint loci use separate cell directories with identical "
                         "seeds/threads/outputs => bit-identical to the serial run.")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    frozen_beta, frozen_z = load_frozen_beta()
    loci = json.loads(MANIFEST.read_text())["loci"]
    if args.max_loci:
        loci = loci[: args.max_loci]
    shard_i = shard_n = None
    if args.shard:
        try:
            shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        except ValueError:
            raise _stop(f"bad --shard {args.shard!r}: expected 'I/N'")
        if not (0 <= shard_i < shard_n):
            raise _stop(f"bad --shard {args.shard}: need 0 <= I < N")
        loci = loci[shard_i::shard_n]   # round-robin partition: disjoint + complete across shards
        print(f"shard {shard_i}/{shard_n}: {len(loci)} loci -> {[d['prefix'] for d in loci]}")
    sha_by_prefix = preflight(loci)
    print(f"grid: {len(loci)} loci x {len(GATE_KINDS)} cells x {args.reps} reps x {len(METHODS)} "
          f"methods | frozen z={frozen_z} beta={frozen_beta:.6f} | results -> {results_dir}")

    # non-OK accounting: pooled {(kind, method): [n_nonok, n_total]} (report) AND
    # per-cell {(prefix, kind, method): [n_nonok, n_total]} (the STOP guard, I5).
    nonok = {(k, m): [0, 0] for k in GATE_KINDS for m in METHODS}
    nonok_cell: dict[tuple, list[int]] = {}
    n_skipped = n_recomputed = n_cleaned = 0
    per_locus_min: list[dict] = []
    t_start = time.perf_counter()

    for li, d in enumerate(loci):
        pre = d["prefix"]
        blk = window_block(pre, d["bp_start"], d["bp_end"], validate=True)
        R_used = build_R_used(blk.R)
        got = r_used_hash(R_used)
        if got != sha_by_prefix[pre]:
            raise _stop(f"R_used hash mismatch for {pre}: built {got} != recorded "
                        f"{sha_by_prefix[pre]} (stale/changed LD block). Rebuild the manifest")
        sqrt_cov = precompute_sqrt(R_used)
        windows = [(_chrom_of(pre), d["bp_start"], d["bp_end"])]
        maf, rate = pair_window_maf(blk.snps, load_baselinelf_af_for_windows(INFO_DIR, windows))
        t_loc = time.perf_counter()

        for kind in GATE_KINDS:
            beta = frozen_beta if kind == "G1b" else None
            cell = make_cell(kind, pre, R_used, BASE_SEED, beta=beta)
            n_var = int(np.asarray(R_used).shape[0])
            nonok_cell.update({(pre, kind, m): [0, 0] for m in METHODS})
            for rep in range(args.reps):
                if validate_replicate(results_dir, cell, rep, n_var):
                    sim_df = read_replicate(results_dir, cell, rep)
                    causal = np.flatnonzero(sim_df["is_causal"].to_numpy())
                    sim = SimResult(z=sim_df["z"].to_numpy(),
                                    beta=sim_df["beta_true"].to_numpy(), causal_idx=causal)
                    results = reconstruct_results(results_dir, cell, rep)
                    n_skipped += 1
                else:
                    removed = cleanup_partial_replicate(results_dir, cell, rep)
                    if removed:
                        n_cleaned += 1
                        print(f"  resume: cleaned partial rep {pre}/{kind}/{rep}: {removed}")
                    try:
                        sim, results = run_replicate(cell, R_used, maf, rep, sqrt_cov=sqrt_cov)
                        persist_replicate(results_dir, cell, rep, sim, results)
                    except SystemExit:
                        raise
                    except BaseException as e:
                        arts = ",".join(str(p) for p in
                                        replicate_artifact_paths(results_dir, cell, rep))
                        raise _stop(f"Replicate failed for locus={pre} gate={kind} rep={rep} "
                                    f"error={type(e).__name__}: {e} | artifacts={arts}")
                    n_recomputed += 1
                _check_purity_invariant(results, pre, kind, rep)
                for name, res in results.items():
                    nonok[(kind, name)][1] += 1
                    nonok_cell[(pre, kind, name)][1] += 1
                    if res.status != "ok":
                        nonok[(kind, name)][0] += 1
                        nonok_cell[(pre, kind, name)][0] += 1
                if _peak_gb() > RAM_BUDGET_GB:
                    raise _stop(f"peak RAM {_peak_gb():.1f}GB > {RAM_BUDGET_GB}GB at {pre}/{kind}/{rep}")
            # per-CELL non-OK STOP (I5): a single bad locus-cell trips, undiluted by clean loci.
            for name in METHODS:
                nok, tot = nonok_cell[(pre, kind, name)]
                if tot and nok / tot > NONOK_MAX:
                    raise _stop(f"non-OK fraction {nok}/{tot} > {NONOK_MAX} for method={name} in "
                                f"cell locus={pre} gate={kind} (per-cell guard, not diluted)")
        dt = time.perf_counter() - t_loc
        per_locus_min.append({"prefix": pre, "minutes": round(dt / 60, 2)})
        print(f"[{li+1}/{len(loci)}] {pre}: both cells x {args.reps} reps done in {dt/60:.1f} min "
              f"(peakRAM {_peak_gb():.2f}GB)")
        del R_used, sqrt_cov, blk

    summary = {
        "status": "complete",
        "command": " ".join(sys.argv),
        "git_commit": _git_commit(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "frozen_z": frozen_z, "frozen_beta": frozen_beta, "base_seed": BASE_SEED,
        "manifest_sha256": _sha256_file(MANIFEST),
        "gate_config_sha256": _sha256_file(GATE_CONFIG),
        "n_loci": len(loci), "reps": args.reps, "cells": list(GATE_KINDS),
        "shard": args.shard,
        "methods": list(METHODS), "results_dir": str(results_dir),
        "nonok_pooled": {f"{k}/{m}": nonok[(k, m)] for (k, m) in nonok},
        "nonok_per_cell_max": _max_nonok_cell(nonok_cell),
        "reps_skipped_already_valid": n_skipped,
        "reps_recomputed": n_recomputed,
        "partial_reps_cleaned": n_cleaned,
        "runtime_min_per_locus": per_locus_min,
        "elapsed_min": round((time.perf_counter() - t_start) / 60, 1),
        "peak_ram_gb": round(_peak_gb(), 2),
    }
    summary_name = (f"run_summary.shard{shard_i}of{shard_n}.json"
                    if args.shard else "run_summary.json")
    (results_dir / summary_name).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"GRID DONE: {summary['elapsed_min']} min, peakRAM {summary['peak_ram_gb']}GB; "
          f"skipped={n_skipped} recomputed={n_recomputed} cleaned={n_cleaned}; "
          f"summary -> {results_dir/summary_name}")
    return 0


def _max_nonok_cell(nonok_cell: dict) -> dict:
    """Worst per-(locus,gate,method) non-OK fraction, for the summary."""
    worst = {"fraction": 0.0, "cell": None}
    for (pre, kind, m), (nok, tot) in nonok_cell.items():
        frac = (nok / tot) if tot else 0.0
        if frac > worst["fraction"]:
            worst = {"fraction": frac, "cell": f"{pre}/{kind}/{m}", "counts": [nok, tot]}
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
