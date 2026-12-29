"""Check matched LD, allele frequencies and pilot resource requirements."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.harness.g1_cells import make_cell, run_replicate
from concord.harness.rused import build_R_used, verify_R_used, verify_savetxt_roundtrip
from concord.harness.ukbb_ld import window_block

BASE_SEED = 20260604
OUT = Path("results/studies/M1.4_gate_eval/phase2a")
INFO_DIR = "data/ukbb_ld/baselineLF_info"
MAF_FLOOR = 0.99
RAM_BUDGET_GB = 6.0          # keep well under the 8 GB host


def _peak_gb() -> float:
    # Cross-platform (Linux ru_maxrss is KiB, macOS bytes); see harness.resources.
    from concord.harness.resources import peak_rss_gb
    return peak_rss_gb()


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def main() -> int:
    man = json.loads((OUT / "manifest.json").read_text())["loci"]
    print(f"manifest loci: {len(man)}")

    # Reuse one loaded window per locus for inventory and allele-frequency checks.
    inv_records, maf_records = [], []
    windows = [(_chrom_of(d["prefix"]), d["bp_start"], d["bp_end"]) for d in man]
    lookup = load_baselinelf_af_for_windows(INFO_DIR, windows)
    print(f"baselineLF lookup size: {len(lookup)}")

    cache = {}   # prefix -> (R_used, snps) reused by the preflight
    for d in man:
        pre = d["prefix"]
        blk = window_block(pre, d["bp_start"], d["bp_end"], validate=True)
        Ru = build_R_used(blk.R)
        inv = verify_R_used(Ru)
        inv["roundtrip_exact"] = bool(verify_savetxt_roundtrip(Ru))
        inv["prefix"] = pre
        inv_records.append(inv)
        if not (inv["ok"] and inv["roundtrip_exact"]):
            _dump(inv_records, maf_records, None)
            raise SystemExit(f"STOP: R_used invariant failure on {pre}: {inv}")

        maf, rate = pair_window_maf(blk.snps, lookup)
        rec = {"prefix": pre, "p": int(blk.R.shape[0]), "match_rate": rate,
               "eligible_maf_ge_0p01": int(np.nansum(maf >= 0.01))}
        maf_records.append(rec)
        cache[pre] = (Ru, maf, d)
        print(f"{pre}: invariants ok={inv['ok']} recon={inv['recon_max']:.1e} "
              f"match_rate={rate:.4f} eligible={rec['eligible_maf_ge_0p01']}")
        if rate < MAF_FLOOR:
            _dump(inv_records, maf_records, None)
            raise SystemExit(f"STOP: MAF match rate {rate:.4f} < {MAF_FLOOR} on {pre}")

    # Probe the largest tail locus for resource feasibility.
    tail_by_size = max(man, key=lambda d: d["npz_size"])["prefix"]
    tail_by_dens = max(man, key=lambda d: d["mean_abs_offdiag_R"])["prefix"]
    tails = list(dict.fromkeys([tail_by_size, tail_by_dens]))
    pre_records = []
    for pre in tails:
        Ru, maf, d = cache[pre]
        cell = make_cell("G1b", pre, Ru, BASE_SEED)
        t0 = time.perf_counter()
        sim, results = run_replicate(cell, Ru, maf, rep_id=0)
        total = time.perf_counter() - t0
        per_method = {n: {"runtime_s": round(r.runtime_s, 2), "status": r.status,
                          "n_cs95": sum(1 for c in r.credible_sets if abs(c.coverage_level-0.95) < 1e-3)}
                      for n, r in results.items()}
        rec = {"prefix": pre, "p": int(Ru.shape[0]), "npz_MB": round(d["npz_size"]/1e6),
               "mean_abs_offdiag_R": d["mean_abs_offdiag_R"], "total_runtime_s": round(total, 1),
               "peak_rss_gb": round(_peak_gb(), 2), "per_method": per_method,
               "causal_idx": int(sim.causal_idx[0])}
        pre_records.append(rec)
        print(f"PREFLIGHT {pre}: p={Ru.shape[0]} peakRAM={rec['peak_rss_gb']}GB "
              f"runtime={total:.1f}s methods={per_method}")
        if _peak_gb() > RAM_BUDGET_GB:
            _dump(inv_records, maf_records, pre_records)
            raise SystemExit(f"STOP: preflight peak RAM {_peak_gb():.1f}GB > {RAM_BUDGET_GB}GB on {pre}")

    _dump(inv_records, maf_records, pre_records)
    print("VERIFY OK: all invariants pass; all MAF rates >= 0.99; preflight within budget")
    return 0


def _dump(inv, maf, pre):
    (OUT / "invariants.json").write_text(json.dumps(inv, indent=2, sort_keys=True) + "\n")
    (OUT / "matchrates.json").write_text(json.dumps(
        {"floor": MAF_FLOOR, "loci": maf,
         "min_rate": (min(m["match_rate"] for m in maf) if maf else None)}, indent=2) + "\n")
    if pre is not None:
        (OUT / "preflight.json").write_text(json.dumps(
            {"ram_budget_gb": RAM_BUDGET_GB, "tails": pre}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
