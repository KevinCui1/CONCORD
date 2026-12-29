"""Measure how often each method reports a credible set at the initial effect size."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.harness import gates
from concord.harness.g1_cells import METHODS, make_cell, run_replicate
from concord.harness.rss_simulate import precompute_sqrt
from concord.harness.rused import build_R_used
from concord.harness.ukbb_ld import window_block

BASE_SEED = 20260604
ROOT = Path("results/studies/M1.4_gate_eval")
INFO_DIR = "data/ukbb_ld/baselineLF_info"
REPS = 30


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def main() -> int:
    bs = json.loads((ROOT / "phase2a" / "beta_selection.json").read_text())
    man = {d["prefix"]: d for d in json.loads((ROOT / "phase2a" / "manifest.json").read_text())["loci"]}
    probe_ids = [d["prefix"] for d in bs["probe_loci"]]
    print(f"coverage diagnostic on {probe_ids} | {REPS} reps | z=5.0 (G1b matched anchor)")

    per = {m: {"cov": [], "emit": [], "zero": [], "covsize": [], "maxsize": [], "cpip": []}
           for m in METHODS}
    for pre in probe_ids:
        d = man[pre]
        blk = window_block(pre, d["bp_start"], d["bp_end"], validate=True)
        R = build_R_used(blk.R)
        sqrt_cov = precompute_sqrt(R)
        maf, rate = pair_window_maf(blk.snps, load_baselinelf_af_for_windows(
            INFO_DIR, [(_chrom_of(pre), d["bp_start"], d["bp_end"])]))
        cell = make_cell("G1b", pre, R, BASE_SEED)            # beta = G1B_BETA (z=5.0)
        loc = {m: {"cov": 0, "emit": 0, "covsize": [], "maxsize": [], "cpip": []} for m in METHODS}
        for rep in range(REPS):
            sim, results = run_replicate(cell, R, maf, rep, sqrt_cov=sqrt_cov)
            c = sim.causal_idx
            for m, res in results.items():
                n_cs95 = len(gates._cs_at_level(res, gates.CS_COVERAGE_LEVEL))
                covered = gates.causal_covered(res, c)
                loc[m]["cov"] += int(covered)
                loc[m]["emit"] += int(n_cs95 >= 1)
                if covered:
                    loc[m]["covsize"].append(gates.covering_cs_size(res, c))
                loc[m]["maxsize"].append(gates.max_cs_size(res))
                loc[m]["cpip"].append(float(res.pip[int(c[0])]))
        for m in METHODS:
            cov = loc[m]["cov"] / REPS; emit = loc[m]["emit"] / REPS
            per[m]["cov"].append(cov); per[m]["emit"].append(emit); per[m]["zero"].append(1 - emit)
            per[m]["covsize"] += loc[m]["covsize"]; per[m]["maxsize"] += loc[m]["maxsize"]
            per[m]["cpip"] += loc[m]["cpip"]
            print(f"  {pre} {m}: coverage={cov:.3f} emit95CS={emit:.3f} "
                  f"medCovCS={np.median(loc[m]['covsize']) if loc[m]['covsize'] else float('nan')} "
                  f"medMaxCS={np.median(loc[m]['maxsize']):.0f} meanCausalPIP={np.mean(loc[m]['cpip']):.3f}")
        del R, sqrt_cov, blk

    out = {"reps": REPS, "z": 5.0, "probe_loci": probe_ids, "per_method": {}}
    print("\n== POOLED (3 loci) ==")
    for m in METHODS:
        pooled_cov = float(np.mean(per[m]["cov"]))
        pooled_emit = float(np.mean(per[m]["emit"]))
        out["per_method"][m] = {
            "coverage_pooled": pooled_cov,
            "per_locus_coverage": per[m]["cov"],
            "cs_emit_rate_pooled": pooled_emit,
            "zero_cs_rate_pooled": float(np.mean(per[m]["zero"])),
            "median_covering_cs_size": (float(np.median(per[m]["covsize"])) if per[m]["covsize"] else None),
            "median_max_cs_size": float(np.median(per[m]["maxsize"])),
            "mean_causal_pip": float(np.mean(per[m]["cpip"])),
        }
        o = out["per_method"][m]
        print(f"{m}: coverage={pooled_cov:.3f}  emit95CS={pooled_emit:.3f}  "
              f"zeroCS={o['zero_cs_rate_pooled']:.3f}  medCovCS={o['median_covering_cs_size']}  "
              f"medMaxCS={o['median_max_cs_size']:.0f}  meanCausalPIP={o['mean_causal_pip']:.3f}")
    (ROOT / "phase2b" / "coverage_diag.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {ROOT/'phase2b'/'coverage_diag.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
