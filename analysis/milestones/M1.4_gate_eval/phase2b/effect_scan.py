"""Compare pilot effect sizes after low power at z = 5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.harness import gates
from concord.harness.placement import NEUTRAL
from concord.harness.rss_simulate import precompute_sqrt, simulate_rss
from concord.harness.rused import build_R_used
from concord.harness.seeds import derive_seed
from concord.harness.ukbb_ld import window_block
from concord.methods import rsparsepro, susie_inf

BASE_SEED = 20260604
N = 100_000
ROOT = Path("results/studies/M1.4_gate_eval")
INFO_DIR = "data/ukbb_ld/baselineLF_info"
SCAN_METHODS = {"susie_inf": susie_inf, "rsparsepro": rsparsepro}
EMIT_TARGET = 0.90        # "well-powered": SuSiE-family CS-emission >= this
DEFAULT_ZS = [6.0, 8.0, 11.0, 14.0]
REPS = 20


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def scan_locus(pre, d, maf_lookup, zs):
    blk = window_block(pre, d["bp_start"], d["bp_end"], validate=True)
    R = build_R_used(blk.R)
    sqrt_cov = precompute_sqrt(R)
    maf, _ = pair_window_maf(blk.snps, maf_lookup)
    out = {z: {m: {"emit": 0, "cov": 0, "covgiven": 0} for m in SCAN_METHODS} for z in zs}
    for z in zs:
        beta = z / np.sqrt(N)
        for rep in range(REPS):
            rng = np.random.default_rng(derive_seed(BASE_SEED, f"effscan:{pre}:{z}", rep))
            sim = simulate_rss(R, maf, N, 1, beta, 0.0, rng, regime=NEUTRAL, _sqrt_cov=sqrt_cov)
            c = sim.causal_idx
            for m, mod in SCAN_METHODS.items():
                res = mod.run(sim.z, R, n=float(N), maf=maf)
                emitted = len(gates._cs_at_level(res, gates.CS_COVERAGE_LEVEL)) >= 1
                covered = gates.causal_covered(res, c)
                out[z][m]["emit"] += int(emitted)
                out[z][m]["cov"] += int(covered)
                out[z][m]["covgiven"] += int(covered and emitted)
    del R, sqrt_cov, blk
    return out


def main() -> int:
    zs = [float(x) for x in sys.argv[1:]] or DEFAULT_ZS
    bs = json.loads((ROOT / "phase2a" / "beta_selection.json").read_text())
    man = {d["prefix"]: d for d in json.loads((ROOT / "phase2a" / "manifest.json").read_text())["loci"]}
    probe_ids = [d["prefix"] for d in bs["probe_loci"]]
    windows = [(_chrom_of(p), man[p]["bp_start"], man[p]["bp_end"]) for p in probe_ids]
    maf_lookup = load_baselinelf_af_for_windows(INFO_DIR, windows)
    print(f"effect scan zs={zs} | {probe_ids} | {REPS} reps/locus | methods={list(SCAN_METHODS)}")

    agg = {z: {m: {"emit": 0, "cov": 0, "covgiven": 0} for m in SCAN_METHODS} for z in zs}
    for pre in probe_ids:
        loc = scan_locus(pre, man[pre], maf_lookup, zs)
        for z in zs:
            for m in SCAN_METHODS:
                for k in ("emit", "cov", "covgiven"):
                    agg[z][m][k] += loc[z][m][k]
        print(f"  {pre} done")

    n_tot = REPS * len(probe_ids)
    table = {}
    print(f"\n{'z':>5} {'method':>11} {'emit':>6} {'uncondCov':>10} {'condCov':>9}")
    for z in zs:
        table[str(z)] = {}
        for m in SCAN_METHODS:
            emit = agg[z][m]["emit"] / n_tot
            uncond = agg[z][m]["cov"] / n_tot
            cond = (agg[z][m]["covgiven"] / agg[z][m]["emit"]) if agg[z][m]["emit"] else float("nan")
            table[str(z)][m] = {"emit": emit, "uncond_cov": uncond, "cond_cov": cond}
            print(f"{z:>5} {m:>11} {emit:>6.3f} {uncond:>10.3f} {cond:>9.3f}")

    # Selection rule: smallest z with SuSiE-family (susie_inf proxy) emit >= EMIT_TARGET.
    chosen = None
    for z in sorted(zs):
        if table[str(z)]["susie_inf"]["emit"] >= EMIT_TARGET:
            chosen = z
            break
    out = {"reps_per_locus": REPS, "probe_loci": probe_ids, "zs": zs,
           "emit_target": EMIT_TARGET, "selection_criterion":
           "smallest z with susie_inf CS-emission >= 0.90 (coverage-blind, well-powered)",
           "table": table, "chosen_z_proxy": chosen,
           "chosen_beta_proxy": (None if chosen is None else chosen / np.sqrt(N))}
    (ROOT / "phase2b" / "effect_scan.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nchosen z (susie_inf emit>={EMIT_TARGET}): {chosen}  -> wrote phase2b/effect_scan.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
