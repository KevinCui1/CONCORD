"""Check the single-causal pilot effect size using power alone."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.harness.placement import NEUTRAL
from concord.harness.rss_simulate import precompute_sqrt, simulate_rss
from concord.harness.rused import build_R_used
from concord.harness.seeds import derive_seed
from concord.harness.ukbb_ld import window_block
from concord.methods import rsparsepro, susie_inf, susie_rss

BASE_SEED = 20260604
N = 100_000
REPS = 50
PIP_POWER_LEVEL = 0.9
BAND = (0.35, 0.90)
SUSIE_FAMILY = ("susie_rss", "susie_inf")
METHODS = {"susie_rss": susie_rss, "susie_inf": susie_inf, "rsparsepro": rsparsepro}
ROOT = Path("results/studies/M1.4_gate_eval")
OUT = ROOT / "phase2a" / "beta_selection.json"
INFO_DIR = "data/ukbb_ld/baselineLF_info"


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def pick_probe_loci(loci: list[dict]) -> list[dict]:
    """3 probe loci: lower-median window-span within each LD-density (mean|R|) tertile."""
    by_density = sorted(loci, key=lambda d: d["mean_abs_offdiag_R"])
    n = len(by_density)
    tert = n // 3
    chosen = []
    for t in range(3):
        group = by_density[t * tert: (t + 1) * tert] if t < 2 else by_density[2 * tert:]
        by_span = sorted(group, key=lambda d: d["window_span_bp"])
        pick = by_span[(len(by_span) - 1) // 2]            # lower-median window span
        chosen.append({**pick, "density_tertile": t})
    return chosen


def power_at_locus(prefix, bp_start, bp_end, maf_lookup, z_target):
    """Return {method: power-at-PIP>=0.9 over REPS reps} for one locus at the given z (β=z/√N)."""
    blk = window_block(prefix, bp_start, bp_end, validate=True)
    R = build_R_used(blk.R)
    sqrt_cov = precompute_sqrt(R)
    maf, rate = pair_window_maf(blk.snps, maf_lookup)
    beta = float(z_target) / np.sqrt(N)
    hits = {m: 0 for m in METHODS}
    for rep in range(REPS):
        rng = np.random.default_rng(derive_seed(BASE_SEED, f"beta_guard:{prefix}:{z_target}", rep))
        sim = simulate_rss(R, maf, N, 1, beta, 0.0, rng, regime=NEUTRAL, _sqrt_cov=sqrt_cov)
        c = int(sim.causal_idx[0])
        for name, mod in METHODS.items():
            res = mod.run(sim.z, R, n=float(N), maf=maf)
            if float(res.pip[c]) >= PIP_POWER_LEVEL:       # power-at-PIP>=0.9 ONLY (no coverage)
                hits[name] += 1
    return {m: hits[m] / REPS for m in METHODS}, rate


def run_z(probe, maf_lookup, z_target):
    per_locus = {}
    for d in probe:
        pw, rate = power_at_locus(d["prefix"], d["bp_start"], d["bp_end"], maf_lookup, z_target)
        per_locus[d["prefix"]] = {"power": pw, "match_rate": rate}
        print(f"  z={z_target} {d['prefix']}: power={ {k: round(v,3) for k,v in pw.items()} }")
    pooled = {m: float(np.mean([per_locus[p]["power"][m] for p in per_locus])) for m in METHODS}
    return pooled, per_locus


def in_band(pooled) -> bool:
    return all(BAND[0] <= pooled[m] <= BAND[1] for m in SUSIE_FAMILY)


def main() -> int:
    man = json.loads((ROOT / "phase2a" / "manifest.json").read_text())["loci"]
    probe = pick_probe_loci(man)
    probe_ids = [d["prefix"] for d in probe]

    probe_constraint = ("coverage is not consulted during beta selection; only power-at-PIP>=0.9 is computed "
                "for this probe. No cross-method difference computed.")
    plan = {
        "status": "pre-run",
        "rule": ("lower-median window-span locus within each of 3 LD-density tertiles "
                 "(tertiles by realized mean_abs_offdiag_R)"),
        "probe_loci": [{"prefix": d["prefix"], "density_tertile": d["density_tertile"],
                        "mean_abs_offdiag_R": d["mean_abs_offdiag_R"],
                        "window_span_bp": d["window_span_bp"]} for d in probe],
        "primary_z": 5.0, "reps": REPS, "N": N, "band": list(BAND),
        "susie_family": list(SUSIE_FAMILY), "probe_constraint": probe_constraint, "base_seed": BASE_SEED,
    }
    OUT.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Probe configuration written before probe replicates: {probe_ids}")

    windows = [(_chrom_of(d["prefix"]), d["bp_start"], d["bp_end"]) for d in probe]
    maf_lookup = load_baselinelf_af_for_windows(INFO_DIR, windows)

    # z = 5.0 primary; single permitted step per the rule.
    t0 = time.perf_counter()
    z_tables = {}
    pooled, per_locus = run_z(probe, maf_lookup, 5.0)
    z_tables["5.0"] = {"pooled": pooled, "per_locus": per_locus}
    print(f"z=5.0 pooled power: { {k: round(v,3) for k,v in pooled.items()} }")

    frozen_z = None
    if in_band(pooled):
        frozen_z = 5.0
    else:
        fam_mean = float(np.mean([pooled[m] for m in SUSIE_FAMILY]))
        if fam_mean > BAND[1]:
            order = [4.5, 4.0]            # saturated -> step down
        else:
            order = [5.5]                 # under-powered -> step up
        for z in order:
            pooled, per_locus = run_z(probe, maf_lookup, z)
            z_tables[str(z)] = {"pooled": pooled, "per_locus": per_locus}
            print(f"z={z} pooled power: { {k: round(v,3) for k,v in pooled.items()} }")
            if in_band(pooled):
                frozen_z = z
                break

    elapsed = round(time.perf_counter() - t0, 1)
    result = dict(plan)
    result.update({
        "status": "done" if frozen_z is not None else "STOP",
        "z_power_tables": z_tables,
        "frozen_z": frozen_z,
        "frozen_beta": (None if frozen_z is None else float(frozen_z) / np.sqrt(N)),
        "elapsed_s": elapsed,
    })
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    if frozen_z is None:
        print(f"STOP: no z in {{4.0,4.5,5.0,5.5}} yields SuSiE-family power in {BAND}")
        return 2
    print(f"FROZEN z={frozen_z}  beta={float(frozen_z)/np.sqrt(N):.6f}  ({elapsed}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
