"""Evaluate null false positives and single-causal coverage with locus-level intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dataclasses import dataclass

from concord.harness import gates
from concord.harness.g1_cells import G1B_N, GATE_KINDS, METHODS, reconstruct_results
from concord.harness.inference import clustered_bootstrap_ci, mc_se_bernoulli, wilson_ci
from concord.harness.io_intermediates import read_replicate

BASE_SEED = 20260604
ROOT = Path("results/studies/M1.4_gate_eval")
MANIFEST = ROOT / "phase2a" / "manifest.json"
BETA_SELECTION = ROOT / "phase2a" / "beta_selection.json"
RESULTS_DIR = ROOT / "phase2b" / "results"
OUT = ROOT / "phase2a" / "gate_results.json"
NATIVE_THRESHOLD = {"susie_rss": 0.5, "susie_inf": 0.5, "rsparsepro": 0.7}
HARNESS_ERR_CS_FRAC = 0.5     # coverage>0.97 with mean max-CS fraction >= this => debug signature
PIP_POWER_LEVEL = 0.9
# G1a "fraction of variants with PIP>=0.5 ~ 0" operationalization (I2). gate_config states "~ 0"
# with no frozen number; this is the blind operationalization of "approximately zero" (set before
# any G1a metric was computed, so not tuned to results). It is enforced in the PASS decision and is
# in practice subsumed by confident_fp<=0.05 (any rep with a PIP>=0.5 variant is a confident FP).
FRAC_PIP_APPROX_ZERO = 1e-3


@dataclass(frozen=True)
class _CellRef:
    """Minimal stand-in carrying just the content-address so io helpers find the cell dir."""
    hash: str


def _discover_cells():
    """Load saved cells and reject conflicting hashes for the same locus and condition."""
    found = {k: {} for k in GATE_KINDS}
    extras = []
    for cdir in sorted(RESULTS_DIR.glob("cell=*")):
        man = json.loads((cdir / "manifest.json").read_text())
        kind, ld = man.get("gate"), man.get("ld_id")
        h = cdir.name.split("=", 1)[1]
        if kind not in found:
            extras.append((kind, ld, h))
            continue
        if ld in found[kind] and found[kind][ld][0].hash != h:
            raise SystemExit(
                f"STOP: duplicate cell for gate={kind} ld_id={ld}: hashes "
                f"{found[kind][ld][0].hash} and {h} both present. Mixed runs/configs in "
                f"{RESULTS_DIR}; refuse to evaluate")
        found[kind][ld] = (_CellRef(hash=h), man)
    return found, extras


def check_run_integrity(found, extras, loci, reps, frozen_beta, *, smoke: bool):
    """I3: refuse to evaluate an incomplete / mixed / mis-configured run (unless --smoke).

    Asserts the EXACT expected cell set ({G1a,G1b} x manifest loci), no extra/unknown cells, each
    cell's manifest (gate/K/beta/n_samples) matches the frozen config, and each cell has exactly
    ``reps`` replicate parquets {0..reps-1} (no missing, no extras). In ``--smoke`` mode the
    cell-set must be a non-empty SUBSET of the expected set (partial allowed) but every other
    invariant (no unknown cells, manifest match, exact rep range per present cell) still holds.
    """
    expected = {d["prefix"] for d in loci}
    if extras:
        raise SystemExit(f"STOP: unexpected non-gate cell(s) in results dir: {extras}")
    for kind in GATE_KINDS:
        present = set(found[kind])
        unknown = present - expected
        if unknown:
            raise SystemExit(f"STOP: {kind} has cells for loci not in the manifest: {sorted(unknown)}")
        if smoke:
            if not present:
                raise SystemExit(f"STOP: --smoke but no {kind} cells present")
        elif present != expected:
            missing = sorted(expected - present)
            raise SystemExit(f"STOP: {kind} incomplete. Missing loci {missing} "
                             f"(have {len(present)}/{len(expected)}); rerun the grid or pass --smoke")
        for ld, (ref, man) in found[kind].items():
            if man.get("gate") != kind:
                raise SystemExit(f"STOP: cell {ref.hash} gate={man.get('gate')} != {kind}")
            if int(man.get("n_samples", -1)) != G1B_N:
                raise SystemExit(f"STOP: cell {kind}/{ld} n_samples={man.get('n_samples')} != {G1B_N}")
            exp_K, exp_beta = (1, frozen_beta) if kind == "G1b" else (0, 0.0)
            if int(man.get("K", -1)) != exp_K:
                raise SystemExit(f"STOP: cell {kind}/{ld} K={man.get('K')} != {exp_K}")
            if abs(float(man.get("beta", -1)) - exp_beta) > 1e-12:
                raise SystemExit(f"STOP: cell {kind}/{ld} beta={man.get('beta')} != frozen {exp_beta}")
            cdir = RESULTS_DIR / f"cell={ref.hash}"
            rep_ids = sorted(int(p.stem) for p in cdir.glob("*.parquet")
                             if p.stem.isdigit())
            if rep_ids != list(range(reps)):
                raise SystemExit(f"STOP: cell {kind}/{ld} has reps {rep_ids[:3]}..{rep_ids[-3:]} "
                                 f"!= expected 0..{reps-1} (missing/extra replicates)")
    print(f"run integrity OK ({'smoke' if smoke else 'full'}): "
          f"{ {k: len(found[k]) for k in GATE_KINDS} } cells x {reps} reps; manifests match frozen config")


def _load_cells(reps):
    """Reconstruct per-(kind, locus) results + causal indices from the immutable intermediates.

    Uses only the persisted PIP/CS/causal tables (the LD matrix never re-enters the calculation).
    """
    cells, _extras = _discover_cells()
    data = {k: {} for k in GATE_KINDS}
    for kind in GATE_KINDS:
        for ld, (ref, man) in cells[kind].items():
            p = int(man["n_variants"])
            reps_results, causals = [], []
            for rep in range(reps):
                sim_df = read_replicate(RESULTS_DIR, ref, rep)
                causals.append(np.flatnonzero(sim_df["is_causal"].to_numpy()))
                reps_results.append(reconstruct_results(RESULTS_DIR, ref, rep))
            data[kind][ld] = {"p": p, "reps": reps_results, "causal": causals}
    return data


def _g1a_per_locus(reps_results, method):
    ok = [r[method] for r in reps_results if r[method].status == "ok"]
    return gates.g1a_locus_stats(ok), len(ok), len(reps_results)


def _g1b_per_locus(reps_results, causals, method, p):
    pairs = [(r[method], c) for r, c in zip(reps_results, causals) if r[method].status == "ok"]
    if not pairs:
        return {"coverage": float("nan"), "median_cs_size": float("nan"),
                "mean_max_cs_frac": float("nan")}, 0, len(reps_results), float("nan")
    res_list = [pr for pr, _ in pairs]
    cau_list = [c for _, c in pairs]
    ls = gates.g1b_locus_stats(res_list, cau_list, n_variants=p)
    # power-at-PIP>=0.9: fraction of OK reps where the causal variant's PIP >= 0.9
    power = float(np.mean([float(pr.pip[int(c[0])]) >= PIP_POWER_LEVEL
                           for pr, c in zip(res_list, cau_list)]))
    return ls, len(pairs), len(reps_results), power


def aggregate(data):
    """Return the full per-method, per-cell aggregate dict (deterministic; for re-agg check)."""
    g1a_thr = gates.g1a_thresholds()
    g1b_thr = gates.g1b_thresholds()
    out = {"thresholds": {**g1a_thr, **g1b_thr}, "G1a": {}, "G1b": {}}

    # G1a false-positive criterion.
    for m in METHODS:
        per_locus, fp_vals, mp_vals, frac_vals = [], [], [], []
        nonok_n = nonok_d = 0
        pooled_fp_k = pooled_fp_n = 0
        for pre, blob in data["G1a"].items():
            ls, n_ok, n_tot = _g1a_per_locus(blob["reps"], m)
            per_locus.append(ls)
            fp_vals.append(ls["confident_fp_rate"])
            mp_vals.append(ls["mean_pip"])
            frac_vals.append(ls["frac_pip_ge_0_5"])
            nonok_n += (n_tot - n_ok); nonok_d += n_tot
            pooled_fp_k += int(round(ls["confident_fp_rate"] * n_ok)); pooled_fp_n += n_ok
        method_stats = gates.g1a_method_stats(per_locus)
        fp_point = method_stats["confident_fp_rate"]
        boot = clustered_bootstrap_ci(fp_vals, seed=BASE_SEED)
        out["G1a"][m] = {
            "confident_fp_rate": fp_point,
            "frac_pip_ge_0_5": method_stats["frac_pip_ge_0_5"],
            "mean_pip": method_stats["mean_pip"],
            "n_loci": method_stats["n_loci"],
            "nonok": [nonok_n, nonok_d],
            "clustered_ci_confident_fp": boot,
            "wilson_ci_confident_fp": wilson_ci(pooled_fp_k, pooled_fp_n),
            "mc_se_confident_fp": mc_se_bernoulli(fp_point, pooled_fp_n),
            "pass_confident_fp": bool(fp_point <= g1a_thr["confident_fp_max"]),
            "pass_mean_pip": bool(method_stats["mean_pip"] <= g1a_thr["mean_pip_max"]),
            "pass_frac_pip_ge_0_5": bool(method_stats["frac_pip_ge_0_5"] <= FRAC_PIP_APPROX_ZERO),
            "frac_pip_approx_zero_bar": FRAC_PIP_APPROX_ZERO,
        }
        # All three G1a criteria govern the PASS decision (confident-FP, mean PIP, frac PIP>=0.5).
        out["G1a"][m]["PASS"] = bool(out["G1a"][m]["pass_confident_fp"]
                                     and out["G1a"][m]["pass_mean_pip"]
                                     and out["G1a"][m]["pass_frac_pip_ge_0_5"])

    # G1b coverage criterion.
    for m in METHODS:
        cov_vals, med_vals, frac_vals, power_vals = [], [], [], []
        emit_vals, cond_vals = [], []
        nonok_n = nonok_d = 0
        pooled_cov_k = pooled_cov_n = 0
        pooled_pow_k = pooled_pow_n = 0
        for pre, blob in data["G1b"].items():
            ls, n_ok, n_tot, power = _g1b_per_locus(blob["reps"], blob["causal"], m, blob["p"])
            cov_vals.append(ls["coverage"])
            emit_vals.append(ls.get("emission_rate", float("nan")))
            cond_vals.append(ls.get("conditional_coverage", float("nan")))
            if not np.isnan(ls["median_cs_size"]):
                med_vals.append(ls["median_cs_size"])
            frac_vals.append(ls.get("mean_max_cs_frac", float("nan")))
            power_vals.append(power)
            nonok_n += (n_tot - n_ok); nonok_d += n_tot
            if not np.isnan(ls["coverage"]):
                pooled_cov_k += int(round(ls["coverage"] * n_ok)); pooled_cov_n += n_ok
            if not np.isnan(power):
                pooled_pow_k += int(round(power * n_ok)); pooled_pow_n += n_ok
        cov_point = float(np.mean(cov_vals))
        boot = clustered_bootstrap_ci(cov_vals, seed=BASE_SEED)
        mean_max_frac = float(np.nanmean(frac_vals)) if len(frac_vals) else float("nan")
        power_point = float(np.mean(power_vals))
        emission_point = (float(np.nanmean(emit_vals))
                          if emit_vals and not np.all(np.isnan(emit_vals)) else float("nan"))
        cond_point = (float(np.nanmean(cond_vals))
                      if cond_vals and not np.all(np.isnan(cond_vals)) else float("nan"))
        out["G1b"][m] = {
            "coverage": cov_point,                                   # UNCONDITIONAL (gate metric)
            "per_locus_coverage": cov_vals,
            "emission_rate": emission_point,                         # M2: power quantity
            "conditional_coverage": cond_point,                      # M2: calibration quantity
            "per_locus_conditional_coverage": cond_vals,
            "median_cs_size": (float(np.median(med_vals)) if med_vals else float("nan")),
            "mean_max_cs_frac": mean_max_frac,
            "n_loci": len(cov_vals),
            "nonok": [nonok_n, nonok_d],
            "clustered_ci_coverage": boot,
            "wilson_ci_coverage": wilson_ci(pooled_cov_k, pooled_cov_n),
            "mc_se_coverage": mc_se_bernoulli(cov_point, pooled_cov_n),
            "power_at_pip_ge_0_9": power_point,
            "mc_se_power_at_pip_ge_0_9": mc_se_bernoulli(power_point, pooled_pow_n),
        }
        # D3 decision on the config-frozen UNCONDITIONAL coverage; over-conservatism / harness-error.
        floor = g1b_thr["coverage_hard_floor"]; cons = g1b_thr["coverage_conservative_flag"]
        harness_error = bool(cov_point > cons and mean_max_frac >= HARNESS_ERR_CS_FRAC)
        if cov_point < floor:
            decision = "HARD_FAIL"
        elif boot["lo"] >= floor:
            decision = "PASS"
        else:
            decision = "CONDITIONAL_PASS"
        out["G1b"][m]["over_conservative_flag"] = bool(cov_point > cons and not harness_error)
        out["G1b"][m]["harness_error_signature"] = harness_error
        out["G1b"][m]["decision"] = decision
        # M2 transparency (reported, NOT a separate frozen gate): conditional coverage also >= floor,
        # and the abstention gap. At a well-powered effect emission~1 => the two coverages coincide.
        out["G1b"][m]["conditional_coverage_ge_floor"] = bool(
            not np.isnan(cond_point) and cond_point >= floor)
        out["G1b"][m]["abstention_gap_uncond_minus_cond"] = float(cov_point - cond_point) if not (
            np.isnan(cond_point)) else float("nan")
    return out


def main() -> int:
    import argparse
    global RESULTS_DIR, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    ap.add_argument("--out", type=str, default=str(OUT))
    ap.add_argument("--smoke", action="store_true",
                    help="evaluation-test mode: allow a PARTIAL cell set (subset of the manifest). "
                         "Every other integrity invariant still holds. NOT for the real gate run.")
    args = ap.parse_args()
    RESULTS_DIR = Path(args.results_dir)
    OUT = Path(args.out)

    bs = json.loads(BETA_SELECTION.read_text())
    if bs.get("status") != "done":
        raise SystemExit(f"STOP: beta_selection status={bs.get('status')}")
    frozen_beta, frozen_z = float(bs["frozen_beta"]), float(bs["frozen_z"])
    loci = json.loads(MANIFEST.read_text())["loci"]
    summary = json.loads((RESULTS_DIR / "run_summary.json").read_text())
    reps = int(summary["reps"])

    # I3: refuse to evaluate an incomplete / mixed / mis-configured run (unless --smoke).
    found, extras = _discover_cells()
    check_run_integrity(found, extras, loci, reps, frozen_beta, smoke=args.smoke)

    data = _load_cells(reps)
    agg1 = aggregate(data)
    # re-aggregation bit-identical check: reload everything fresh and recompute.
    data2 = _load_cells(reps)
    agg2 = aggregate(data2)
    s1 = json.dumps(agg1, sort_keys=True)
    s2 = json.dumps(agg2, sort_keys=True)
    if s1 != s2:
        raise SystemExit("STOP: re-aggregation NOT bit-identical")

    n_eval = max((agg1["G1b"][m]["n_loci"] for m in METHODS), default=0)
    result = {
        "label": "G1b (in-sample matched anchor)",
        "smoke": bool(args.smoke),
        "frozen_z": frozen_z, "frozen_beta": frozen_beta, "base_seed": BASE_SEED,
        "reps": reps,
        "n_loci_manifest": len(loci),
        "n_loci_evaluated": n_eval,
        "thresholds_verbatim": agg1["thresholds"],
        "strata_table_ref": "phase2a/strata_occupancy.json",
        "deviation_record_ref": "G1b operating-point change (expected causal z 5 -> 8)",
        "reaggregation_bit_identical": True,
        "G1a": agg1["G1a"], "G1b": agg1["G1b"],
        "run_summary": summary,
        "D3_expansion_plan": ("on CONDITIONAL_PASS: +6-locus increments from the same 3x3 seeded "
                              "scheme up to 40 loci, re-pool until clustered LB >= 0.93; NOT run "
                              "automatically in this invocation"),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    # console summary
    print(f"== thresholds (verbatim): {agg1['thresholds']}")
    for m in METHODS:
        a = agg1["G1a"][m]
        print(f"G1a {m}: confident_fp={a['confident_fp_rate']:.4f} (<=0.05 {a['pass_confident_fp']}) "
              f"mean_pip={a['mean_pip']:.4f} (<=0.02 {a['pass_mean_pip']}) "
              f"frac>=0.5={a['frac_pip_ge_0_5']:.4g} (<={FRAC_PIP_APPROX_ZERO:g} "
              f"{a['pass_frac_pip_ge_0_5']}) nonok={a['nonok']} -> PASS={a['PASS']}")
    for m in METHODS:
        b = agg1["G1b"][m]
        print(f"G1b {m}: cov(uncond)={b['coverage']:.4f} clLB={b['clustered_ci_coverage']['lo']:.4f} "
              f"emit={b['emission_rate']:.3f} cond_cov={b['conditional_coverage']:.4f} "
              f"medCS={b['median_cs_size']} power@.9={b['power_at_pip_ge_0_9']:.3f} "
              f"overcons={b['over_conservative_flag']} harnessErr={b['harness_error_signature']} "
              f"-> {b['decision']}")
    print(f"re-aggregation bit-identical: True; gate_results -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
