"""Compare methods by stress condition using paired simulation outcomes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from concord.harness.g1_cells import reconstruct_results
from concord.harness.gates import load_gate_config
from concord.harness.io_intermediates import read_replicate
from concord.harness.stress import METHODS, coverage_and_high_pip
from concord.harness.stress import StressSpec

BASE_SEED = 20260604
PIP_LEVEL = 0.9
BH_Q = 0.05
TIER_ORDER = {"in_sample": 0, "1000g_eur": 1, "1000g_mixed": 2}


@dataclass(frozen=True)
class _CellRef:
    hash: str


def g2_thresholds(cfg: dict | None = None) -> dict:
    """Return {delta_coverage, delta_fdr} parsed from the G2 rule, plus the breadth text."""
    cfg = cfg or load_gate_config()
    rule = cfg["gates"]["G2"]["criteria"]["per_cell_divergence"]["rule"]
    # rule == "delta_coverage > 0.05 OR delta_FDR > 0.10"
    import re
    nums = [float(x) for x in re.findall(r"[0-9]*\.?[0-9]+", rule)]
    if len(nums) < 2:
        raise SystemExit(f"STOP: cannot parse G2 thresholds from rule {rule!r}")
    return {"delta_coverage": nums[0], "delta_fdr": nums[1],
            "breadth_rule": cfg["gates"]["G2"]["criteria"]["breadth"]["rule"]}


def discover_stress_cells(results_dir: Path) -> dict:
    """Return {cell_key: {"ref":_CellRef, "man":manifest, "spec":StressSpec, "loci":{ld_id:hash}}}.

    A "cell" in the G2 sense is one (ld_tier, tau2_factor) stress condition; on disk each
    (cell x locus) is its own content-addressed dir (locus enters the hash via ld_id), so we
    group the per-locus dirs back into their stress cell.
    """
    cells: dict = {}
    for cdir in sorted(results_dir.glob("cell=*")):
        man = json.loads((cdir / "manifest.json").read_text())
        if man.get("phase") != "M2_stress":
            continue
        spec = StressSpec(ld_tier=man["ld_tier"], tau2_factor=float(man["tau2_factor"]))
        key = (spec.ld_tier, spec.tau2_factor)
        h = cdir.name.split("=", 1)[1]
        entry = cells.setdefault(key, {"spec": spec, "loci": {}})
        entry["loci"][man["ld_id"]] = h
    return cells


def _collect(results_dir: Path, cell: dict, n_reps: int, *, complete_case: bool = False):
    """Collect, per method, per-locus arrays: coverage rates and (false,calls) tuples.

    Returns {method: {"cov":[per-locus rate], "false":[per-locus false], "calls":[per-locus calls]}}.

    ``complete_case`` : symmetric-drop survivorship sensitivity. When True, a replicate is retained
    only if **all** core methods succeeded (``status == "ok"``) on it, so every retained rep
    contributes the identical method set. This mirrors ``audit.survivorship.complete_case_subset``
    (all-3-succeed) used for the Trust/Resolve heads. When False (default, the availability-conditional
    primary), each method's non-OK reps are dropped independently.
    """
    out = {m: {"cov": [], "false": [], "calls": []} for m in METHODS}
    for ld_id, h in sorted(cell["loci"].items()):
        ref = _CellRef(hash=h)
        per = {m: {"cov": [], "false": 0, "calls": 0, "ok": 0} for m in METHODS}
        for rep in range(n_reps):
            try:
                sim_df = read_replicate(results_dir, ref, rep)
            except FileNotFoundError:
                continue
            causal = np.flatnonzero(sim_df["is_causal"].to_numpy())
            res = reconstruct_results(results_dir, ref, rep)
            if complete_case and any(res[m].status != "ok" for m in METHODS):
                continue  # symmetric drop: skip the whole rep unless every method succeeded
            for m in METHODS:
                r = res[m]
                if r.status != "ok":
                    continue
                cov, ncall, nfalse = coverage_and_high_pip(r, causal, pip_level=PIP_LEVEL)
                per[m]["cov"].append(1.0 if cov else 0.0)
                per[m]["calls"] += ncall
                per[m]["false"] += nfalse
                per[m]["ok"] += 1
        for m in METHODS:
            if per[m]["ok"] == 0:
                continue
            out[m]["cov"].append(float(np.mean(per[m]["cov"])))
            out[m]["false"].append(per[m]["false"])
            out[m]["calls"].append(per[m]["calls"])
    return out


def _paired_diff_boot(a_locus, b_locus, *, kind: str, n_boot: int = 1000, seed: int = BASE_SEED):
    """Resample loci jointly for both methods to estimate the paired difference."""
    if kind == "coverage":
        a = np.asarray(a_locus["cov"], float)
        b = np.asarray(b_locus["cov"], float)
        n = min(a.size, b.size)
        if n == 0:
            return float("nan"), float("nan"), float("nan"), float("nan")
        a, b = a[:n], b[:n]
        point = float(np.mean(a) - np.mean(b))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot = np.array([np.mean(a[r]) - np.mean(b[r]) for r in idx])
    else:  # fdr (pooled false/calls)
        af, ac = np.asarray(a_locus["false"], float), np.asarray(a_locus["calls"], float)
        bf, bc = np.asarray(b_locus["false"], float), np.asarray(b_locus["calls"], float)
        n = min(af.size, bf.size)
        if n == 0:
            return float("nan"), float("nan"), float("nan"), float("nan")
        af, ac, bf, bc = af[:n], ac[:n], bf[:n], bc[:n]

        def _fdr(fa, ca):
            s = ca.sum()
            return (fa.sum() / s) if s > 0 else np.nan
        point = float(np.nan_to_num(_fdr(af, ac)) - np.nan_to_num(_fdr(bf, bc)))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot = np.array([np.nan_to_num(_fdr(af[r], ac[r])) - np.nan_to_num(_fdr(bf[r], bc[r]))
                         for r in idx])
    lo = float(np.quantile(boot, 0.025))
    hi = float(np.quantile(boot, 0.975))
    # two-sided bootstrap p for H0: diff == 0
    frac_le = float(np.mean(boot <= 0.0))
    frac_ge = float(np.mean(boot >= 0.0))
    p = float(min(1.0, 2.0 * min(frac_le, frac_ge)))
    return point, lo, hi, p


def benjamini_hochberg(pvals: list[float], q: float = BH_Q) -> list[bool]:
    """Standard BH: returns a boolean reject list at FDR ``q`` (NaN p-values never reject)."""
    idx = [i for i, p in enumerate(pvals) if p == p]  # drop NaN
    m = len(idx)
    reject = [False] * len(pvals)
    if m == 0:
        return reject
    order = sorted(idx, key=lambda i: pvals[i])
    thresh_k = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= q * rank / m:
            thresh_k = rank
    for rank, i in enumerate(order, start=1):
        if rank <= thresh_k:
            reject[i] = True
    return reject


def evaluate(results_dir: Path, n_reps: int, cfg: dict | None = None,
             *, complete_case: bool = False) -> dict:
    thr = g2_thresholds(cfg)
    cells = discover_stress_cells(results_dir)
    if not cells:
        return {"verdict": "NOT_EVALUATED", "reason": "no M2 stress cells present",
                "thresholds_verbatim": thr, "n_cells": 0,
                "population": "complete_case" if complete_case else "availability_conditional"}

    method_names = list(METHODS)
    pairs = [(method_names[i], method_names[j])
             for i in range(len(method_names)) for j in range(i + 1, len(method_names))]

    # 1) per-cell, per-pair, per-metric tests
    tests = []  # each: dict(cell_key, pair, metric, point, lo, hi, p, over_threshold)
    per_cell_metrics = {}
    for key, cell in sorted(cells.items()):
        col = _collect(results_dir, cell, n_reps, complete_case=complete_case)
        per_cell_metrics[f"{key[0]}|tau2x{key[1]:g}"] = {
            m: {"coverage": (float(np.mean(col[m]["cov"])) if col[m]["cov"] else None),
                "fdr_at_0_9": (float(np.sum(col[m]["false"]) / np.sum(col[m]["calls"]))
                               if np.sum(col[m]["calls"]) > 0 else None),
                "n_loci": len(col[m]["cov"])}
            for m in method_names}
        for (ma, mb) in pairs:
            for metric, bar in (("coverage", thr["delta_coverage"]), ("fdr", thr["delta_fdr"])):
                point, lo, hi, p = _paired_diff_boot(col[ma], col[mb], kind=metric, seed=BASE_SEED)
                tests.append({
                    "cell_key": key, "ld_tier": key[0], "tau2_factor": key[1],
                    "pair": f"{ma}-vs-{mb}", "metric": metric,
                    "delta": point, "ci": [lo, hi], "p_value": p,
                    "over_threshold": bool(point == point and abs(point) > bar),
                    "bar": bar,
                })

    # 2) BH across ALL tests; a test is a "significant divergence" iff rejected AND over-threshold
    reject = benjamini_hochberg([t["p_value"] for t in tests], q=BH_Q)
    for t, rj in zip(tests, reject):
        t["bh_reject"] = bool(rj)
        t["significant_divergence"] = bool(rj and t["over_threshold"])

    # 3) diverging cells (>=1 significant-divergence test) + the factors they span
    diverging = {}
    for t in tests:
        if t["significant_divergence"]:
            diverging.setdefault(t["cell_key"], []).append(t)
    diverging_cells = sorted(diverging)
    factors_spanned = set()
    # a cell "spans" a factor if it sits at a NON-baseline level of that factor
    for (tier, tau2f) in diverging_cells:
        if tier != "in_sample":
            factors_spanned.add("ld_tier")
        if tau2f != 0.0:
            factors_spanned.add("tau2_factor")
    path_a = len(diverging_cells) >= 3 and len(factors_spanned) >= 2

    # 4) monotone-divergence path: for a fixed pair+metric, point|delta| monotone across one
    #    factor's ordered levels, with the top level a significant divergence.
    path_b, path_b_detail = _monotone_path(tests)

    verdict = "PASS" if (path_a or path_b) else "FAIL"
    return {
        "verdict": verdict,
        "population": "complete_case" if complete_case else "availability_conditional",
        "thresholds_verbatim": thr,
        "bh_q": BH_Q,
        "pip_level_for_fdr": PIP_LEVEL,
        "n_cells": len(cells),
        "n_tests": len(tests),
        "diverging_cells": [f"{a}|tau2x{b:g}" for (a, b) in diverging_cells],
        "n_diverging_cells": len(diverging_cells),
        "factors_spanned": sorted(factors_spanned),
        "breadth_path_A_3cells_2factors": bool(path_a),
        "breadth_path_B_monotone": bool(path_b),
        "monotone_detail": path_b_detail,
        "per_cell_metrics": per_cell_metrics,
        "tests": [_jsonable(t) for t in tests],
    }


def _monotone_path(tests):
    """Path B: monotone divergence across one factor's ordered levels (LD tier or tau2)."""
    # group tests by (pair, metric, the OTHER factor's value), then check monotonicity across the
    # varied factor with the top level significant.
    detail = []
    found = False
    # Vary one stress axis while holding the other fixed.
    for vary, holdname in (("ld_tier", "tau2_factor"), ("tau2_factor", "ld_tier")):
        groups: dict = {}
        for t in tests:
            gkey = (t["pair"], t["metric"], t[holdname])
            groups.setdefault(gkey, []).append(t)
        for gkey, ts in groups.items():
            if vary == "ld_tier":
                ts_sorted = sorted(ts, key=lambda x: TIER_ORDER.get(x["ld_tier"], 99))
            else:
                ts_sorted = sorted(ts, key=lambda x: x["tau2_factor"])
            if len(ts_sorted) < 3:
                continue
            mags = [abs(x["delta"]) for x in ts_sorted if x["delta"] == x["delta"]]
            if len(mags) < 3:
                continue
            monotone = all(mags[i] <= mags[i + 1] + 1e-12 for i in range(len(mags) - 1))
            top = ts_sorted[-1]
            if monotone and top["significant_divergence"]:
                found = True
                detail.append({"vary": vary, "pair": gkey[0], "metric": gkey[1],
                               "hold": {holdname: gkey[2]}, "magnitudes": mags})
    return found, detail


def _jsonable(t):
    t = dict(t)
    t["cell_key"] = f"{t['cell_key'][0]}|tau2x{t['cell_key'][1]:g}"
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--complete-case", action="store_true",
                    help="Symmetric-drop sensitivity: retain only reps where ALL methods succeeded. "
                         "Reported alongside the availability-conditional primary, never replacing it.")
    args = ap.parse_args()
    res = evaluate(Path(args.results_dir), args.reps, complete_case=args.complete_case)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"G2 verdict: {res['verdict']} [{res.get('population')}] | cells={res.get('n_cells')} "
          f"diverging={res.get('n_diverging_cells')} factors={res.get('factors_spanned')} "
          f"pathA={res.get('breadth_path_A_3cells_2factors')} pathB={res.get('breadth_path_B_monotone')}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
