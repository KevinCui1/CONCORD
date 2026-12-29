"""Assign a method or abstention label from simulated performance under each utility definition."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

from concord.harness.gates import covering_cs_size, load_gate_config
from concord.harness.io_intermediates import read_replicate
from concord.harness.stress import METHODS, coverage_and_high_pip
from concord.harness.g1_cells import reconstruct_results

ROOT = Path(__file__).resolve().parents[3]
ABSTAIN = "abstain"
PIP_LEVEL = 0.9
CS_LEVEL = 0.95
METHOD_NAMES = tuple(sorted(METHODS))            # alphabetical → deterministic final tie-break
# Near-exact tie tolerance for the alternative utilities (coverage-/fdp-constrained). The configured
# ``recovery_margin`` is the POWER-detectability band for the PRIMARY utility only; the alternatives
# take the strict max-coverage / min-fdp, ties broken deterministically by cs_size/runtime/alpha.
ALT_TIE_TOL = 1e-9


def _bound_after(rule: str, op: str) -> float:
    """Parse the numeric bound that follows comparator ``op`` in a configured rule string.

    The rule strings carry incidental numbers (e.g. "PIP >= 0.9", "95%-CS"), so a naive
    first-number parse is wrong; the constraint value is the one after its comparator
    (fdp is an upper bound "<= 0.05"; coverage is a lower bound ">= 0.90").
    """
    m = re.search(re.escape(op) + r"\s*([0-9]*\.?[0-9]+)", str(rule))
    if not m:
        raise ValueError(f"no '{op} <number>' bound in rule {rule!r}")
    return float(m.group(1))


def configured_utility(cfg: dict | None = None) -> dict:
    """Return utility thresholds from gate_config (fdp/coverage/recovery_margin)."""
    cfg = cfg or load_gate_config()
    su = cfg["selector_utility"]
    return {
        "fdp_max": _bound_after(su["hard_constraints"]["fdr_constraint"]["rule"], "<="),       # 0.05
        "coverage_min": _bound_after(su["hard_constraints"]["coverage_constraint"]["rule"], ">="),  # 0.90
        "recovery_margin": float(su["recovery_margin"]["resolved_value"]),                     # 0.03014…
    }


def _load_by_path(modname: str, relpath: str):
    spec = importlib.util.spec_from_file_location(modname, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


class _CellRef:
    def __init__(self, h): self.hash = h


def cell_method_metrics(results_dir: Path, cell_hash: str, K: int, reps: int) -> dict:
    """Rep-averaged {method: {power, coverage, fdp, cs_size, runtime, n_ok}} for one cell."""
    ref = _CellRef(cell_hash)
    acc = {m: {"power": [], "cov": [], "false": 0, "calls": 0, "cs": [], "rt": [], "n_ok": 0}
           for m in METHOD_NAMES}
    for rep in range(reps):
        try:
            sim_df = read_replicate(results_dir, ref, rep)
        except FileNotFoundError:
            continue
        causal = np.flatnonzero(sim_df["is_causal"].to_numpy())
        res = reconstruct_results(results_dir, ref, rep)
        for m in METHOD_NAMES:
            r = res[m]
            if r.status != "ok":
                continue
            cov, ncall, nfalse = coverage_and_high_pip(r, causal, pip_level=PIP_LEVEL)
            tp = ncall - nfalse                                   # true causals at PIP≥0.9
            acc[m]["power"].append(tp / K if K else 0.0)
            acc[m]["cov"].append(1.0 if cov else 0.0)
            acc[m]["calls"] += ncall
            acc[m]["false"] += nfalse
            sz = covering_cs_size(r, causal, CS_LEVEL)
            if sz is not None:
                acc[m]["cs"].append(float(sz))
            acc[m]["rt"].append(float(r.runtime_s))
            acc[m]["n_ok"] += 1
    out = {}
    for m in METHOD_NAMES:
        a = acc[m]
        out[m] = {
            "power": float(np.mean(a["power"])) if a["power"] else 0.0,
            "coverage": float(np.mean(a["cov"])) if a["cov"] else 0.0,
            "fdp": float(a["false"] / a["calls"]) if a["calls"] > 0 else 0.0,
            "cs_size": float(np.mean(a["cs"])) if a["cs"] else float("inf"),
            "runtime": float(np.mean(a["rt"])) if a["rt"] else float("inf"),
            "n_ok": a["n_ok"],
        }
    return out


def _tiebreak(cands: list[str], met: dict) -> str:
    """Smaller cs_size → lower runtime → alphabetical (cands already a subset of METHOD_NAMES)."""
    return min(cands, key=lambda m: (met[m]["cs_size"], met[m]["runtime"], m))


def primary_label(met: dict, util: dict) -> str:
    """Configured utility: max power among {fdp≤max AND coverage≥min}; tie within margin; else abstain."""
    qual = [m for m in METHOD_NAMES
            if met[m]["fdp"] <= util["fdp_max"] and met[m]["coverage"] >= util["coverage_min"]]
    if not qual:
        return ABSTAIN
    best = max(met[m]["power"] for m in qual)
    near = [m for m in qual if best - met[m]["power"] <= util["recovery_margin"]]
    return _tiebreak(near, met)


def coverage_constrained_label(met: dict, util: dict) -> str:
    """Max coverage subject to fdp≤max; tie within margin (on coverage) by cs_size/runtime/alpha."""
    qual = [m for m in METHOD_NAMES if met[m]["fdp"] <= util["fdp_max"]]
    if not qual:
        return ABSTAIN
    best = max(met[m]["coverage"] for m in qual)
    near = [m for m in qual if best - met[m]["coverage"] <= ALT_TIE_TOL]
    return _tiebreak(near, met)


def fdp_constrained_label(met: dict, util: dict) -> str:
    """Min fdp subject to power ≥ recovery floor (= recovery_margin); tie by cs_size/runtime/alpha."""
    qual = [m for m in METHOD_NAMES if met[m]["power"] >= util["recovery_margin"]]
    if not qual:
        return ABSTAIN
    best = min(met[m]["fdp"] for m in qual)
    near = [m for m in qual if met[m]["fdp"] - best <= ALT_TIE_TOL]          # strict min-fdp
    return _tiebreak(near, met)


def pareto_front(met: dict) -> list[str]:
    """Methods non-dominated on (power↑, fdp↓, cs_size↓). A dominates B if ≥ on all and > on one."""
    def dominates(a, b):
        ge = (met[a]["power"] >= met[b]["power"] and met[a]["fdp"] <= met[b]["fdp"]
              and met[a]["cs_size"] <= met[b]["cs_size"])
        gt = (met[a]["power"] > met[b]["power"] or met[a]["fdp"] < met[b]["fdp"]
              or met[a]["cs_size"] < met[b]["cs_size"])
        return ge and gt
    return [m for m in METHOD_NAMES if not any(dominates(o, m) for o in METHOD_NAMES if o != m)]


def build(results_dir: Path, manifest_path: Path, *, max_loci: int | None = None,
          reps: int = 50) -> pl.DataFrame:
    g2 = _load_by_path("m2_evaluate_g2", "analysis/milestones/M2.0_stress_benchmark/evaluate_g2.py")
    util = configured_utility()
    cells = g2.discover_stress_cells(results_dir)
    # flatten to (ld_id, tier, tau2, hash); optionally restrict loci
    flat = []
    for (tier, tau2f), cell in cells.items():
        for ld_id, h in cell["loci"].items():
            flat.append((ld_id, tier, tau2f, h))
    locus_ids = sorted({ld for (ld, *_r) in flat})
    if max_loci:
        keep = set(locus_ids[:max_loci])
        flat = [t for t in flat if t[0] in keep]

    rows = []
    for i, (ld_id, tier, tau2f, h) in enumerate(sorted(flat)):
        man = json.loads((Path(results_dir) / f"cell={h}" / "manifest.json").read_text())
        met = cell_method_metrics(results_dir, h, int(man["K"]), reps)
        pf = pareto_front(met)
        lab = primary_label(met, util)
        row = {
            "ld_id": ld_id, "chrom": int(ld_id.split("_")[0][3:]),
            "ld_tier": tier, "tau2_factor": float(tau2f), "cell_hash": h,
            "label": lab,
            "label_cov": coverage_constrained_label(met, util),
            "label_fdp": fdp_constrained_label(met, util),
            "pareto_front": ",".join(pf),
            "primary_in_pareto": lab != ABSTAIN and lab in pf,
            "n_reps_ok": int(min(met[m]["n_ok"] for m in METHOD_NAMES)),
        }
        for m in METHOD_NAMES:
            for k in ("power", "coverage", "fdp", "cs_size", "runtime"):
                v = met[m][k]
                row[f"{m}__{k}"] = None if v == float("inf") else float(v)
        rows.append(row)
        if (i + 1) % 200 == 0 or i + 1 == len(flat):
            print(f"labels {i+1}/{len(flat)}")
    return pl.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/studies/M2.0_stress_benchmark/results")
    ap.add_argument("--manifest", default="results/studies/M2.0_stress_benchmark/manifest.json")
    ap.add_argument("--out", default="data/derived/labels.parquet")
    ap.add_argument("--max-loci", type=int, default=None)
    ap.add_argument("--reps", type=int, default=50)
    args = ap.parse_args()
    df = build(Path(args.results_dir), Path(args.manifest), max_loci=args.max_loci, reps=args.reps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    counts = df["label"].value_counts().sort("label")
    print(f"labels: {df.height} rows -> {out}")
    print("primary label distribution:")
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
