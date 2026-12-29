"""Add six loci after the lower coverage bound fell below 0.93 on 18 loci."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from workflow.data import acquire_ukbb_ld as acq
from concord.harness.g1_manifest import Candidate, stratified_select
from concord.harness.locus import locus_window
from concord.harness.ukbb_ld import window_block

BASE_SEED = 20260604
DEST = Path("data/ukbb_ld")
OUT = Path("results/studies/M1.4_gate_eval/phase2a")
INVENTORY = "data/ukbb_ld/inventory.csv"
SELECTION = OUT / "selection.json"
MANIFEST = OUT / "manifest.json"


def _gz_positions(prefix: str) -> np.ndarray:
    df = pd.read_table(DEST / f"{prefix}.gz", sep=r"\s+")
    return df["position"].to_numpy()


def _candidates_from_selection() -> tuple[list[Candidate], int]:
    sel = json.loads(SELECTION.read_text())
    cps = sel["candidate_proxies"]
    cands = [Candidate(prefix=c["prefix"], block_p=c["block_p"], npz_size=c["npz_size"],
                       window_span_bp=c["window_span_bp"],
                       ld_density_proxy=c["ld_density_proxy"],
                       snp_density_proxy=c["snp_density_proxy"]) for c in cps]
    return cands, int(sel["base_seed"])


def _append_provenance(rows: list[dict]) -> None:
    path = DEST / "provenance_m1.4.csv"
    existing = set()
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines()[1:]:
            if ln.strip():
                existing.add(ln.split(",", 1)[0])
    header = acq.PROVENANCE_HEADER
    with path.open("a", encoding="utf-8") as fh:
        n = 0
        for r in rows:
            if r["key"] in existing:
                continue
            fh.write(",".join(str(r.get(k, "")) for k in header) + "\n")
            existing.add(r["key"])
            n += 1
    print(f"appended {n} provenance rows -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-total", type=int, required=True,
                    help="expanded locus count (e.g. 24 = current 18 + 6).")
    args = ap.parse_args()
    tt = args.target_total

    cands, base_seed = _candidates_from_selection()
    if base_seed != BASE_SEED:
        raise SystemExit(f"STOP: selection.json base_seed {base_seed} != {BASE_SEED}")

    manifest = json.loads(MANIFEST.read_text())
    cur = manifest["loci"]
    cur_prefixes = [d["prefix"] for d in cur]

    # Determinism + additivity guard: the CURRENT manifest must equal stratified_select at the
    # current size, and be a strict subset of the expanded selection.
    sel_cur = stratified_select(cands, base_seed, per_cell=2, target_total=len(cur))
    if sorted(d["prefix"] for d in sel_cur) != sorted(cur_prefixes):
        raise SystemExit("STOP: current manifest != stratified_select at current size "
                         "(sampling scheme changed)")
    sel_exp = stratified_select(cands, base_seed, per_cell=2, target_total=tt)
    exp_prefixes = [d["prefix"] for d in sel_exp]
    if not set(cur_prefixes).issubset(set(exp_prefixes)):
        raise SystemExit("STOP: current loci are NOT a subset of the expanded selection")
    new_sel = [d for d in sel_exp if d["prefix"] not in set(cur_prefixes)]
    if len(new_sel) != tt - len(cur):
        raise SystemExit(f"STOP: expected {tt - len(cur)} new loci, got {len(new_sel)}")
    print(f"expansion: {len(cur)} -> {tt} loci; {len(new_sel)} new (deterministic next picks)")
    for d in new_sel:
        print(f"  NEW {d['prefix']:32} ld={d['ld_tertile']} snp={d['snp_tertile']}")

    # Acquire + build ONLY the new loci; append format-identical manifest records.
    inv = {}
    with open(INVENTORY, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            inv[row["key"]] = row
    prov_rows: list[dict] = []
    new_records: list[dict] = []
    for d in new_sel:
        pre = d["prefix"]
        for ext in (".gz", ".npz"):
            key = f"UKBB_LD/{pre}{ext}"
            exp = int(inv[key]["size_bytes"]) if key in inv else None
            r = acq.download_file(key, DEST, expected_size=exp)
            if key in inv:
                r["last_modified"] = inv[key]["last_modified"]
            prov_rows.append(r)
        bp = _gz_positions(pre)
        lw = locus_window(pre, bp, BASE_SEED)
        blk = window_block(pre, lw.bp_start, lw.bp_end, validate=True)
        R = blk.R
        p = R.shape[0]
        off = np.abs(R[~np.eye(p, dtype=bool)])
        new_records.append({**d, "realized_p": int(p), "bp_start": int(lw.bp_start),
                            "bp_end": int(lw.bp_end), "whole_block": bool(lw.whole_block),
                            "mean_abs_offdiag_R": float(off.mean())})
        print(f"{pre}: realized_p={p} mean|R|={off.mean():.4f} span={lw.bp_end-lw.bp_start} bp")

    # Immutability: keep selection.json; record the expansion in a sibling artifact.
    expand_path = OUT / f"selection_expand{tt}.json"
    expand_path.write_text(json.dumps({
        "base_seed": base_seed, "parent": "selection.json",
        "candidate_pool": len(cands), "target_total": tt,
        "n_prior": len(cur), "n_new": len(new_sel),
        "determinism_check": {
            "current_manifest_equals_stratified_select_at_current_size": True,
            "current_is_subset_of_expanded": True},
        "new_loci": new_sel, "full_selected": sel_exp,
    }, indent=2, sort_keys=True) + "\n")
    print(f"expansion provenance -> {expand_path}")

    # Append (do NOT rewrite existing 18) and re-sort by (ld_tertile, snp_tertile, prefix)
    # to match build_manifest's canonical ordering.
    manifest["loci"] = sorted(cur + new_records,
                              key=lambda d: (d["ld_tertile"], d["snp_tertile"], d["prefix"]))
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"manifest -> {MANIFEST} ; now {len(manifest['loci'])} loci")

    _append_provenance(prov_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
