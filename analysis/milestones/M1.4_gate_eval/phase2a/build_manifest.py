"""Sample pilot loci across variant count and LD strata."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from workflow.data import acquire_ukbb_ld as acq
from concord.harness import g1_manifest as gm
from concord.harness import ukbb_ld_sampler as sampler
from concord.harness.locus import N_TARGET, locus_window

BASE_SEED = 20260604
CANDIDATE_POOL = 48          # seeded eligible regions to proxy-evaluate
TARGET_TOTAL = 18            # representative loci (the 3 pilots are a separate reference stratum)
DEST = Path("data/ukbb_ld")
OUT = Path("results/studies/M1.4_gate_eval/phase2a")
INVENTORY = "data/ukbb_ld/inventory.csv"
DISK_SAFE_MARGIN_GB = 30.0


def _free_gb() -> float:
    import shutil
    return shutil.disk_usage(".").free / 1e9


def _gz_positions(prefix: str) -> np.ndarray:
    gz = DEST / f"{prefix}.gz"
    df = pd.read_table(gz, sep=r"\s+")
    return df["position"].to_numpy()


def cmd_select(_args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    regions = sampler.load_regions_from_inventory(INVENTORY)
    elig = [r for r in sampler.eligible_regions(regions) if r.npz_size]
    pool = sampler.sample_regions(elig, k=CANDIDATE_POOL, seed=BASE_SEED)
    print(f"eligible={len(elig)}  candidate pool={len(pool)}")

    # cheap .gz downloads + proxy computation
    cands: list[gm.Candidate] = []
    for r in pool:
        key = f"UKBB_LD/{r.prefix}.gz"
        acq.download_file(key, DEST, expected_size=None)  # idempotent; cached if present
        bp = _gz_positions(r.prefix)
        block_p = int(bp.shape[0])
        lw = locus_window(r.prefix, bp, BASE_SEED)
        span = int(lw.bp_end - lw.bp_start)
        cands.append(gm.Candidate(
            prefix=r.prefix, block_p=block_p, npz_size=int(r.npz_size),
            window_span_bp=span,
            ld_density_proxy=r.npz_size / block_p,
            snp_density_proxy=N_TARGET / max(span / 1e6, 1e-9),
        ))

    selected = gm.stratified_select(cands, BASE_SEED, per_cell=2, target_total=TARGET_TOTAL)
    # re-assert exclusions on the final selection
    for d in selected:
        reg = sampler.parse_region(d["prefix"])
        lab = sampler.is_excluded(reg)
        if lab is not None:
            raise SystemExit(f"STOP: selected locus {d['prefix']} overlaps exclusion {lab}")

    payload = {
        "base_seed": BASE_SEED, "candidate_pool": CANDIDATE_POOL,
        "target_total": TARGET_TOTAL, "n_selected": len(selected),
        "n_target_window": N_TARGET, "selected": selected,
        "candidate_proxies": [vars(c) for c in cands],
    }
    (OUT / "selection.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"selected {len(selected)} loci -> {OUT/'selection.json'}")
    print(f"{'prefix':32} {'ld_t':>4} {'snp_t':>5} {'block_p':>8} {'npz_MB':>7} {'span_kb':>8}")
    for d in selected:
        print(f"{d['prefix']:32} {d['ld_tertile']:>4} {d['snp_tertile']:>5} "
              f"{d['block_p']:>8} {d['npz_size']/1e6:>7.0f} {d['window_span_bp']/1e3:>8.0f}")
    return 0


def cmd_acquire(_args) -> int:
    sel = json.loads((OUT / "selection.json").read_text())["selected"]
    inv = {}
    with open(INVENTORY, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            inv[row["key"]] = row
    # disk pre-check: ~1.1 GB per .npz
    need_gb = 1.2 * len(sel)
    if _free_gb() - need_gb < DISK_SAFE_MARGIN_GB:
        raise SystemExit(f"Insufficient disk space. Free {_free_gb():.0f}GB, need ~{need_gb:.0f}GB")

    prov_rows = []
    manifest = []
    from concord.harness.ukbb_ld import window_block
    for d in sel:
        pre = d["prefix"]
        for ext in (".gz", ".npz"):
            key = f"UKBB_LD/{pre}{ext}"
            exp = int(inv[key]["size_bytes"]) if key in inv else None
            row = acq.download_file(key, DEST, expected_size=exp)
            if key in inv:
                row["last_modified"] = inv[key]["last_modified"]
            prov_rows.append(row)
        bp = _gz_positions(pre)
        lw = locus_window(pre, bp, BASE_SEED)
        blk = window_block(pre, lw.bp_start, lw.bp_end, validate=True)
        R = blk.R
        p = R.shape[0]
        off = np.abs(R[~np.eye(p, dtype=bool)])
        manifest.append({**d, "realized_p": int(p), "bp_start": int(lw.bp_start),
                         "bp_end": int(lw.bp_end), "whole_block": bool(lw.whole_block),
                         "mean_abs_offdiag_R": float(off.mean())})
        print(f"{pre}: realized_p={p} mean|R|={off.mean():.4f} span={lw.bp_end-lw.bp_start} bp")

    _append_provenance(prov_rows)
    (OUT / "manifest.json").write_text(json.dumps(
        {"base_seed": BASE_SEED, "n_target_window": N_TARGET, "loci": manifest},
        indent=2, sort_keys=True) + "\n")
    print(f"manifest -> {OUT/'manifest.json'} ; free disk {_free_gb():.0f}GB")
    return 0


def _append_provenance(rows: list[dict]) -> None:
    """Append new rows to provenance_m1.4.csv without clobbering existing rows."""
    path = DEST / "provenance_m1.4.csv"
    existing_keys = set()
    lines = []
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        for ln in lines[1:]:
            if ln.strip():
                existing_keys.add(ln.split(",", 1)[0])
    header = acq.PROVENANCE_HEADER
    new = []
    for r in rows:
        if r["key"] in existing_keys:
            continue
        new.append(",".join(str(r.get(k, "")) for k in header))
        existing_keys.add(r["key"])
    with path.open("a", encoding="utf-8") as fh:
        for ln in new:
            fh.write(ln + "\n")
    print(f"appended {len(new)} provenance rows -> {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    sub.add_parser("acquire")
    a = p.parse_args()
    raise SystemExit(cmd_select(a) if a.cmd == "select" else cmd_acquire(a))
