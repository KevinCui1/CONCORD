"""Select reproducible windows from the UKBB-LD inventory for the 200-locus benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

N_TARGET = 3000   # SNPs per window (matches the M1.4 manifest window)
BASE_SEED = 20260604

# Excluded regions: extended MHC, LCT, 17q21.31 inversion. (chr, start_bp, end_bp)
EXCLUSIONS = [
    (6, 25_000_000, 34_000_000),    # extended MHC
    (2, 135_000_000, 137_000_000),  # LCT/LRRC37A locus
    (17, 43_000_000, 46_000_000),   # 17q21.31 inversion
]

_PREFIX_RE = re.compile(r"^chr(\d+)_(\d+)_(\d+)$")


def parse_prefix(prefix: str):
    """Return (chrom, start, end) for a region prefix ``chrN_start_end`` or None if unparseable."""
    m = _PREFIX_RE.match(prefix)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def is_excluded(prefix: str) -> bool:
    """True iff the region overlaps any  exclusion or is non-autosomal."""
    parsed = parse_prefix(prefix)
    if parsed is None:
        return True
    chrom, start, end = parsed
    if not (1 <= chrom <= 22):
        return True
    for ec, es, ee in EXCLUSIONS:
        if chrom == ec and not (end < es or start > ee):
            return True
    return False


def region_prefixes_from_inventory(inventory_csv: str | Path) -> list[str]:
    """All region prefixes (chrN_*_*) that have BOTH a .npz and a .gz in the inventory."""
    have = {}
    with open(inventory_csv, newline="") as f:
        for row in csv.DictReader(f):
            key = row["key"]
            m = re.match(r".*/(chr\d+_\d+_\d+)\.(npz|gz)$", key)
            if not m:
                continue
            pre, ext = m.group(1), m.group(2)
            have.setdefault(pre, set()).add(ext)
    return sorted(p for p, exts in have.items() if {"npz", "gz"} <= exts)


def select_region_prefixes(all_prefixes: list[str], *, n: int = 200, seed: int = BASE_SEED) -> list[str]:
    """Deterministically sample ``n`` eligible region prefixes uniformly from the autosomes.

    Eligible = parseable, autosomal, not overlapping a  exclusion.  A seeded permutation gives a
    uniform sample; the result is returned sorted by (chrom, start) for a stable manifest order.
    """
    eligible = sorted(p for p in all_prefixes if not is_excluded(p))
    if len(eligible) < n:
        raise SystemExit(f"STOP: only {len(eligible)} eligible regions < requested {n}")
    rng = np.random.default_rng(seed)
    pick_idx = rng.permutation(len(eligible))[:n]
    chosen = [eligible[i] for i in sorted(pick_idx.tolist())]
    chosen.sort(key=lambda p: (parse_prefix(p)[0], parse_prefix(p)[1]))
    return chosen


def _center_window(snps, n_target: int = N_TARGET):
    """Pick the ``n_target``-SNP window centered on the region's middle SNP; return (start, end, p)."""
    bp = np.sort(np.asarray(snps["BP"].to_numpy(), dtype=np.int64))
    p = bp.size
    if p <= n_target:
        return int(bp[0]), int(bp[-1]), int(p)
    mid = p // 2
    lo = max(0, mid - n_target // 2)
    hi = lo + n_target
    return int(bp[lo]), int(bp[hi - 1]), int(n_target)


def materialize_windows(prefixes: list[str], data_dir: str | Path,
                        inventory: list[dict] | None = None) -> list[dict]:
    """Download each region's ``.gz`` (if absent) and compute its centered window entry."""
    import pandas as pd
    from workflow.data.acquire_ukbb_ld import download_file, list_inventory, region_blocks

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    inv = inventory if inventory is not None else list_inventory()
    blocks = region_blocks(inv)
    loci = []
    for pre in prefixes:
        gz = data_dir / f"{pre}.gz"
        if not gz.exists():
            key = blocks[pre][".gz"]["key"].split("/")[-1]
            download_file(key, data_dir, expected_size=blocks[pre][".gz"]["size_bytes"])
        snps = pd.read_table(gz, sep=r"\s+")
        snps.rename(columns={"position": "BP"}, inplace=True, errors="ignore")
        bp_start, bp_end, realized_p = _center_window(snps)
        chrom, rstart, rend = parse_prefix(pre)
        loci.append({"prefix": pre, "chrom": chrom, "bp_start": bp_start, "bp_end": bp_end,
                     "realized_p": realized_p, "block_p": int(snps.shape[0])})
    return loci


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default="data/ukbb_ld/inventory.csv")
    ap.add_argument("--n-loci", type=int, default=200)
    ap.add_argument("--data-dir", default="data/ukbb_ld")
    ap.add_argument("--out", default="results/studies/M2.0_stress_benchmark/manifest.json")
    ap.add_argument("--select-only", action="store_true",
                    help="emit only the selected prefixes (no .gz download / windowing)")
    args = ap.parse_args()

    all_pre = region_prefixes_from_inventory(args.inventory)
    chosen = select_region_prefixes(all_pre, n=args.n_loci, seed=BASE_SEED)
    print(f"selected {len(chosen)}/{len(all_pre)} eligible regions (excl MHC/LCT/17q21.31)")
    if args.select_only:
        Path(args.out).write_text(json.dumps(
            {"base_seed": BASE_SEED, "n_target_window": N_TARGET, "prefixes": chosen}, indent=2) + "\n")
        print(f"-> {args.out} (select-only)")
        return 0
    loci = materialize_windows(chosen, args.data_dir)
    Path(args.out).write_text(json.dumps(
        {"base_seed": BASE_SEED, "n_target_window": N_TARGET, "loci": loci}, indent=2) + "\n")
    print(f"manifest: {len(loci)} loci -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
