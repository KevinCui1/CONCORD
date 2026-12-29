"""Select candidate PolyFun UKBB-LD blocks for the pilot.

Coordinates are GRCh37. The pilot excludes blocks overlapping the extended MHC,
LCT and the 17q21.31 inversion. The 200-locus benchmark has its own selection
script and frozen manifest under M2.0_stress_benchmark.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REGION_RE = re.compile(r"^chr(?P<chr>\d+)_(?P<start>\d+)_(?P<end>\d+)$")

# Chromosome, start, end and label in GRCh37 coordinates.
EXCLUSIONS: tuple[tuple[int, int, int, str], ...] = (
 (6, 25_000_000, 34_000_000, "extended_MHC"),
 (2, 134_500_000, 138_500_000, "LCT (hg19)"),
 (17, 43_000_000, 45_000_000, "17q21.31 inversion / LRRC37A (hg19)"),
)


@dataclass(frozen=True)
class Region:
    prefix: str
    chrom: int
    start: int
    end: int
    npz_size: int | None = None

    def overlaps(self, chrom: int, a: int, b: int) -> bool:
        return self.chrom == chrom and self.start <= b and a <= self.end


def parse_region(prefix: str) -> Region | None:
    m = _REGION_RE.match(prefix)
    if not m:
        return None
    return Region(prefix, int(m["chr"]), int(m["start"]), int(m["end"]))


def is_excluded(region: Region) -> str | None:
    """Return the exclusion label if ``region`` overlaps any excluded window, else None."""
    for chrom, a, b, label in EXCLUSIONS:
        if region.overlaps(chrom, a, b):
            return label
    return None


def load_regions_from_inventory(inventory_csv: str | Path,
                                empty_npz_min_bytes: int = 1000) -> list[Region]:
    """Build the autosomal region list from an inventory.csv (one .npz row per region).

    Keeps only autosomal ``chr{1..22}`` regions with a non-empty .npz (some terminal blocks
    are ~0 B placeholders and are dropped).
    """
    regions: list[Region] = []
    with Path(inventory_csv).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = row["key"]
            if not key.endswith(".npz"):
                continue
            base = key.rsplit("/", 1)[-1][: -len(".npz")]
            reg = parse_region(base)
            if reg is None or not (1 <= reg.chrom <= 22):
                continue
            size = int(row.get("size_bytes", 0) or 0)
            if size < empty_npz_min_bytes:
                continue
            regions.append(Region(reg.prefix, reg.chrom, reg.start, reg.end, npz_size=size))
    return sorted(regions, key=lambda r: (r.chrom, r.start))


def eligible_regions(regions: list[Region]) -> list[Region]:
    """Autosomal regions not overlapping any  exclusion."""
    return [r for r in regions if is_excluded(r) is None]


def sample_regions(regions: list[Region], k: int, seed: int) -> list[Region]:
    """Sample eligible blocks without replacement and return them in inventory order."""
    elig = eligible_regions(regions)
    if k > len(elig):
        raise ValueError(f"requested {k} > {len(elig)} eligible regions")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(elig), size=k, replace=False)
    return [elig[i] for i in sorted(idx)]
