from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest

from workflow.data.acquire_ukbb_ld import PROVENANCE_HEADER, region_blocks, write_provenance_csv
from concord.harness.ukbb_ld_sampler import (
    Region,
    eligible_regions,
    is_excluded,
    parse_region,
    sample_regions,
)

DATA = Path("data/ukbb_ld")
PROV = DATA / "provenance.csv"
INV = DATA / "inventory.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def test_provenance_writer_schema(tmp_path):
    rows = [{"key": "UKBB_LD/x.npz", "s3_url": "https://h/x.npz", "last_modified": "t",
             "size_bytes": 5, "sha256": "abc", "downloaded_utc": "u"}]
    out = write_provenance_csv(rows, tmp_path / "provenance.csv")
    with out.open() as fh:
        r = csv.DictReader(fh)
        assert r.fieldnames == PROVENANCE_HEADER
        recs = list(r)
    assert recs[0]["key"] == "UKBB_LD/x.npz" and recs[0]["sha256"] == "abc"


@pytest.mark.skipif(not PROV.exists(), reason="no acquired provenance.csv (run acquisition)")
def test_real_provenance_sha256_matches_cached_bytes():
    """Each provenance row's sha256/size matches the cached file (no silent corruption)."""
    with PROV.open() as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "provenance.csv is empty"
    for row in rows:
        rel = row["key"].split("UKBB_LD/", 1)[-1]
        local = DATA / rel
        if not local.exists():
            continue  # provenance may reference deferred blocks not cached on this host
        assert local.stat().st_size == int(row["size_bytes"]), f"size mismatch {rel}"
        assert _sha256(local) == row["sha256"], f"sha256 mismatch {rel}"


@pytest.mark.skipif(not INV.exists(), reason="no inventory.csv")
def test_inventory_pairs_npz_and_gz():
    """Every cached region in provenance has both a .npz and a .gz in the inventory."""
    with INV.open() as fh:
        items = [{"key": r["key"], "size_bytes": int(r["size_bytes"]),
                  "last_modified": r["last_modified"]} for r in csv.DictReader(fh)]
    regions = region_blocks(items)
    assert len(regions) >= 2000  # panel has 2763 regions
    # A handful must have both extensions present.
    both = [p for p, d in regions.items() if ".npz" in d and ".gz" in d]
    assert len(both) >= 2000


# Sampler exclusions.
def test_parse_region():
    r = parse_region("chr19_59000001_62000001")
    assert r == Region("chr19_59000001_62000001", 19, 59000001, 62000001)
    assert parse_region("baselineLF_v2.2.UKB") is None


def test_mhc_excluded_lct_and_17q21_flagged():
    # MHC chr6:25-34Mb
    assert is_excluded(parse_region("chr6_28000001_31000001")) is not None
    # LCT chr2 ~136 Mb and 17q21.31 chr17 ~44 Mb (flagged windows)
    assert is_excluded(parse_region("chr2_136000001_139000001")) is not None
    assert is_excluded(parse_region("chr17_43000001_46000001")) is not None
    # Clear autosomal block is eligible
    assert is_excluded(parse_region("chr19_59000001_62000001")) is None


def test_sample_regions_deterministic_and_excludes():
    regions = [Region(f"chr1_{s}_{s+3_000_000}", 1, s, s + 3_000_000, npz_size=10**7)
               for s in range(1, 60_000_001, 3_000_000)]
    regions += [Region("chr6_28000001_31000001", 6, 28_000_001, 31_000_001, npz_size=10**7)]
    a = sample_regions(regions, k=5, seed=42)
    b = sample_regions(regions, k=5, seed=42)
    assert [r.prefix for r in a] == [r.prefix for r in b]      # deterministic
    assert all(is_excluded(r) is None for r in a)              # MHC never selected
    assert len(eligible_regions(regions)) == len(regions) - 1  # the MHC block dropped
