"""Match variant IDs and alleles and orient summary statistics to the LD reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl

_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
_AMBIGUOUS = ({"A", "T"}, {"C", "G"})


def _is_ambiguous(a: str, b: str) -> bool:
    return {a, b} in _AMBIGUOUS


@dataclass(frozen=True)
class AlignedLocus:
    """Result of aligning a trait to one block's kept SNPs."""
    z: np.ndarray            # oriented z for the matched SNPs (length = n_matched)
    kept_pos: np.ndarray     # indices INTO the `kept` ordering for the matched SNPs (sorted, unique)
    maf: np.ndarray          # minor-allele frequency (from the sumstats af_alt) for matched SNPs
    n_est: float             # median sumstats-derived effective N over matched SNPs
    n_matched: int
    n_kept: int
    n_flipped: int
    n_ambiguous_dropped: int


def align_trait_to_block(
    kept_snps: pd.DataFrame,
    trait: pl.DataFrame,
    chrom: int,
) -> AlignedLocus:
    """Align ``trait`` (chr,pos,ref,alt,z,se,af_alt) to ``kept_snps`` (CHR,BP,A1,A2).

    ``kept_snps`` rows are in the `kept` ordering (so row i ↔ kept index i). Returns the matched
    subset with z oriented to the panel A1 allele and the index positions into `kept`.
    """
    # Build a lookup from (pos) -> trait row for this chromosome. Pan-UKBB has one EUR assoc per
    # biallelic variant at a position in our use; if multiple, the first by (pos) after dedup wins.
    tch = trait.filter(pl.col("chr") == chrom)
    if tch.height == 0:
        return AlignedLocus(np.empty(0), np.empty(0, int), np.empty(0), float("nan"),
                            0, len(kept_snps), 0, 0)
    by_pos: dict[int, list[dict]] = {}
    for r in tch.iter_rows(named=True):
        by_pos.setdefault(int(r["pos"]), []).append(r)

    a1 = kept_snps["A1"].astype(str).str.upper().to_numpy()
    a2 = kept_snps["A2"].astype(str).str.upper().to_numpy()
    bp = kept_snps["BP"].astype(np.int64).to_numpy()

    z_list, idx_list, maf_list, n_list = [], [], [], []
    n_flipped = n_ambig = 0
    for i in range(len(kept_snps)):
        cand = by_pos.get(int(bp[i]))
        if not cand:
            continue
        pa1, pa2 = a1[i], a2[i]
        if _is_ambiguous(pa1, pa2):
            n_ambig += 1
            continue
        matched = None
        for r in cand:
            ref, alt = str(r["ref"]).upper(), str(r["alt"]).upper()
            if {ref, alt} == {pa1, pa2}:
                matched = (r, ref, alt)
                break
        if matched is None:
            continue
        r, ref, alt = matched
        if alt == pa1:                       # effect allele already the panel A1
            z = float(r["z"])
        else:                                # alt == pa2 → re-reference z to A1
            z = -float(r["z"])
            n_flipped += 1
        af = float(r["af_alt"])
        maf = min(af, 1.0 - af)
        n_eff = 1.0 / (float(r["se"]) ** 2 * 2.0 * maf * (1.0 - maf)) if 0 < maf < 0.5 else np.nan
        z_list.append(z)
        idx_list.append(i)
        maf_list.append(maf)
        n_list.append(n_eff)

    if not idx_list:
        return AlignedLocus(np.empty(0), np.empty(0, int), np.empty(0), float("nan"),
                            0, len(kept_snps), 0, n_ambig)
    order = np.argsort(idx_list)
    z_arr = np.asarray(z_list)[order]
    idx_arr = np.asarray(idx_list, dtype=int)[order]
    maf_arr = np.asarray(maf_list)[order]
    n_arr = np.asarray(n_list)[order]
    n_est = float(np.nanmedian(n_arr)) if np.isfinite(n_arr).any() else float("nan")
    return AlignedLocus(z=z_arr, kept_pos=idx_arr, maf=maf_arr, n_est=n_est,
                        n_matched=idx_arr.size, n_kept=len(kept_snps),
                        n_flipped=n_flipped, n_ambiguous_dropped=n_ambig)
