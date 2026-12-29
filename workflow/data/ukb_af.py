"""Match baselineLF frequencies by chromosome, position and unordered allele pair.

The simulation uses these frequencies to select common variants (MAF >= 0.01).
The SNP tables supplied with PolyFun LD blocks lack this column.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# baselineLF UKBB.{chr}.info columns: RS  ID  CHR  POS  A1  A2  MAF
_INFO_USECOLS = ["CHR", "POS", "A1", "A2", "MAF"]


def _allele_key(a1: str, a2: str) -> frozenset:
    return frozenset((str(a1).upper(), str(a2).upper()))


def info_path(info_dir: str | Path, chrom: int) -> Path:
    return Path(info_dir) / f"UKBB.{int(chrom)}.info"


def load_baselinelf_af_for_windows(
    info_dir: str | Path,
    windows: list[tuple[int, int, int]],
    *,
    chunksize: int = 2_000_000,
) -> dict[tuple[int, int, frozenset], float]:
    """Return ``{(chrom, pos, {alleles}) -> MAF}`` for variants in any ``(chrom, a, b)`` window.

    Reads only the per-chromosome ``UKBB.{chr}.info`` files needed by ``windows``. ``MAF`` is the
    white-British minor-allele frequency; it is folded defensively (``min(f, 1-f)``) so an
    accidental allele-frequency column would still yield a MAF.
    """
    by_chrom: dict[int, list[tuple[int, int]]] = {}
    for chrom, a, b in windows:
        by_chrom.setdefault(int(chrom), []).append((int(a), int(b)))

    lookup: dict[tuple[int, int, frozenset], float] = {}
    for chrom, intervals in by_chrom.items():
        path = info_path(info_dir, chrom)
        if not path.exists():
            raise FileNotFoundError(f"baselineLF info file missing for chr{chrom}: {path}")
        lo = min(a for a, _ in intervals)
        hi = max(b for _, b in intervals)
        reader = pd.read_csv(
            path, sep=r"\s+", usecols=_INFO_USECOLS,
            dtype={"CHR": "int64", "POS": "int64", "A1": "string", "A2": "string",
                   "MAF": "float64"},
            chunksize=chunksize,
        )
        for chunk in reader:
            sub = chunk[(chunk["POS"] >= lo) & (chunk["POS"] <= hi)]
            if sub.empty:
                continue
            for pos, a1, a2, maf in zip(sub["POS"], sub["A1"], sub["A2"], sub["MAF"]):
                p = int(pos)
                if any(a <= p <= b for a, b in intervals):
                    f = float(maf)
                    lookup[(int(chrom), p, _allele_key(a1, a2))] = min(f, 1.0 - f)
    return lookup


def pair_window_maf(
    snps: pd.DataFrame,
    lookup: dict[tuple[int, int, frozenset], float],
) -> tuple[np.ndarray, float]:
    """Return (MAF vector aligned to ``snps`` rows; NaN where unmatched, match_rate).

    ``snps`` must carry ``CHR, BP, A1, A2`` (the ``harness.ukbb_ld`` canonical names). This is
    the validated matcher carried over unchanged from the prior ``data/neale_maf.py``.
    """
    chrom = snps["CHR"].to_numpy()
    bp = snps["BP"].to_numpy()
    a1 = snps["A1"].to_numpy()
    a2 = snps["A2"].to_numpy()
    maf = np.full(len(snps), np.nan, dtype=float)
    for i in range(len(snps)):
        key = (int(chrom[i]), int(bp[i]), _allele_key(a1[i], a2[i]))
        v = lookup.get(key)
        if v is not None:
            maf[i] = v
    matched = int(np.isfinite(maf).sum())
    rate = matched / len(snps) if len(snps) else 0.0
    return maf, float(rate)
