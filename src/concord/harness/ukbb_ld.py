"""Read the triangular UKBB-LD matrix and its ordered variant metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from concord.harness._vendor.polyfun_ld import load_ld_npz

# PolyFun lacks allele frequencies. Pilot runs use matched baselineLF records.
_MAF_CANDIDATES = ("MAF", "maf", "A1FREQ", "a1freq", "AF", "af", "FRQ", "frq", "minor_AF")


@dataclass(frozen=True)
class LDBlock:
    """A loaded real LD region.

    Attributes
    ----------
    R        : (p, p) dense float symmetric correlation matrix, unit diagonal.
    snps     : per-SNP metadata (PolyFun canonical names: SNP, CHR, BP, A1, A2, ...).
    maf      : (p,) MAF vector if the panel metadata carries one, else None.
    prefix   : region prefix (e.g. 'chr19_59000001_62000001').
    """

    R: np.ndarray
    snps: pd.DataFrame
    maf: np.ndarray | None
    prefix: str


def _extract_maf(snps: pd.DataFrame) -> np.ndarray | None:
    for col in _MAF_CANDIDATES:
        if col in snps.columns:
            af = snps[col].to_numpy(dtype=float)
            # Fold any allele frequency to a MINOR-allele frequency in [0, 0.5].
            return np.minimum(af, 1.0 - af)
    return None


def _validate_R(R: np.ndarray, atol: float = 1e-4) -> None:
    """Correlation-matrix format/sanity checks (NOT a G1a/G1b gate -- no threshold asserted)."""
    assert R.ndim == 2 and R.shape[0] == R.shape[1], "R must be square"
    assert np.all(np.isfinite(R)), "R has non-finite entries"
    assert np.allclose(np.diag(R), 1.0, atol=atol), "diagonal must be ~1"
    assert np.allclose(R, R.T, atol=atol), "R must be symmetric"
    assert np.nanmax(np.abs(R)) <= 1.0 + atol, "|R| must be <= 1"


def load_block(prefix: str, data_dir: str | Path = "data/ukbb_ld",
               validate: bool = True) -> LDBlock:
    """Load a full real LD block by region ``prefix`` from ``data_dir``.

    Densifies the whole block -- safe for the small pilot terminal blocks; for large
    central blocks prefer :func:`window_block`.
    """
    ld_prefix = str(Path(data_dir) / prefix)
    R, snps = load_ld_npz(ld_prefix)
    R = np.asarray(R, dtype=np.float64)
    if validate:
        _validate_R(R)
    return LDBlock(R=R, snps=snps.reset_index(drop=True), maf=_extract_maf(snps), prefix=prefix)


def window_block(prefix: str, bp_start: int, bp_end: int,
                 data_dir: str | Path = "data/ukbb_ld", validate: bool = True) -> LDBlock:
    """Load only the SNPs with ``bp_start <= BP <= bp_end`` from a region, RAM-safely.

    The sparse triangular matrix is sliced to the window indices *before* symmetrizing and
    densifying, so a large central block never materializes in full dense form. Replicates
    the vendored loader's ``M + M.T`` symmetrization and unit-diagonal contract on the slice.
    """
    ld_prefix = Path(data_dir) / prefix
    gz = ld_prefix.with_suffix(".gz") if ld_prefix.suffix else Path(str(ld_prefix) + ".gz")
    npz = Path(str(ld_prefix) + ".npz")

    snps = pd.read_table(gz, sep=r"\s+")
    snps.rename(columns={"allele1": "A1", "allele2": "A2", "position": "BP",
                         "chromosome": "CHR", "rsid": "SNP"}, inplace=True, errors="ignore")
    if "BP" not in snps.columns:
        raise ValueError(f"{gz} has no position column to window on")

    bp = snps["BP"].to_numpy()
    mask = (bp >= bp_start) & (bp <= bp_end)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise ValueError(f"no SNPs in window {bp_start}-{bp_end} for {prefix}")

    tri = sparse.load_npz(npz)            # triangular sparse (diag stored as 0.5)
    sub = tri.tocsr()[idx][:, idx].toarray()
    R = np.asarray(sub + sub.T, dtype=np.float64)
    sub_snps = snps.iloc[idx].reset_index(drop=True)
    if validate:
        _validate_R(R)
    if R.shape[0] != sub_snps.shape[0]:
        raise ValueError("windowed LD matrix and SNP table size mismatch")
    return LDBlock(R=R, snps=sub_snps, maf=_extract_maf(sub_snps), prefix=prefix)
