"""Check variant ordering and LD reconstruction against cached reference blocks."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from concord.harness.ukbb_ld import LDBlock, load_block, window_block

REAL_DIR = Path("data/ukbb_ld")
PILOT = ["chr19_59000001_62000001", "chr21_48000001_51000001", "chr13_115000001_118000001"]


def _write_polyfun_region(dir_: Path, prefix: str, C: np.ndarray, *,
                          with_maf: bool = False) -> None:
    """Write a (.npz, .gz) pair in PolyFun on-disk format for a symmetric corr matrix C.

    The .npz stores the upper triangle plus a 0.5 diagonal, so loader's ``M + M.T`` -> C.
    """
    p = C.shape[0]
    M = np.triu(C, k=1) + 0.5 * np.eye(p)        # upper off-diag + half diagonal
    sparse.save_npz(dir_ / f"{prefix}.npz", sparse.csr_matrix(M))
    cols = ["rsid", "chromosome", "position", "allele1", "allele2"]
    rows = []
    for i in range(p):
        row = [f"rs{i}", "19", str(59_000_000 + i * 100), "A", "G"]
        rows.append(row)
    if with_maf:
        cols.append("A1FREQ")
        for i, row in enumerate(rows):
            row.append(f"{0.1 + 0.3 * i / max(p - 1, 1):.4f}")  # 0.1..0.4
    text = " ".join(cols) + "\n" + "\n".join(" ".join(r) for r in rows) + "\n"
    with gzip.open(dir_ / f"{prefix}.gz", "wt") as fh:
        fh.write(text)


def _random_corr(p: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p + 3))
    cov = A @ A.T
    d = np.sqrt(np.diag(cov))
    C = cov / np.outer(d, d)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return C


def test_fixture_roundtrip_symmetrization(tmp_path):
    """Loader reconstructs C exactly from the triangular PolyFun storage; format checks pass."""
    C = _random_corr(20, seed=1)
    _write_polyfun_region(tmp_path, "chr19_1_2", C)
    block = load_block("chr19_1_2", data_dir=tmp_path)
    assert isinstance(block, LDBlock)
    assert block.R.shape == (20, 20)
    assert np.allclose(block.R, C, atol=1e-6)            # M + M.T == C
    assert np.allclose(np.diag(block.R), 1.0)
    assert np.allclose(block.R, block.R.T)
    assert block.maf is None                              # no freq column in this fixture


def test_fixture_maf_detection_and_folding(tmp_path):
    """When a freq column is present, MAF is detected and folded to the minor allele [0,0.5]."""
    C = _random_corr(10, seed=2)
    _write_polyfun_region(tmp_path, "chr19_1_2", C, with_maf=True)
    block = load_block("chr19_1_2", data_dir=tmp_path)
    assert block.maf is not None
    assert block.maf.shape == (10,)
    assert np.all(block.maf >= 0) and np.all(block.maf <= 0.5)


def test_fixture_window_matches_full_slice(tmp_path):
    """window_block (sparse-slice-before-densify) equals the dense full-block slice."""
    C = _random_corr(30, seed=3)
    _write_polyfun_region(tmp_path, "chr19_1_2", C)
    full = load_block("chr19_1_2", data_dir=tmp_path)
    bp = full.snps["BP"].to_numpy()
    lo, hi = int(bp[5]), int(bp[20])
    win = window_block("chr19_1_2", lo, hi, data_dir=tmp_path)
    idx = np.flatnonzero((bp >= lo) & (bp <= hi))
    assert win.R.shape[0] == idx.size
    assert np.allclose(win.R, full.R[np.ix_(idx, idx)], atol=1e-6)
    assert list(win.snps["SNP"]) == [f"rs{i}" for i in idx]


def test_fixture_size_mismatch_raises(tmp_path):
    """A .gz/.npz SNP-count mismatch is rejected (upstream contract preserved)."""
    C = _random_corr(8, seed=4)
    _write_polyfun_region(tmp_path, "chr19_1_2", C)
    # Corrupt the .gz to have one fewer SNP row.
    import pandas as pd
    df = pd.read_table(tmp_path / "chr19_1_2.gz", sep=r"\s+")
    df.iloc[:-1].to_csv(tmp_path / "chr19_1_2.gz", sep=" ", index=False,
                        compression="gzip")
    with pytest.raises(ValueError):
        load_block("chr19_1_2", data_dir=tmp_path)


def _cached(prefix: str) -> bool:
    return (REAL_DIR / f"{prefix}.npz").exists() and (REAL_DIR / f"{prefix}.gz").exists()


@pytest.mark.parametrize("prefix", PILOT)
def test_real_block_format_sanity(prefix):
    if not _cached(prefix):
        pytest.skip(f"real block {prefix} not cached (run workflow.data.acquire_ukbb_ld download)")
    b = load_block(prefix)                  # load_block runs _validate_R internally
    assert b.R.shape[0] == b.snps.shape[0]
    assert b.R.shape[0] > 0
    assert np.allclose(np.diag(b.R), 1.0, atol=1e-4)
    assert np.allclose(b.R, b.R.T, atol=1e-4)
    assert np.nanmax(np.abs(b.R)) <= 1.0 + 1e-4
    assert np.all(np.isfinite(b.R))
    # PolyFun UKBB-LD .gz carries no freq column (recorded finding): maf is None here.
    assert b.maf is None


def test_real_block_window_consistency():
    prefix = PILOT[0]
    if not _cached(prefix):
        pytest.skip(f"real block {prefix} not cached")
    full = load_block(prefix)
    bp = full.snps["BP"].to_numpy()
    lo = int(np.quantile(bp, 0.40)); hi = int(np.quantile(bp, 0.60))
    win = window_block(prefix, lo, hi)
    idx = np.flatnonzero((bp >= lo) & (bp <= hi))
    assert win.R.shape[0] == idx.size
    assert np.allclose(win.R, full.R[np.ix_(idx, idx)], atol=1e-4)
