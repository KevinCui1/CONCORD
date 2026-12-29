"""Vendored PolyFun LD reader.

This is a **faithful extraction** of the LD-format-reading logic of
``finemapper.py::load_ld_npz`` from PolyFun (omerwe/polyfun), not a reimplementation:
the symmetrization step and every sanity assertion are preserved byte-for-byte.

Upstream provenance (pinned)
----------------------------
- repo      : https://github.com/omerwe/polyfun
- file      : finemapper.py
- commit    : 8b17b4ec87fde11f8d216c049c08d1420cd25de6  (2024-12-09)
- file sha256: 0f3a0ec288bd0e1581d1ce700f878d9c416c70b253288882763c305a43484dae
- function  : load_ld_npz
(Also recorded in ``env/data.provenance.md``.)

PolyFun on-disk format (the reason the symmetrization below is mandatory)
-------------------------------------------------------------------------
A region is two files sharing a prefix ``chr{c}_{start}_{end}``:
  * ``<prefix>.gz``  -- whitespace-delimited SNP metadata table (one row per SNP),
                       columns ``rsid chromosome position allele1 allele2`` (+ possibly more).
  * ``<prefix>.npz`` -- a scipy.sparse matrix storing the **triangular** LD (off-diagonal
                       entries once; diagonal stored as 0.5). The full symmetric correlation
                       matrix is ``M + M.T`` -> unit diagonal. This is why the upstream code
                       does ``ld_arr = ld_arr + ld_arr.T`` and then asserts ``diag == 1``.

We keep the upstream column-rename (rsid->SNP, chromosome->CHR, position->BP,
allele1->A1, allele2->A2) so downstream code sees PolyFun's canonical names.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import sparse


def load_ld_npz(ld_prefix: str):
    """Load a PolyFun LD region as ``(R, df_ld_snps)``.

    Verbatim port of PolyFun ``finemapper.py::load_ld_npz`` (pinned commit above),
    minus the logging/timing lines. ``R`` is a dense float symmetric correlation
    matrix with unit diagonal; ``df_ld_snps`` is the per-SNP metadata aligned row-wise.

    Raises the same errors as upstream on a missing/mismatched file.
    """
    # --- load SNPs info (parquet preferred upstream; .gz is the UKBB-LD panel format) ---
    snps_filename_parquet = ld_prefix + ".parquet"
    snps_filename_gz = ld_prefix + ".gz"
    if os.path.exists(snps_filename_parquet):
        df_ld_snps = pd.read_parquet(snps_filename_parquet)
    elif os.path.exists(snps_filename_gz):
        df_ld_snps = pd.read_table(snps_filename_gz, sep=r"\s+")
        df_ld_snps.rename(
            columns={
                "allele1": "A1",
                "allele2": "A2",
                "position": "BP",
                "chromosome": "CHR",
                "rsid": "SNP",
            },
            inplace=True,
            errors="ignore",
        )
    else:
        raise ValueError(
            "couldn't find SNPs file %s or %s" % (snps_filename_parquet, snps_filename_gz)
        )

    # --- load LD matrix (triangular -> symmetrize -> validate, exactly as upstream) ---
    R_filename = ld_prefix + ".npz"
    if not os.path.exists(R_filename):
        raise IOError("%s not found" % (R_filename))
    ld_arr = sparse.load_npz(R_filename).toarray()
    ld_arr = ld_arr + ld_arr.T
    assert np.allclose(np.diag(ld_arr), 1.0)
    assert np.all(~np.isnan(ld_arr))

    # sanity checks
    assert ld_arr.shape[0] == ld_arr.shape[1]
    if ld_arr.shape[0] != df_ld_snps.shape[0]:
        raise ValueError("LD matrix has a different number of SNPs than the SNPs file")

    return ld_arr, df_ld_snps
