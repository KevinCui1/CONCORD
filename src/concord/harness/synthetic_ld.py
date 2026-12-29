"""TEST-ONLY synthetic LD blocks.

The M1.1 generative engine is validated without real data. This module fabricates a
positive-semidefinite correlation matrix and a MAF vector so the generator and its
tests can run on a self-contained, reproducible fixture.

This is not real LD. Real near-in-sample UKB LD blocks from the PolyFun UKBB-LD panel
replace these fixtures in the data-acquisition step; the generator code is format-
agnostic and consumes a dense R matrix either way.
"""

from __future__ import annotations

import numpy as np


def synthetic_ld(
    p: int,
    rng: np.random.Generator,
    n_factors: int = 5,
    ar_rho: float = 0.6,
) -> np.ndarray:
    """Return a (p x p) PSD correlation matrix with realistic-ish local + low-rank structure.

    Built as a normalized AR(1)-style banded matrix plus a low-rank factor component,
    then converted to a correlation matrix (unit diagonal). Always PSD by construction.
    """
    idx = np.arange(p)
    band = ar_rho ** np.abs(idx[:, None] - idx[None, :])      # PSD AR(1) correlation
    F = rng.standard_normal((p, n_factors))
    lowrank = F @ F.T / n_factors                              # PSD low-rank component
    cov = band + 0.3 * lowrank
    d = np.sqrt(np.diag(cov))
    R = cov / np.outer(d, d)                                   # correlation matrix (unit diagonal)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def synthetic_maf(
    p: int,
    rng: np.random.Generator,
    low: float = 0.01,
    high: float = 0.5,
) -> np.ndarray:
    """Return a length-p MAF vector drawn uniformly in [low, high]."""
    return rng.uniform(low, high, size=p)
