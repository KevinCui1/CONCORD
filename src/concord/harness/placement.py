"""Causal-variant placement for simulation truth regimes.

The implemented neutral regime samples uniformly without replacement from variants
with MAF at least 0.01. Annotation-enriched and comparator-favoring placement are
explicitly unimplemented and raise ``NotImplementedError``.
"""

from __future__ import annotations

import numpy as np

MAF_MIN = 0.01

NEUTRAL = "neutral"
ANNOTATION_ENRICHED = "annotation_enriched"
CFP = "cfp"

_DEFERRED = {
    ANNOTATION_ENRICHED: "annotation-enriched regime is deferred (needs an independent annotation)",
    CFP: "comparator-favoring-placement regime is deferred (needs labeled CFP inputs)",
}


def place_causals(
    maf: np.ndarray,
    K: int,
    rng: np.random.Generator,
    regime: str = NEUTRAL,
) -> np.ndarray:
    """Return sorted indices of the ``K`` causal variants.

    Parameters
    ----------
    maf : np.ndarray
        Per-variant minor allele frequency (length p).
    K : int
        Number of causal variants to place. Must not exceed the number of eligible variants.
    rng : np.random.Generator
        Seeded random-number generator.
    regime : str
        Truth regime; only ``neutral`` is currently implemented.
    """
    if regime in _DEFERRED:
        raise NotImplementedError(_DEFERRED[regime])
    if regime != NEUTRAL:
        raise ValueError(f"unknown regime: {regime!r}")

    maf = np.asarray(maf, dtype=float)
    if K < 0:
        raise ValueError("K must be >= 0")
    if K == 0:
        return np.empty(0, dtype=int)

    eligible = np.flatnonzero(maf >= MAF_MIN)
    if eligible.size < K:
        raise ValueError(
            f"cannot place K={K} causals: only {eligible.size} variants have MAF >= {MAF_MIN}"
        )
    chosen = rng.choice(eligible, size=K, replace=False)
    return np.sort(chosen)
