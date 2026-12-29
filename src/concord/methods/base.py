"""Shared fine-mapper interface, convergence status and credible-set representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Status vocabulary for a wrapped run. Kept small and explicit so the later
# non-convergence accounting can categorise runs without guesswork.
STATUS_OK = "ok"
STATUS_NON_CONVERGED = "non_converged"
STATUS_ERROR = "error"


@dataclass
class CredibleSet:
    """One credible set reported by a method, in its own native convention.

    Attributes
    ----------
    indices : np.ndarray
        Sorted variant indices (into the locus's 0..p-1 ordering) in the set.
    coverage_level : float
        Nominal coverage the set targets (0.95 for the gate-relevant sets).
    purity_min_abs_corr : float
        Method-native purity = minimum absolute correlation (min |r|) among the
        set's members. A singleton set has purity 1.0 by convention.
    passes_native_threshold : bool
        True iff this set clears the method's OWN reporting threshold (e.g. a
        SuSiE-family CS clearing its ``min_abs_corr`` purity filter; an RSparsePro
        effect group satisfying ``minldthres``). Feeds the G1a "confident" clause.
    """

    indices: np.ndarray
    coverage_level: float
    purity_min_abs_corr: float
    passes_native_threshold: bool


@dataclass
class FineMapResult:
    """Uniform result returned by every Stage-1 core wrapper.

    Attributes
    ----------
    method : str
        Method identifier (for example, ``"susie_rss"``).
    pip : np.ndarray
        Per-variant posterior inclusion probabilities, length p, each in [0, 1].
    credible_sets : list[CredibleSet]
        The method's reported credible sets (may be empty).
    converged : bool
        Whether the method reported convergence (best available native signal).
    status : str
        One of ``STATUS_OK`` / ``STATUS_NON_CONVERGED`` / ``STATUS_ERROR``.
    runtime_s : float
        Wall-clock seconds for the underlying method call.
    extra : dict
        Method-native diagnostics (e.g. estimated tau^2, iteration count, vare).
    """

    method: str
    pip: np.ndarray
    credible_sets: list[CredibleSet] = field(default_factory=list)
    converged: bool = True
    status: str = STATUS_OK
    runtime_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self, n_variants: int) -> None:
        """Light structural self-check (NOT a gate; structural integrity only).

        Verifies the PIP vector has the right length and lies in [0, 1], and that
        every credible-set index is in range. Raises ``ValueError`` on violation.
        This guards the *contract*, not any scientific threshold.
        """
        pip = np.asarray(self.pip, dtype=float)
        if pip.shape != (n_variants,):
            raise ValueError(
                f"{self.method}: pip has shape {pip.shape}, expected ({n_variants},)"
            )
        if np.any(~np.isfinite(pip)):
            raise ValueError(f"{self.method}: pip contains non-finite values")
        if np.any(pip < -1e-9) or np.any(pip > 1 + 1e-9):
            raise ValueError(f"{self.method}: pip values outside [0, 1]")
        for cs in self.credible_sets:
            idx = np.asarray(cs.indices)
            if idx.size and (idx.min() < 0 or idx.max() >= n_variants):
                raise ValueError(f"{self.method}: credible-set index out of range")


def min_abs_corr(R: np.ndarray, indices) -> float:
    """Minimum absolute off-diagonal correlation among ``indices`` (purity).

    Returns 1.0 for an empty or singleton set (the susieR/SuSiE-inf convention).
    """
    idx = np.asarray(indices)
    if idx.size <= 1:
        return 1.0
    sub = np.abs(R[np.ix_(idx, idx)])
    # Off-diagonal minimum; diagonal is 1.0 and irrelevant to purity.
    mask = ~np.eye(idx.size, dtype=bool)
    return float(sub[mask].min())
