"""Represent the simulation window and its ordered variants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from concord.harness.seeds import derive_seed

N_TARGET = 3000          #  "~3k SNPs" working scale
WHOLE_BLOCK_MAX = 4000   # blocks at or below this are used whole


@dataclass(frozen=True)
class LocusWindow:
    prefix: str
    start_idx: int        # inclusive start index into the block's SNP order
    end_idx: int          # exclusive end index
    bp_start: int         # BP of start_idx
    bp_end: int           # BP of (end_idx - 1)
    block_p: int          # total SNPs in the source block
    whole_block: bool     # True iff the whole block was used


def locus_window(prefix: str, bp_positions: np.ndarray, base_seed: int) -> LocusWindow:
    """Return the frozen 3,000-SNP :class:`LocusWindow` for ``prefix``.

    ``bp_positions`` is the block's per-SNP base-pair positions in stored order (from the
    panel ``.gz``). Determinism: the window start is ``derive_seed(base_seed, prefix, 0)``
    reduced modulo the number of admissible start indices.
    """
    bp = np.asarray(bp_positions)
    p = int(bp.shape[0])
    if p <= WHOLE_BLOCK_MAX:
        return LocusWindow(prefix, 0, p, int(bp[0]), int(bp[-1]), p, True)
    n_starts = p - N_TARGET + 1
    start = int(derive_seed(base_seed, prefix, 0) % n_starts)
    end = start + N_TARGET
    return LocusWindow(prefix, start, end, int(bp[start]), int(bp[end - 1]), p, False)
