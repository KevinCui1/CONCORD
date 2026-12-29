"""Stratify pilot loci and record the selected windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from concord.harness.seeds import derive_seed


def tertile_labels(values: np.ndarray) -> np.ndarray:
    """Map each value to a tertile label in {0,1,2} by the sample's 1/3 and 2/3 quantiles."""
    v = np.asarray(values, dtype=float)
    q1, q2 = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
    return np.where(v <= q1, 0, np.where(v <= q2, 1, 2)).astype(int)


@dataclass(frozen=True)
class Candidate:
    prefix: str
    block_p: int          # SNPs in the source block (from .gz)
    npz_size: int         # bytes of the block's .npz (from inventory)
    window_span_bp: int   # bp span of the 3,000-SNP window
    ld_density_proxy: float       # npz_size / block_p
    snp_density_proxy: float      # N_TARGET / (window_span_bp / 1e6)


def stratified_select(
    candidates: list[Candidate],
    base_seed: int,
    *,
    per_cell: int = 2,
    target_total: int = 18,
) -> list[dict]:
    """Select ~``target_total`` candidates across the 3x3 (LD-density x SNP-density) grid.

    Within each non-empty cell, candidates are ordered by a seeded key and the first
    ``per_cell`` are taken. If the grid yields fewer than ``target_total`` (sparse cells),
    the remainder are back-filled deterministically from the most-populated cells. Returns a
    list of dicts ``{prefix, ld_tertile, snp_tertile, ...candidate fields...}`` sorted by
    (ld_tertile, snp_tertile, prefix).
    """
    if not candidates:
        return []
    ld = tertile_labels([c.ld_density_proxy for c in candidates])
    sd = tertile_labels([c.snp_density_proxy for c in candidates])

    cells: dict[tuple[int, int], list[tuple[int, Candidate]]] = {}
    for i, c in enumerate(candidates):
        cells.setdefault((int(ld[i]), int(sd[i])), []).append((i, c))

    def seeded_order(cell_key, members):
        # deterministic per-cell ordering via derive_seed on the prefix
        tag = f"ld{cell_key[0]}_sd{cell_key[1]}"
        return sorted(members, key=lambda im: derive_seed(base_seed, f"{tag}|{im[1].prefix}", 0))

    chosen: list[tuple[tuple[int, int], Candidate]] = []
    leftovers: list[tuple[tuple[int, int], Candidate]] = []
    for key in sorted(cells):
        ordered = seeded_order(key, cells[key])
        for j, (_i, c) in enumerate(ordered):
            (chosen if j < per_cell else leftovers).append((key, c))

    # Back-fill to target_total from leftovers (most-populated cells first, then seeded).
    if len(chosen) < target_total and leftovers:
        leftovers.sort(key=lambda kc: (-len(cells[kc[0]]),
                                       derive_seed(base_seed, f"fill|{kc[1].prefix}", 0)))
        for key, c in leftovers:
            if len(chosen) >= target_total:
                break
            chosen.append((key, c))

    out = []
    for key, c in chosen:
        out.append({
            "prefix": c.prefix,
            "ld_tertile": key[0],
            "snp_tertile": key[1],
            "block_p": c.block_p,
            "npz_size": c.npz_size,
            "window_span_bp": c.window_span_bp,
            "ld_density_proxy": c.ld_density_proxy,
            "snp_density_proxy": c.snp_density_proxy,
        })
    out.sort(key=lambda d: (d["ld_tertile"], d["snp_tertile"], d["prefix"]))
    return out
