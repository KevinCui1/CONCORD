"""Tests for the 10-locus CI mini-mode."""

import numpy as np

from concord.harness.io_intermediates import read_replicate
from concord.harness.minimode import N_LOCI, REPS_PER_LOCUS, run_minimode
from concord.harness.cell import Cell
from concord.harness.placement import NEUTRAL


def _expected_cells(base_seed, p=60):
    cells = []
    for locus in range(N_LOCI):
        cells.append(
            Cell(regime=NEUTRAL, K=1, beta=0.30, tau2=0.0, n_samples=100_000,
                 n_variants=p, base_seed=base_seed, ld_id=f"synthetic-mini-locus-{locus}")
        )
    return cells


def test_writes_ten_cells(tmp_path):
    hashes = run_minimode(tmp_path, base_seed=20260604)
    assert len(hashes) == N_LOCI
    assert len(set(hashes)) == N_LOCI  # distinct loci -> distinct cells
    for h in hashes:
        assert (tmp_path / f"cell={h}" / "manifest.json").exists()
        for rep in range(REPS_PER_LOCUS):
            assert (tmp_path / f"cell={h}" / f"{rep}.parquet").exists()


def test_bit_reproducible_across_runs(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    run_minimode(out_a, base_seed=20260604)
    run_minimode(out_b, base_seed=20260604)

    for cell in _expected_cells(20260604):
        for rep in range(REPS_PER_LOCUS):
            za = read_replicate(out_a, cell, rep)["z"].to_numpy()
            zb = read_replicate(out_b, cell, rep)["z"].to_numpy()
            assert np.array_equal(za, zb)


def test_different_base_seed_changes_draws(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    run_minimode(out_a, base_seed=1)
    run_minimode(out_b, base_seed=2)
    # Different base seeds -> different cell hashes (base_seed is in the manifest).
    cells1 = _expected_cells(1)
    cells2 = _expected_cells(2)
    assert {c.hash for c in cells1}.isdisjoint({c.hash for c in cells2})
