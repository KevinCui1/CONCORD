from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from analysis.realdata.align import align_trait_to_block


def _kept(rows):
    """rows: list of (BP, A1, A2) -> kept_snps DataFrame in kept order."""
    return pd.DataFrame(rows, columns=["BP", "A1", "A2"])


def _trait(rows):
    """rows: list of (pos, ref, alt, z, se, af_alt) -> trait polars frame on chr=1."""
    return pl.DataFrame(
        {"chr": [1] * len(rows),
         "pos": [r[0] for r in rows], "ref": [r[1] for r in rows], "alt": [r[2] for r in rows],
         "z": [r[3] for r in rows], "se": [r[4] for r in rows], "af_alt": [r[5] for r in rows]})


def test_exact_match_keeps_sign_and_swap_flips():
    kept = _kept([(100, "A", "G"), (200, "C", "T")])
    # locus1: panel A1=A,A2=G; trait alt=G (==A2) -> flip;  locus2: A1=C,A2=T; trait alt=C(==A1)->keep
    trait = _trait([(100, "A", "G", 4.0, 0.1, 0.3),    # alt=G == A2 -> flip
                    (200, "T", "C", 5.0, 0.1, 0.3)])   # alt=C == A1 -> keep
    out = align_trait_to_block(kept, trait, chrom=1)
    assert out.n_matched == 2
    assert np.allclose(out.kept_pos, [0, 1])
    assert np.isclose(out.z[0], -4.0)                  # flipped
    assert np.isclose(out.z[1], 5.0)                   # kept
    assert out.n_flipped == 1


def test_strand_ambiguous_dropped():
    kept = _kept([(100, "A", "T"), (200, "C", "G")])
    trait = _trait([(100, "A", "T", 4.0, 0.1, 0.3), (200, "C", "G", 4.0, 0.1, 0.3)])
    out = align_trait_to_block(kept, trait, chrom=1)
    assert out.n_matched == 0
    assert out.n_ambiguous_dropped == 2


def test_allele_mismatch_and_missing_position_dropped():
    kept = _kept([(100, "A", "G"), (300, "C", "T")])
    trait = _trait([(100, "A", "C", 4.0, 0.1, 0.3),    # allele set {A,C} != {A,G} -> drop
                    (999, "C", "T", 4.0, 0.1, 0.3)])   # position 999 not in kept -> drop (300 absent)
    out = align_trait_to_block(kept, trait, chrom=1)
    assert out.n_matched == 0


def test_indices_sorted_and_n_estimate_positive():
    kept = _kept([(100, "A", "G"), (200, "C", "T"), (300, "A", "C")])
    trait = _trait([(300, "A", "C", 3.0, 0.05, 0.25),
                    (100, "G", "A", 3.0, 0.05, 0.25)])  # provided out of order; both biallelic
    out = align_trait_to_block(kept, trait, chrom=1)
    assert out.n_matched == 2
    assert list(out.kept_pos) == [0, 2]                # sorted into kept order
    assert np.isfinite(out.n_est) and out.n_est > 0


def test_wrong_chromosome_yields_nothing():
    kept = _kept([(100, "A", "G")])
    trait = _trait([(100, "A", "G", 4.0, 0.1, 0.3)])
    out = align_trait_to_block(kept, trait, chrom=2)    # trait is on chr1
    assert out.n_matched == 0
    assert out.n_kept == 1
