from __future__ import annotations

import numpy as np

from workflow.data import build_oos_ld as oo


def test_strand_ambiguous():
    assert oo.is_strand_ambiguous("A", "T")
    assert oo.is_strand_ambiguous("C", "G")
    assert oo.is_strand_ambiguous("g", "c")
    assert not oo.is_strand_ambiguous("A", "G")
    assert not oo.is_strand_ambiguous("C", "T")


def test_parse_gt_dosage_counts_alt_and_missing():
    d = oo.parse_gt_dosage(["0|0", "0|1", "1|1", ".|.", "1/0", "1|1:0.99"])
    assert d[0] == 0 and d[1] == 1 and d[2] == 2
    assert np.isnan(d[3])
    assert d[4] == 1
    assert d[5] == 2          # FORMAT suffix stripped


def test_orient_dosage_match_no_flip():
    # ALT == A1 -> ALT dosage already counts A1
    alt_dos = np.array([0.0, 1.0, 2.0])
    out, ok = oo.orient_dosage(alt_dos, ref="G", alt="A", a1="A", a2="G")
    assert ok and np.array_equal(out, alt_dos)


def test_orient_dosage_match_with_flip():
    # REF == A1 -> must flip to count A1
    alt_dos = np.array([0.0, 1.0, 2.0])
    out, ok = oo.orient_dosage(alt_dos, ref="A", alt="G", a1="A", a2="G")
    assert ok and np.array_equal(out, 2.0 - alt_dos)


def test_orient_dosage_allele_mismatch_rejected():
    out, ok = oo.orient_dosage(np.array([0.0]), ref="C", alt="T", a1="A", a2="G")
    assert not ok and out is None


def test_mean_impute_fills_with_variant_mean():
    D = np.array([[0.0, 2.0, np.nan], [1.0, 1.0, 1.0]])
    out = oo.mean_impute(D)
    assert out[0, 2] == 1.0    # mean of {0,2}
    assert not np.isnan(out).any()


def test_polymorphic_mask():
    D = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
    m = oo.polymorphic_mask(D)
    assert m[0] and not m[1]


def test_orientation_makes_correlation_sign_consistent():
    """Counting the SAME named allele (A1) in two panels keeps the LD sign convention identical.

    Build a 2-variant dosage where panel-2 reports variant-1 with swapped REF/ALT; after
    orient_dosage both panels count A1, so the sign of corr(v0,v1) agrees.
    """
    rng = np.random.default_rng(0)
    g0 = rng.integers(0, 3, size=50).astype(float)
    g1 = (g0 + rng.integers(0, 2, size=50)).clip(0, 2).astype(float)   # positively correlated
    # panel A: both variants ALT==A1 (no flip). panel B: variant1 has swapped alleles (REF==A1).
    a_v0, _ = oo.orient_dosage(g0, ref="G", alt="A", a1="A", a2="G")
    a_v1, _ = oo.orient_dosage(g1, ref="C", alt="T", a1="T", a2="C")
    b_v0, _ = oo.orient_dosage(g0, ref="G", alt="A", a1="A", a2="G")
    b_v1, _ = oo.orient_dosage(2.0 - g1, ref="T", alt="C", a1="T", a2="C")  # swapped report
    Ra = oo.correlation_from_dosage(np.vstack([a_v0, a_v1]))
    Rb = oo.correlation_from_dosage(np.vstack([b_v0, b_v1]))
    assert np.sign(Ra[0, 1]) == np.sign(Rb[0, 1])
    assert np.allclose(Ra, Rb)
