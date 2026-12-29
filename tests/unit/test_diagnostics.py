"""Correctness of the diagnostic features on synthetic inputs."""

from __future__ import annotations

import numpy as np

from concord.features import diagnostics as D

META = {"bp_start": 1_000_000, "bp_end": 4_000_000, "chrom": 7}


def _identity_case(p=40, seed=0):
    rng = np.random.default_rng(seed)
    R = np.eye(p)
    z = rng.standard_normal(p)
    maf = rng.uniform(0.01, 0.5, p)
    return R, z, maf


def test_lead_and_gap_match_definition():
    R, z, maf = _identity_case()
    z[5] = 9.0; z[6] = -4.0                         # plant a clear lead and runner-up
    rf = D.r_only_features(R, META, maf)
    f = D.rep_features(z, R, maf, 1e5, rf)
    absz = np.sort(np.abs(z))[::-1]
    assert np.isclose(f["lead_z"], absz[0])
    assert np.isclose(f["second_z"], absz[1])
    assert np.isclose(f["z_gap"], absz[0] - absz[1])
    assert f["n_gws"] >= 1                          # |z|=9 exceeds the GW threshold


def test_dentist_flags_ld_inconsistent_variant():
    # AR(1) LD; make a variant in high LD with the lead carry a z that contradicts the LD prediction.
    p = 60
    idx = np.arange(p)
    R = 0.9 ** np.abs(idx[:, None] - idx[None, :])
    z = np.zeros(p)
    lead = 10
    z[lead] = 10.0
    z[lead + 1] = -8.0                              # neighbor r≈0.9 but opposite sign ⇒ big DENTIST resid
    maf = np.full(p, 0.3)
    rf = D.r_only_features(R, META, maf)
    f = D.rep_features(z, R, maf, 1e5, rf)
    assert f["r_dentist_s_max"] > 5.0
    assert f["n_dentist_outliers"] >= 1
    assert 0.0 <= f["frac_dentist_outliers"] <= 1.0


def test_af_mismatch_zero_without_sumstats_maf_and_positive_with():
    R, z, maf = _identity_case()
    rf = D.r_only_features(R, META, maf)
    f0 = D.rep_features(z, R, maf, 1e5, rf)
    assert f0["af_mismatch_max"] == 0.0 and f0["af_mismatch_ks"] == 0.0      # degenerate path
    shifted = np.clip(maf + 0.1, 1e-4, 0.5)
    f1 = D.rep_features(z, R, maf, 1e5, rf, maf_sumstats=shifted)
    assert f1["af_mismatch_max"] > 0.0


def test_block_features_and_ldscore_identity():
    R, z, maf = _identity_case(p=50)
    rf = D.r_only_features(R, META, maf)
    f = D.rep_features(z, R, maf, 1e5, rf)
    assert f["n_variants"] == 50
    assert np.isclose(f["ld_4th_moment"], 0.0)     # identity ⇒ no off-diagonal LD
    assert np.isclose(f["ldscore_mean"], 1.0)      # identity ⇒ each LD-score is exactly 1
    assert np.isclose(f["locus_span_bp"], 3_000_000.0)


def test_lambda_gc_and_neglog10p_reasonable():
    R, z, maf = _identity_case(p=200, seed=3)
    rf = D.r_only_features(R, META, maf)
    f = D.rep_features(z, R, maf, 1e5, rf)
    assert 0.3 < f["lambda_gc_local"] < 3.0        # ~1 under the null
    # -log10 p of |z|=8 ≈ 15.0 (sanity on the robust large-z path)
    z2 = z.copy(); z2[0] = 8.0
    f2 = D.rep_features(z2, R, maf, 1e5, rf)
    assert 14.0 < f2["lead_neglog10p"] < 16.5
