"""Leakage-control: the feature allowlist + computable-before-fine-mapping rule."""

from __future__ import annotations

import inspect

import numpy as np

from concord.features import allowlist as A
from concord.features import diagnostics as D


def test_no_leaky_substrings_in_allowlist():
    A.assert_no_leaky_names()                      # raises if any feature name looks post-fine-mapping


def test_allowlist_and_metadata_are_disjoint():
    assert not (set(A.ALLOWLIST) & set(A.METADATA_COLUMNS))


def test_stress_regime_labels_are_not_features():
    # ld_tier / tau2_factor are the latent regime, must NOT be model features (no real-data analogue)
    for leak in ("ld_tier", "tau2_factor"):
        assert leak not in A.ALLOWLIST
        assert leak in A.METADATA_COLUMNS


def test_diagnostics_accept_no_finemapper_output():
    # structural guarantee: no feature function takes a FineMapResult / pip / cs / posterior argument
    for fn in (D.r_only_features, D.rep_features):
        params = set(inspect.signature(fn).parameters)
        for forbidden in ("result", "pip", "cs", "credible_sets", "posterior", "elbo", "fmr"):
            assert forbidden not in params, f"{fn.__name__} exposes leaky param {forbidden!r}"


def test_emitted_features_are_subset_of_allowlist():
    rng = np.random.default_rng(0)
    p = 30
    A_ = rng.standard_normal((p, p))
    R = np.corrcoef(A_)                            # a valid correlation matrix
    z = rng.standard_normal(p) * 2
    maf = rng.uniform(0.01, 0.5, p)
    meta = {"bp_start": 1_000_000, "bp_end": 4_000_000, "chrom": 1}
    rf = D.r_only_features(R, meta, maf)
    feats = D.rep_features(z, R, maf, 100_000.0, rf)
    assert set(feats).issubset(set(A.ALLOWLIST)), set(feats) - set(A.ALLOWLIST)
    # and every allowlisted feature is actually produced (no silent gaps)
    assert set(A.ALLOWLIST).issubset(set(feats)), set(A.ALLOWLIST) - set(feats)
