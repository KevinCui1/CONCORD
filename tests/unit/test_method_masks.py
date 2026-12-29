"""Per-method feature-exclusion mask machinery."""

from __future__ import annotations

import pytest

from concord.features import allowlist as A


def test_features_for_method_is_allowlist_minus_mask():
    for m in ("susie_rss", "susie_inf", "rsparsepro"):
        feats = set(A.features_for_method(m))
        assert feats == set(A.ALLOWLIST) - set(A.PER_METHOD_MASK[m])
        assert feats <= set(A.ALLOWLIST)


def test_generic_tau2_is_never_masked_for_any_method():
    # the S-LDSC τ² estimate is fine-mapper-independent ⇒ permitted for every method
    for m in A.PER_METHOD_MASK:
        assert "tau2_inf_slope" in A.features_for_method(m)


def test_unknown_method_raises():
    with pytest.raises(KeyError):
        A.features_for_method("carma")          # not a Stage-1 method


def test_mask_is_enforced_when_populated(monkeypatch):
    # simulate adding a method-internal feature to susie_inf's mask; it must drop from that branch only
    monkeypatch.setitem(A.PER_METHOD_MASK, "susie_inf", frozenset({"tau2_inf_slope"}))
    assert "tau2_inf_slope" not in A.features_for_method("susie_inf")
    assert "tau2_inf_slope" in A.features_for_method("susie_rss")


def test_model_features_sorted_and_full_allowlist():
    assert A.model_features() == sorted(A.ALLOWLIST)
