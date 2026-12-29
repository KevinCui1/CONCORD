"""Trust-table builder unit tests: top-PIP/outcome extraction and leakage-safe schema."""

from __future__ import annotations

import numpy as np

from concord.methods.base import CredibleSet, FineMapResult
from concord.trust.build_trust_table import TRUST_META, _top_pip_outcome


def _cs(indices, passes):
    return CredibleSet(indices=np.asarray(indices), coverage_level=0.95,
                       purity_min_abs_corr=0.9, passes_native_threshold=passes)


def test_top_pip_outcome_causal_hit():
    # top PIP at index 2, which IS causal, inside a threshold-passing CS → y=1, good_cs=True
    r = FineMapResult(method="susie_rss", pip=np.array([0.1, 0.2, 0.7, 0.0]),
                      credible_sets=[_cs([2, 3], True)])
    top_pip, y, good = _top_pip_outcome(r, causal_idx={2})
    assert top_pip == 0.7 and y == 1 and good is True


def test_top_pip_outcome_causal_miss_and_bad_cs():
    # top PIP at index 0 (not causal); the CS containing it does NOT pass → y=0, good_cs=False
    r = FineMapResult(method="susie_inf", pip=np.array([0.6, 0.1, 0.3]),
                      credible_sets=[_cs([0, 1], False)])
    top_pip, y, good = _top_pip_outcome(r, causal_idx={2})
    assert top_pip == 0.6 and y == 0 and good is False


def test_top_pip_outcome_no_cs_is_not_good():
    r = FineMapResult(method="rsparsepro", pip=np.array([0.4, 0.9, 0.2]), credible_sets=[])
    top_pip, y, good = _top_pip_outcome(r, causal_idx={1})
    assert top_pip == 0.9 and y == 1 and good is False


def test_top_pip_argmax_tie_takes_first():
    r = FineMapResult(method="susie_rss", pip=np.array([0.5, 0.5, 0.1]), credible_sets=[])
    top_pip, y, _ = _top_pip_outcome(r, causal_idx={1})
    # first max is index 0 (not causal) → y=0, deterministic
    assert top_pip == 0.5 and y == 0


def test_trust_meta_excludes_features():
    # the permitted method-derived input lives in metadata, not the feature allowlist
    from concord.features.allowlist import ALLOWLIST
    assert "top_pip" in TRUST_META and "top_pip" not in ALLOWLIST
    assert "y" in TRUST_META and "method" in TRUST_META
