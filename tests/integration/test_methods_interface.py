from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest

from conftest_methods import easy_single_causal, null_locus
from concord.methods import rsparsepro, susie_inf, susie_rss
from concord.methods.base import STATUS_OK

# SuSiE-RSS is bridged to R; skip its parametrisation only if R/susieR is absent.
_HAVE_RSCRIPT = shutil.which("Rscript") is not None


def _have_susier() -> bool:
    if not _HAVE_RSCRIPT:
        return False
    import subprocess

    out = subprocess.run(
        ["Rscript", "--vanilla", "-e", 'cat(requireNamespace("susieR", quietly=TRUE))'],
        capture_output=True, text=True,
    )
    return out.stdout.strip() == "TRUE"


_SKIP_R = pytest.mark.skipif(
    not _have_susier(), reason="susieR/Rscript not available"
)

WRAPPERS = [
    pytest.param(susie_inf, id="susie_inf"),
    pytest.param(rsparsepro, marks=pytest.mark.skipif(
        importlib.util.find_spec("rsparsepro_ld") is None,
        reason="optional external RSparsePro backend unavailable"), id="rsparsepro"),
    pytest.param(susie_rss, marks=_SKIP_R, id="susie_rss"),
]


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_contract_on_easy_locus(wrapper):
    z, R, n, causal = easy_single_causal()
    p = z.shape[0]
    res = wrapper.run(z, R, n)

    # PIP vector shape + range.
    assert res.pip.shape == (p,)
    assert np.all(res.pip >= -1e-9) and np.all(res.pip <= 1 + 1e-9)
    assert np.all(np.isfinite(res.pip))

    # Credible sets are well-formed and in range.
    for cs in res.credible_sets:
        idx = np.asarray(cs.indices)
        if idx.size:
            assert idx.min() >= 0 and idx.max() < p
        assert 0.0 <= cs.purity_min_abs_corr <= 1.0 + 1e-9
        assert cs.coverage_level == pytest.approx(0.95)

    assert res.status == STATUS_OK
    assert res.runtime_s >= 0.0
    assert res.method == wrapper.METHOD


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_runs_on_null_locus(wrapper):
    z, R, n = null_locus()
    p = z.shape[0]
    res = wrapper.run(z, R, n)
    assert res.pip.shape == (p,)
    assert np.all(res.pip >= -1e-9) and np.all(res.pip <= 1 + 1e-9)


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_non_gating_sanity_causal_signal(wrapper):
    """Non-gating sanity: on a well-powered single-causal locus the planted causal
    variant should carry meaningful PIP. Generous tolerance; NOT a gate check."""
    z, R, n, causal = easy_single_causal()
    res = wrapper.run(z, R, n)
    # Causal is among the top-5 by PIP (loose; purely a smoke signal).
    top5 = set(np.argsort(res.pip)[::-1][:5].tolist())
    assert causal in top5, (
        f"{wrapper.METHOD}: causal {causal} not in top-5 PIP {sorted(top5)} "
        f"(non-gating sanity smoke check)"
    )
