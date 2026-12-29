from __future__ import annotations

import shutil
import subprocess
import importlib.util

import numpy as np
import pytest

from conftest_methods import easy_single_causal
from concord.methods import rsparsepro, susie_inf, susie_rss


def _have_susier() -> bool:
    if shutil.which("Rscript") is None:
        return False
    out = subprocess.run(
        ["Rscript", "--vanilla", "-e", 'cat(requireNamespace("susieR", quietly=TRUE))'],
        capture_output=True, text=True,
    )
    return out.stdout.strip() == "TRUE"


_SKIP_R = pytest.mark.skipif(not _have_susier(), reason="susieR/Rscript not available")


def test_susie_inf_deterministic_and_exposes_tausq():
    z, R, n, _ = easy_single_causal()
    r1 = susie_inf.run(z, R, n)
    r2 = susie_inf.run(z, R, n)
    np.testing.assert_allclose(r1.pip, r2.pip)
    assert "tausq" in r1.extra and "sigmasq" in r1.extra


@pytest.mark.skipif(importlib.util.find_spec("rsparsepro_ld") is None,
                    reason="optional external RSparsePro backend unavailable")
def test_rsparsepro_deterministic_and_exposes_groups():
    z, R, n, _ = easy_single_causal()
    r1 = rsparsepro.run(z, R, n)
    r2 = rsparsepro.run(z, R, n)
    np.testing.assert_allclose(r1.pip, r2.pip)
    assert r1.extra["n_effect_groups"] == len(r1.credible_sets)


@_SKIP_R
def test_susie_rss_deterministic_and_converges():
    z, R, n, _ = easy_single_causal()
    r1 = susie_rss.run(z, R, n)
    r2 = susie_rss.run(z, R, n)
    np.testing.assert_allclose(r1.pip, r2.pip, rtol=0, atol=1e-10)
    assert r1.converged is True
    assert r1.extra["L"] == 10
