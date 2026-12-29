"""Shared fixtures/helpers for the Stage-1 method-wrapper tests (M1.2).

These build small synthetic loci with the M1.1 generative engine so the wrappers can
be exercised structurally WITHOUT real data and WITHOUT evaluating any gate. The
"easy single-causal" locus is intentionally well-powered so a *non-gating* sanity
check (causal is high-PIP) is stable; it asserts nothing about G1a/G1b thresholds.
"""

from __future__ import annotations

import numpy as np

from concord.harness.placement import NEUTRAL
from concord.harness.rss_simulate import precompute_sqrt, simulate_rss
from concord.harness.seeds import derive_seed
from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf

P = 40              # variants per synthetic locus (small for speed)
N = 100_000         # sample size
BASE_SEED = 424242


def make_locus(rng_tag: str, p: int = P):
    """Return (R, maf, sqrt_cov) for a reproducible synthetic locus."""
    rng = np.random.default_rng(derive_seed(BASE_SEED, f"ld:{rng_tag}", 0))
    R = synthetic_ld(p, rng)
    maf = synthetic_maf(p, rng)
    return R, maf, precompute_sqrt(R)


def simulate(R, maf, sqrt_cov, K: int, beta: float, rep: int):
    """Simulate one replicate's z-scores on the given locus."""
    rng = np.random.default_rng(derive_seed(BASE_SEED, f"sim:{K}:{beta}", rep))
    return simulate_rss(
        R=R, maf=maf, N=N, K=K, beta=beta, tau2=0.0, rng=rng,
        regime=NEUTRAL, _sqrt_cov=sqrt_cov,
    )


def easy_single_causal():
    """A well-powered single-causal locus: returns (z, R, n, causal_idx)."""
    R, maf, sqrt_cov = make_locus("easy")
    sim = simulate(R, maf, sqrt_cov, K=1, beta=0.20, rep=0)
    return sim.z, R, N, int(sim.causal_idx[0])


def null_locus():
    """A no-causal (K=0) locus: returns (z, R, n)."""
    R, maf, sqrt_cov = make_locus("null")
    sim = simulate(R, maf, sqrt_cov, K=0, beta=0.0, rep=0)
    return sim.z, R, N
