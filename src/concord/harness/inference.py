"""Uncertainty in the null and single-causal checks.

The primary interval resamples whole loci because replicates within a locus
share LD. The pooled Wilson interval and the Bernoulli standard error measure
Monte Carlo precision. The G1b rule also uses the cluster interval's lower bound.
"""

from __future__ import annotations

import numpy as np

DEFAULT_N_BOOT = 1000
DEFAULT_ALPHA = 0.05


def clustered_bootstrap_ci(
    per_locus_values,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 20260604,
    statistic=np.mean,
) -> dict:
    """Locus-clustered bootstrap CI for a metric averaged across loci.

    ``per_locus_values`` is one scalar per locus (e.g. that locus's coverage rate, or its
    confident-FP rate). Resamples loci with replacement ``n_boot`` times, applies ``statistic``
    (default the unweighted mean = the gate estimand) to each resample, and returns the percentile
    interval. A single-locus input degenerates gracefully (lo == hi == point; no crash).
    """
    vals = np.asarray(per_locus_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = vals.size
    if n == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n_loci": 0, "n_boot": int(n_boot), "alpha": float(alpha)}
    point = float(statistic(vals))
    if n == 1:
        return {"point": point, "lo": point, "hi": point,
                "n_loci": 1, "n_boot": int(n_boot), "alpha": float(alpha)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot = np.array([statistic(vals[row]) for row in idx], dtype=float)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {"point": point, "lo": lo, "hi": hi,
            "n_loci": int(n), "n_boot": int(n_boot), "alpha": float(alpha)}


def wilson_ci(k: int, n: int, *, alpha: float = DEFAULT_ALPHA) -> dict:
    """Wilson score interval for a binomial proportion ``k/n`` (pooled secondary interval)."""
    if n <= 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "k": int(k), "n": 0}
    # Two-sided normal quantile for 1 - alpha.
    from statistics import NormalDist
    zc = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    phat = k / n
    denom = 1.0 + zc * zc / n
    center = (phat + zc * zc / (2.0 * n)) / denom
    half = (zc * np.sqrt(phat * (1.0 - phat) / n + zc * zc / (4.0 * n * n))) / denom
    return {"point": float(phat), "lo": float(center - half), "hi": float(center + half),
            "k": int(k), "n": int(n)}


def mc_se_bernoulli(p_hat: float, n: int) -> float:
    """Closed-form Monte-Carlo SE of a Bernoulli rate estimate: sqrt(p(1-p)/n)."""
    if n <= 0:
        return float("nan")
    p = float(p_hat)
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / n))
