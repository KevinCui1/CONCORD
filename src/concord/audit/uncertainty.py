"""Resample whole loci or chromosomes to preserve dependence among repeated runs."""

from __future__ import annotations

from typing import Callable

import numpy as np


def cluster_bootstrap_ci(stat_fn: Callable[[np.ndarray], float], cluster_ids, *,
                         n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """Cluster-bootstrap CI for ``stat_fn`` applied to row indices, resampling whole clusters.

    ``stat_fn(row_indices) -> float`` is evaluated on the full data (point estimate) and on ``n_boot``
    cluster-resampled row sets. Returns the point estimate, the percentile CI, the bootstrap SE, and the
    cluster count. Resampling whole clusters (with replacement) is the standard cluster-robust bootstrap
    for repeated/hierarchical observations.
    """
    cluster_ids = np.asarray(cluster_ids)
    _keys, inv = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(_keys)
    idx_by = [np.flatnonzero(inv == k) for k in range(n_clusters)]
    point = float(stat_fn(np.arange(cluster_ids.size)))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        rows = np.concatenate([idx_by[k] for k in pick])
        boots[b] = stat_fn(rows)
    lo, hi = np.nanpercentile(boots, [(1.0 - ci) / 2 * 100, (1.0 + ci) / 2 * 100])
    return {"point": point, "ci95": [float(lo), float(hi)],
            "se": float(np.nanstd(boots, ddof=1)), "n_clusters": int(n_clusters), "n_boot": int(n_boot)}


def weighted_estimands(indicator, locus_ids) -> dict:
    """Compare equal-row and equal-locus means when completion rates vary."""
    indicator = np.asarray(indicator, dtype=float)
    locus_ids = np.asarray(locus_ids)
    mask = ~np.isnan(indicator)
    ind, loc = indicator[mask], locus_ids[mask]
    row_w = float(np.mean(ind)) if ind.size else float("nan")
    keys = np.unique(loc)
    per_locus = np.array([np.mean(ind[loc == k]) for k in keys]) if keys.size else np.array([])
    locus_w = float(np.mean(per_locus)) if per_locus.size else float("nan")
    return {"row_weighted": row_w, "locus_weighted": locus_w, "n_loci": int(keys.size)}


def coverage_ece_uncertainty(oof, covered, sets, y, chrom, ld_id, ece_fn, alphas, *,
                             n_boot: int = 1000, seed: int = 0) -> dict:
    """Assemble the cluster-aware uncertainty block shared by the Trust and Resolve evaluators.

    For each conformal level: row-/locus-weighted coverage + chromosome- and locus-cluster bootstrap
    CIs + LAC set composition; plus chromosome- and locus-cluster CIs for pooled ECE. ``ece_fn(prob, y)``
    is injected so this module stays dependency-light.
    """
    y = np.asarray(y, dtype=int)
    oof = np.asarray(oof, dtype=float)
    block: dict = {"n_boot": n_boot, "coverage": {}, "ece": {}, "set_composition": {},
                   "primary_estimand": "row-weighted pooled procedure-level OOF performance",
                   "sensitivity_estimand": "equal-weighted mean of locus-level performance",
                   "statistical_review_flag": ("chromosome-cluster bootstrap has only the observed "
                                               "~22 chromosome clusters; small-cluster inference "
                                               "requires statistician review"),
                   "note": ("empirical cluster-robust summaries; not a distribution-free coverage "
                            "guarantee. row_weighted = pooled; locus_weighted = mean over loci.")}
    for a in alphas:
        lvl = f"nominal_{int(round((1 - a) * 100))}"
        cov = np.asarray(covered[a], dtype=float)
        block["coverage"][lvl] = {
            **weighted_estimands(cov, ld_id),
            "chrom_cluster_ci": cluster_bootstrap_ci(
                lambda r, c=cov: float(np.nanmean(c[r])), chrom, n_boot=n_boot, seed=seed),
            "locus_cluster_ci": cluster_bootstrap_ci(
                lambda r, c=cov: float(np.nanmean(c[r])), ld_id, n_boot=n_boot, seed=seed),
        }
        block["set_composition"][lvl] = set_composition(sets[a]["c0"], sets[a]["c1"])
    block["ece"] = {
        "point": float(ece_fn(oof, y)),
        "chrom_cluster_ci": cluster_bootstrap_ci(
            lambda r: float(ece_fn(oof[r], y[r])), chrom, n_boot=n_boot, seed=seed),
        "locus_cluster_ci": cluster_bootstrap_ci(
            lambda r: float(ece_fn(oof[r], y[r])), ld_id, n_boot=n_boot, seed=seed),
    }
    return block


def set_composition(contains0, contains1) -> dict:
    """Count empty, singleton and ambiguous label sets separately."""
    c0 = np.asarray(contains0, dtype=bool)
    c1 = np.asarray(contains1, dtype=bool)
    n = c0.size
    if n == 0:
        return {"n": 0}
    empty = (~c0) & (~c1)
    both = c0 & c1
    only_yes = c1 & ~c0
    only_no = c0 & ~c1
    return {"n": int(n),
            "empty_rate": float(empty.mean()),
            "ambiguous_both_rate": float(both.mean()),
            "singleton_yes_rate": float(only_yes.mean()),
            "singleton_no_rate": float(only_no.mean()),
            "mean_set_size": float((c0.astype(int) + c1.astype(int)).mean())}
