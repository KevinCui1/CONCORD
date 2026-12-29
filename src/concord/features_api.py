"""Compute the version-pinned diagnostic features for a :class:`concord.Locus`.

Thin wrapper over the research feature pipeline (``features.diagnostics`` + ``harness.rused``) so the
package computes features *identically* to the simulation trust table the heads were trained on:
canonicalize ``R`` with :func:`harness.rused.build_R_used`, then the R-only block features
(:func:`features.diagnostics.r_only_features`) and the per-replicate z features
(:func:`features.diagnostics.rep_features`, ``maf_sumstats=None`` so the AF-mismatch features stay
degenerate exactly as in training).
"""

from __future__ import annotations


from concord.features.allowlist import ALLOWLIST_VERSION, model_features
from concord.features.diagnostics import r_only_features, rep_features
from concord.harness.rused import build_R_used


def compute_features(locus) -> dict:
    """Return ``{feature_name: value}`` for every model feature, computed from the locus alone.

    All features are computable before any fine-mapper runs; this is
    what makes ``concord-resolve`` a pre-run head. ``top_pip`` and method identity are NOT features and
    are added only by the trust pipeline.
    """
    R_used = build_R_used(locus.R)
    rf = r_only_features(R_used, locus.meta, locus.maf)
    feats = rep_features(locus.z, R_used, locus.maf, float(locus.n), rf, maf_sumstats=None)
    # keep only the version-pinned model features (drops any incidental extras), in a stable dict
    return {name: float(feats[name]) for name in model_features()}


__all__ = ["compute_features", "model_features", "ALLOWLIST_VERSION"]
