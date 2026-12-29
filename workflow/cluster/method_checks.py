"""Outcome-blind method-interface checks used before a scientific campaign."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from concord.methods.base import FineMapResult


def result_signature(result: FineMapResult) -> dict[str, Any]:
    """Return a runtime-free, comparison-ready method result."""
    return {
        "method": result.method, "status": result.status, "converged": bool(result.converged),
        "pip": np.asarray(result.pip, dtype=np.float64),
        "top_variant": int(np.argmax(result.pip)) if len(result.pip) else None,
        "credible_sets": tuple(tuple(int(i) for i in cs.indices) for cs in result.credible_sets),
    }


def assert_af_equivalence(
    methods: Mapping[str, Any], z: np.ndarray, R: np.ndarray, n: float,
    maf_a: np.ndarray, maf_b: np.ndarray,
) -> dict[str, Any]:
    """Require exact non-runtime outputs when only the ignored MAF argument changes."""
    report: dict[str, Any] = {}
    for name, method in methods.items():
        left = result_signature(method.run(z, R, n=n, maf=maf_a))
        right = result_signature(method.run(z, R, n=n, maf=maf_b))
        same = (
            left["status"] == right["status"] and left["converged"] == right["converged"]
            and np.array_equal(left["pip"], right["pip"], equal_nan=True)
            and left["top_variant"] == right["top_variant"]
            and left["credible_sets"] == right["credible_sets"]
        )
        if not same:
            raise AssertionError(f"{name} changed when only the ignored MAF argument changed")
        report[name] = {"exact_non_runtime_match": True}
    return report


def compare_susie_versions(left: FineMapResult, right: FineMapResult) -> dict[str, Any]:
    """Descriptive 0.16.3/0.16.5 bridge comparison; deliberately has no pass threshold."""
    a, b = result_signature(left), result_signature(right)
    if a["pip"].shape != b["pip"].shape:
        raise ValueError("SuSiE bridge results have different PIP shapes")
    delta = np.abs(a["pip"] - b["pip"])
    return {
        "status": {"left": a["status"], "right": b["status"]},
        "converged": {"left": a["converged"], "right": b["converged"]},
        "max_abs_pip_delta": float(np.max(delta)) if delta.size else 0.0,
        "median_abs_pip_delta": float(np.median(delta)) if delta.size else 0.0,
        "rank_order_identical": bool(np.array_equal(np.argsort(-a["pip"]), np.argsort(-b["pip"]))),
        "top_variant": {"left": a["top_variant"], "right": b["top_variant"]},
        "credible_sets": {"left": a["credible_sets"], "right": b["credible_sets"]},
        "equivalence_claimed": False,
    }
