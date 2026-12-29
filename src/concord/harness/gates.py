"""Validity checks for null and single-causal simulations.

A null replicate counts as a confident false positive if a reported credible
set clears the method's own threshold or any variant reaches PIP 0.5.
For a single causal variant, coverage means membership in the union of
reported 95% credible sets. The gate configuration specifies the thresholds
for the metrics averaged over loci.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path

import numpy as np

from concord.methods.base import FineMapResult

PIP_CONFIDENT_LEVEL = 0.5     # G1a "any variant with PIP >= 0.5"
CS_COVERAGE_LEVEL = 0.95      # the gate-relevant 95% credible set
_LEVEL_ATOL = 1e-3

GATE_CONFIG_PATH = Path("results/studies/M1.0_scaffold/gate_config.yaml")


def load_gate_config(path: str | Path = GATE_CONFIG_PATH) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _first_float(rule: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+", str(rule))
    if not m:
        raise ValueError(f"no numeric threshold in rule {rule!r}")
    return float(m.group(0))


def g1a_thresholds(cfg: dict | None = None) -> dict:
    """Return the frozen G1a pass/fail bars parsed from gate_config (verbatim source)."""
    cfg = cfg or load_gate_config()
    c = cfg["gates"]["G1a"]["criteria"]
    return {
        "confident_fp_max": _first_float(c["confident_false_positive_rate"]["rule"]),  # 0.05
        "mean_pip_max": _first_float(c["mean_pip"]["rule"]),                            # 0.02
        # pip_inflation rule is "~ 0" (no bar number); recorded as the definitional ~0 target.
    }


def g1b_thresholds(cfg: dict | None = None) -> dict:
    cfg = cfg or load_gate_config()
    c = cfg["gates"]["G1b"]["criteria"]
    return {
        "coverage_hard_floor": _first_float(c["coverage_hard_floor"]["rule"]),          # 0.93
        "coverage_conservative_flag": _first_float(c["coverage_conservative_flag"]["rule"]),  # 0.97
    }


def is_confident_fp(result: FineMapResult, pip_level: float = PIP_CONFIDENT_LEVEL) -> bool:
    """G1a confident-false-positive flag for one replicate."""
    if any(cs.passes_native_threshold for cs in result.credible_sets):
        return True
    pip = np.asarray(result.pip, dtype=float)
    return bool(pip.size and np.any(pip >= pip_level))


def frac_pip_ge(result: FineMapResult, level: float = PIP_CONFIDENT_LEVEL) -> float:
    pip = np.asarray(result.pip, dtype=float)
    return float(np.mean(pip >= level)) if pip.size else 0.0


def mean_pip(result: FineMapResult) -> float:
    pip = np.asarray(result.pip, dtype=float)
    return float(np.mean(pip)) if pip.size else 0.0


def _cs_at_level(result: FineMapResult, level: float = CS_COVERAGE_LEVEL):
    return [cs for cs in result.credible_sets if abs(cs.coverage_level - level) <= _LEVEL_ATOL]


def cs_union_indices(result: FineMapResult, level: float = CS_COVERAGE_LEVEL) -> set[int]:
    """Union of variant indices over the method's level-``level`` credible sets."""
    out: set[int] = set()
    for cs in _cs_at_level(result, level):
        out.update(int(i) for i in np.asarray(cs.indices, dtype=int))
    return out


def causal_covered(result: FineMapResult, causal_idx, level: float = CS_COVERAGE_LEVEL) -> bool:
    """True iff every causal index lies in the union of the level-``level`` credible sets."""
    union = cs_union_indices(result, level)
    return all(int(c) in union for c in np.atleast_1d(causal_idx))


def covering_cs_size(result: FineMapResult, causal_idx, level: float = CS_COVERAGE_LEVEL):
    """Size of the smallest level-``level`` CS containing all causals; None if not covered."""
    causals = [int(c) for c in np.atleast_1d(causal_idx)]
    sizes = []
    for cs in _cs_at_level(result, level):
        members = set(int(i) for i in np.asarray(cs.indices, dtype=int))
        if all(c in members for c in causals):
            sizes.append(len(members))
    return min(sizes) if sizes else None


def max_cs_size(result: FineMapResult, level: float = CS_COVERAGE_LEVEL) -> int:
    sizes = [len(np.asarray(cs.indices)) for cs in _cs_at_level(result, level)]
    return max(sizes) if sizes else 0


def g1a_locus_stats(results: list[FineMapResult]) -> dict:
    """Per-locus G1a statistics over that locus's replicate results (one method)."""
    n = len(results)
    if n == 0:
        return {"n_reps": 0, "confident_fp_rate": float("nan"),
                "frac_pip_ge_0_5": float("nan"), "mean_pip": float("nan")}
    return {
        "n_reps": n,
        "confident_fp_rate": float(np.mean([is_confident_fp(r) for r in results])),
        "frac_pip_ge_0_5": float(np.mean([frac_pip_ge(r) for r in results])),
        "mean_pip": float(np.mean([mean_pip(r) for r in results])),
    }


def g1a_method_stats(locus_stats: list[dict]) -> dict:
    """Average per-locus G1a statistics across loci (the gate's 'averaged across loci')."""
    keys = ["confident_fp_rate", "frac_pip_ge_0_5", "mean_pip"]
    return {k: float(np.mean([ls[k] for ls in locus_stats])) for k in keys} | {
        "n_loci": len(locus_stats)}


def emitted_cs(result: FineMapResult, level: float = CS_COVERAGE_LEVEL) -> bool:
    """True iff the method reported >=1 credible set at the ``level`` coverage level."""
    return len(_cs_at_level(result, level)) >= 1


def g1b_locus_stats(results: list[FineMapResult], causal_idx_per_rep: list,
                    n_variants: int | None = None) -> dict:
    """Per-locus G1b statistics.

    Reports three distinct, non-conflated quantities (M1.4 audit M2):
      - ``coverage`` = UNCONDITIONAL 95%-CS coverage (causal in the union of the 95% CSs; a rep that
        emits NO 95% CS counts as a miss). This is the config-frozen G1b gate metric.
      - ``emission_rate`` = fraction of reps emitting >=1 95% CS (a POWER quantity, not calibration).
      - ``conditional_coverage`` = coverage among the EMITTING reps only (the literature-standard
        per-emitted-CS calibration quantity; power-invariant). NaN if the method never emits here.
    At a well-powered effect (emission ~ 1) unconditional and conditional coverage coincide.
    """
    n = len(results)
    if n == 0:
        return {"n_reps": 0, "coverage": float("nan"), "median_cs_size": float("nan"),
                "emission_rate": float("nan"), "conditional_coverage": float("nan"),
                "mean_max_cs_frac": float("nan")}
    covered = [causal_covered(r, c) for r, c in zip(results, causal_idx_per_rep)]
    emitted = [emitted_cs(r) for r in results]
    cond = [cov for cov, em in zip(covered, emitted) if em]
    sizes = [s for r, c in zip(results, causal_idx_per_rep)
             if (s := covering_cs_size(r, c)) is not None]
    max_frac = float("nan")
    if n_variants:
        max_frac = float(np.mean([max_cs_size(r) / n_variants for r in results]))
    return {
        "n_reps": n,
        "coverage": float(np.mean(covered)),                          # UNCONDITIONAL (gate metric)
        "emission_rate": float(np.mean(emitted)),                     # power
        "conditional_coverage": float(np.mean(cond)) if cond else float("nan"),  # calibration
        "median_cs_size": float(statistics.median(sizes)) if sizes else float("nan"),
        "mean_max_cs_frac": max_frac,   # harness-error signature: ~1.0 ⇒ CS ≈ all variants
    }


def g1b_method_stats(locus_stats: list[dict]) -> dict:
    """Coverage averaged across loci + pooled resolution; per-locus coverages retained."""
    cov = [ls["coverage"] for ls in locus_stats]
    med = [ls["median_cs_size"] for ls in locus_stats if not np.isnan(ls["median_cs_size"])]
    return {
        "coverage": float(np.mean(cov)),
        "per_locus_coverage": cov,                    # for the locus-clustered bootstrap
        "median_cs_size": float(np.median(med)) if med else float("nan"),
        "n_loci": len(locus_stats),
    }
