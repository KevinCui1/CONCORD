"""Build the stress grid across reference panels and background variance multipliers."""

from __future__ import annotations

import json
from pathlib import Path


from concord.harness.stress import (
    LD_TIER_1000G_EUR, LD_TIER_1000G_MIXED, LD_TIER_IN_SAMPLE, StressSpec,
)

# tau2 multipliers ( factor 2); per-locus tau2 = factor / M.
TAU2_FACTORS = (0.0, 0.5, 2.0, 5.0)
LD_TIERS = (LD_TIER_IN_SAMPLE, LD_TIER_1000G_EUR, LD_TIER_1000G_MIXED)

# Headline generative truth shared by all 12 cells (see module docstring).
HEADLINE_K = 1
HEADLINE_N = 100_000


def _frozen_beta(default: float = 0.02529822128134703) -> float:
    """The M1.4-frozen G1b beta (z=8, N=100k).  Read from beta_selection.json when available."""
    bs = Path("results/studies/M1.4_gate_eval/phase2a/beta_selection.json")
    if bs.exists():
        try:
            return float(json.loads(bs.read_text())["frozen_beta"])
        except Exception:
            pass
    return default


def headline_specs() -> list[StressSpec]:
    """The 12 headline cells = LD tier (3) x tau2 factor (4), in a deterministic order."""
    specs = []
    for tier in LD_TIERS:
        for f in TAU2_FACTORS:
            specs.append(StressSpec(ld_tier=tier, tau2_factor=f))
    return specs


def stress_factor_of(spec: StressSpec) -> dict:
    """Extract the LD tier and background multiplier for a simulation cell."""
    return {"ld_tier": spec.ld_tier, "tau2_factor": spec.tau2_factor}


def headline_beta() -> float:
    return _frozen_beta()


def cell_label(spec: StressSpec) -> str:
    return f"{spec.ld_tier}|tau2x{spec.tau2_factor:g}"
