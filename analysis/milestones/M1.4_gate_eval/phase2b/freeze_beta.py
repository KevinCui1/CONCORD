"""Record the selected z = 8 effect size alongside the original pilot decision."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("results/studies/M1.4_gate_eval")
BETA_SELECTION = ROOT / "phase2a" / "beta_selection.json"
EFFECT_SCAN = ROOT / "phase2b" / "effect_scan.json"
COVERAGE_DIAG = ROOT / "phase2b" / "coverage_diag.json"
N = 100_000
LADDER = [6.0, 8.0, 11.0, 14.0]
EMIT_TARGET = 0.90


def main() -> int:
    bs = json.loads(BETA_SELECTION.read_text())
    es = json.loads(EFFECT_SCAN.read_text())

    chosen = es.get("chosen_z_proxy")
    if chosen is None:
        raise SystemExit("STOP: effect_scan.json has no chosen_z_proxy. Run effect_scan first")
    chosen = float(chosen)
    if chosen not in LADDER:
        raise SystemExit(f"STOP: chosen z={chosen} not on the configured ladder {LADDER}")

    # Re-derive the choice from the scan table (smallest z with SuSiE-family emit >= target), so the
    # Re-derive the value from the recorded scan rather than accepting an injected number.
    table = es["table"]
    redecided = None
    for z in sorted(LADDER):
        row = table.get(str(z))
        if row and row["susie_inf"]["emit"] >= EMIT_TARGET:
            redecided = z
            break
    if redecided != chosen:
        raise SystemExit(f"STOP: re-derived z={redecided} != effect_scan chosen_z={chosen}")

    frozen_beta = chosen / math.sqrt(N)
    row = table[str(chosen)]

    bs["status"] = "done"
    bs["frozen_z"] = chosen
    bs["frozen_beta"] = frozen_beta
    bs["resolution"] = {
        "methodological_change_ref": "G1b operating-point change (expected causal z 5 -> 8)",
        "ladder": LADDER,
        "selection_criterion": "smallest z with SuSiE-family CS-emission >= 0.90 (effect_scan.json)",
        "chosen_z": chosen,
        "frozen_beta": frozen_beta,
        "scan_row_at_chosen_z": row,
        "diagnostic_status": (
            "SPENT, not blind: a coverage diagnostic (coverage_diag.json) was run before this "
            "selection; and CS-emission is the dominant lever on the UNCONDITIONAL coverage gate "
            "metric (uncond ~= emit x cond_cov), so this is not a coverage-blind choice. z=8 is "
            "justified on its merits as a well-powered calibration anchor where emission ~ 1 makes "
            "unconditional and conditional coverage coincide (~0.967, unsaturated)."),
        "sequence_disclosed": (
            "z=5.0 initial operating point (power-at-PIP>=0.9 band [0.35,0.90]) -> band structurally "
            "unachievable (LD-limited PIP resolution; z=5.5 power <= z=5.0) -> coverage diagnostic "
            "(cond cov 0.91-0.95 calibrated, but 16-39% abstention) -> effect_scan ladder {6,8,11,14}"
            " by CS-emission >= 0.90 -> z=8."),
        "certification_scope": (
            "G1b at z=8 certifies harness calibration ONLY at a STRONG signal (chi2=64) on the "
            "in-sample matched anchor and on ~3k-SNP sub-block windows. Calibration at moderate "
            "power and the abstention behavior are NOT certified here; they are M2 observables."),
    }
    BETA_SELECTION.write_text(json.dumps(bs, indent=2) + "\n")
    print(f"FROZEN z={chosen} beta={frozen_beta:.6f}; beta_selection.json status=done "
          f"(history preserved; resolution recorded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
