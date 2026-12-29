"""Count pilot loci in each of the nine sampling strata."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("results/studies/M1.4_gate_eval/phase2a")


def main() -> int:
    sel = json.loads((ROOT / "selection.json").read_text())["selected"]
    grid = {(i, j): [] for i in range(3) for j in range(3)}
    for d in sel:
        grid[(int(d["ld_tertile"]), int(d["snp_tertile"]))].append(d["prefix"])

    table = {f"ld{i}_snp{j}": len(grid[(i, j)]) for i in range(3) for j in range(3)}
    counts = list(table.values())
    empty = [k for k, v in table.items() if v == 0]
    out_of_range = [k for k, v in table.items() if v not in (1, 2, 3)]
    soft_imbalance = bool(counts and (max(counts) - min(counts) >= 2))

    payload = {
        "n_selected": len(sel),
        "axes": "ld_tertile (LD-density) x snp_tertile (local SNP-density / window span)",
        "occupancy": table,
        "members": {f"ld{i}_snp{j}": grid[(i, j)] for i in range(3) for j in range(3)},
        "empty_cells": empty,
        "occupancy_in_1_2_3": not out_of_range,
        "soft_imbalance_3_vs_1": soft_imbalance,
    }
    (ROOT / "strata_occupancy.json").write_text(json.dumps(payload, indent=2) + "\n")

    print("3x3 occupancy:", table)
    if empty:
        print(f"STOP: empty stratum cell(s): {empty} (representativeness gap)")
        return 2
    if out_of_range:
        print(f"STOP: occupancy outside {{1,2,3}}: {out_of_range}")
        return 2
    if soft_imbalance:
        print("SOFT-FLAG: a cell has 3 while another has 1 (continue; recorded).")
    print("STRATA OK: no empty cell; occupancy in {1,2,3}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
