"""Rebuild the six quantitative displays. Figure 1 is a separate SVG."""

from __future__ import annotations

import argparse
import importlib

REGISTRY: dict[str, str] = {
    "table01": "figures.table01_design",
    "fig02": "figures.fig02_divergence",
    "fig03": "figures.fig03_ladder",
    "table02": "figures.table02_attribution",
    "table03": "figures.table03_head_metrics",
    "fig04": "figures.fig04_calibration",
}

# Build order matters: numbers before pictures, and Table III settles the primary
# K=1 values that Fig. 4 must agree with digit for digit.
ORDER = ["table01", "table02", "table03", "fig02", "fig03", "fig04"]


def build(name: str) -> None:
    module_path = REGISTRY[name]
    mod = importlib.import_module(module_path)
    print(f"  {name}: building via {module_path}")
    mod.main()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("displays", nargs="*", help="display names; default is all, in build order")
    ap.add_argument("--list", action="store_true", help="list known displays and exit")
    args = ap.parse_args()

    if args.list:
        for n in ORDER:
            print(f"{n:10s} {REGISTRY[n]}")
        return 0

    targets = args.displays or ORDER
    unknown = [t for t in targets if t not in REGISTRY]
    if unknown:
        ap.error(f"unknown display(s): {unknown}. Known: {sorted(REGISTRY)}")

    for name in sorted(targets, key=ORDER.index):
        build(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
