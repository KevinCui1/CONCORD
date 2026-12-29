"""Reconstruct the development fit and evaluate the two-cell map on 40 loci."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from concord.audit.frozen_split import development_table
from concord.audit.sealed_final_eval import _role_table
from concord.audit.uncertainty import cluster_bootstrap_ci
from concord.recalibration import _apply
from analysis.saturation.metrics import auroc, brier, ece

TABLE = Path("data/derived/trust_table.parquet")
SPLIT = Path("config/frozen_locus_split.json")
OUT = Path("results/work")
RECORDED = Path("results/saturation/heldout_two_cell_recalibration.json")


def fit_map(dev: pl.DataFrame, split: dict) -> dict:
    roles = {r["ld_id"] for r in split["loci"] if r["role"] != "final"}
    if set(dev["ld_id"]) != roles or dev.height != 280427:
        raise ValueError("expected all 280,427 rows of the 160 development loci")
    methods = {}
    for method in sorted(dev["method"].unique()):
        subset = dev.filter(pl.col("method") == method)
        pip = subset["top_pip"].to_numpy()
        y = subset["y"].to_numpy()
        sat = pip == 1.0
        if not sat.any() or sat.all():
            raise ValueError(f"missing calibration cell for {method}")
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(pip[~sat], y[~sat])
        # All saturated rows have the same x, so isotonic regression gives their mean.
        methods[method] = {
            "saturated": float(y[sat].mean()),
            "unsaturated": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
        }
    return {"split_manifest_sha256": split["manifest_sha256"], "methods": methods}


def apply_map(data, fitted):
    method = data["method"].to_numpy()
    pip = data["top_pip"].to_numpy()
    score = np.empty(len(pip), dtype=float)
    for name in np.unique(method):
        mask = method == name
        score[mask] = _apply(fitted["methods"][name], pip[mask])
    return score


def replay(*, bootstrap=False):
    dev, split = development_table(TABLE, SPLIT)
    fitted = fit_map(dev, split)
    final, _, _ = _role_table(TABLE, SPLIT, {"final"})
    if final.height != 70362 or final["ld_id"].n_unique() != 40:
        raise ValueError("held-out population mismatch")
    calibrated = apply_map(final, fitted)
    pip = final["top_pip"].to_numpy()
    y = final["y"].to_numpy()
    points = {
        f"{name}_{metric.__name__}": metric(s, y)
        for name, s in (("iso", calibrated), ("raw", pip))
        for metric in (auroc, ece, brier)
    }
    result = {"point_estimates": points}
    if bootstrap:
        loci = final["ld_id"].to_numpy().astype(str)
        pooled = {}
        for metric in (auroc, ece):

            def contrast(idx, fn=metric):
                diff = fn(calibrated[idx], y[idx]) - fn(pip[idx], y[idx])
                return diff if fn is auroc else -diff

            key = "auroc_gain_iso_minus_raw" if metric is auroc else "ece_improvement_raw_minus_iso"
            pooled[key] = cluster_bootstrap_ci(contrast, loci, n_boot=1000, seed=0)
            for label, score in (("iso_pip_by_satflag", calibrated), ("raw_top_pip", pip)):
                pooled[f"{label}_{metric.__name__}"] = cluster_bootstrap_ci(
                    lambda idx, fn=metric, s=score: fn(s[idx], y[idx]), loci, n_boot=1000, seed=0
                )
        result["held_out_pooled"] = pooled
    return fitted, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="repeat the 1,000 locus draws")
    args = parser.parse_args()
    fitted, result = replay(bootstrap=args.bootstrap)
    expected = json.loads(RECORDED.read_text())
    for key, value in result["point_estimates"].items():
        np.testing.assert_allclose(value, expected["point_estimates"][key], atol=1e-12, rtol=0)
    for key, stats in result.get("held_out_pooled", {}).items():
        for field, value in stats.items():
            np.testing.assert_allclose(
                value, expected["held_out_pooled"][key][field], atol=1e-12, rtol=0
            )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [("two_cell", fitted), ("heldout", result)]:
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
