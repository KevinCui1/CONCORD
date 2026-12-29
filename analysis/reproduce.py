"""Check the core paper results from the compact, committed data. No downloads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from polars import col, read_parquet
from polars.testing import assert_frame_equal

from analysis.saturation import heldout, ladder, summary
from analysis.saturation.metrics import auroc, chromosome_folds, ece, oof_isotonic_per_method
from concord.audit.frozen_split import development_table
from concord.audit.sealed_final_eval import evaluate

RESULTS = Path("results/saturation")
STUDIES = Path("results/studies")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_development():
    dev, _ = development_table(heldout.TABLE, heldout.SPLIT)
    diagnostics = read_parquet(summary.DIAGNOSTICS).filter(col("status") == "ok")
    # Compare both the labels and the input scores before reducing either table.
    keys = ["ld_id", "ld_tier", "tau2_factor", "rep", "method"]
    columns = keys + ["top_pip", "y"]
    assert_frame_equal(
        dev.select(columns).sort(keys),
        diagnostics.select(columns).sort(keys),
        check_dtypes=False,
        check_exact=True,
    )
    folds = chromosome_folds(dev["chrom"].to_numpy())
    pip, y = dev["top_pip"].to_numpy(), dev["y"].to_numpy()
    cells = np.char.add(dev["method"].to_numpy().astype(str), np.where(pip == 1, "|sat", "|unsat"))
    predicted = oof_isotonic_per_method(pip, y, cells, folds)
    recorded = read(RESULTS / "saturation_flag_baselines.json")["ladder"]
    for name, s in [("raw_top_pip", pip), ("iso_pip_by_satflag", predicted)]:
        for metric in (auroc, ece):
            # Cross-fitted isotonic AUROC differed by 1.46e-8 between Linux and macOS.
            atol = 5e-8 if s is predicted and metric is auroc else 1e-12
            np.testing.assert_allclose(
                metric(s, y), recorded[name][metric.__name__], atol=atol, rtol=0
            )
        print(f"Development  {name:20}  AUROC {auroc(s, y):.4f}  ECE {ece(s, y):.4f}")
    return predicted


def check_heldout():
    fitted, scores = heldout.replay()
    packaged = read(Path("src/concord/artifacts/two_cell.json"))
    if packaged["split_manifest_sha256"] != fitted["split_manifest_sha256"]:
        raise ValueError("two-cell map split mismatch")
    for method, cells in fitted["methods"].items():
        ref = packaged["methods"][method]
        np.testing.assert_allclose(cells["saturated"], ref["saturated"], rtol=0, atol=1e-12)
        for axis in ("x", "y"):
            np.testing.assert_allclose(
                cells["unsaturated"][axis], ref["unsaturated"][axis], rtol=0, atol=1e-12
            )
    expected = read(heldout.RECORDED)["point_estimates"]
    for key, value in scores["point_estimates"].items():
        np.testing.assert_allclose(value, expected[key], atol=1e-12, rtol=0)
    for label in ("raw", "iso"):
        row = scores["point_estimates"]
        print(
            f"Held out     {label:20}  AUROC {row[label + '_auroc']:.4f}  ECE {row[label + '_ece']:.4f}"
        )
    actual = evaluate(verify_only=False)
    reference = read(STUDIES / "M4.1_sealed_final_eval/sealed_final_results.json")
    for name in ("trust", "resolve"):
        row = actual[name]
        for key in (
            "n_rows" if name == "trust" else "n_instances",
            "n_loci",
            "auroc_" + name,
            "ece_" + name,
        ):
            np.testing.assert_allclose(row[key], reference[name][key], atol=1e-10, rtol=0)
        for level, expected_coverage in reference[name]["conformal_coverage"].items():
            np.testing.assert_allclose(
                row["conformal_coverage"][level], expected_coverage, atol=1e-10, rtol=0
            )
        print(
            f"Held out     {name:20}  AUROC {row['auroc_' + name]:.4f}  ECE {row['ece_' + name]:.4f}"
        )


def main():
    check_development()
    check_heldout()
    ladder.main()
    if read(ladder.DST) != read(RESULTS / "confidence_ladder.json"):
        raise ValueError("Figure 3 bin mismatch")
    if summary.summarize() != read(RESULTS / "summary.json"):
        raise ValueError("method-specific summary mismatch")
    print(
        "Verified development diagnostics, the two-cell correction, held-out scores and Pan-UKBB counts."
    )


if __name__ == "__main__":
    main()
