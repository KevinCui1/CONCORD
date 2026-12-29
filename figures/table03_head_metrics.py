"""Assemble the four development and three held-out rows of Table III."""

from __future__ import annotations

from figures._provenance import Display

G4 = "results/studies/M4.0_trust_score/g4_results.json"
SEALED = "results/studies/M4.1_sealed_final_eval/sealed_final_results.json"
LADDER = "results/saturation/saturation_flag_baselines.json"

COLUMNS = [
    "row_id",
    "score",
    "evidence_kind",
    "population",
    "unit",
    "n",
    "n_loci",
    "base_rate",
    "ece",
    "auroc",
    "coverage_80",
    "coverage_80_ci_lo",
    "coverage_80_ci_hi",
    "coverage_90",
    "coverage_95",
    "empty_rate_80",
    "contrast_vs",
    "contrast_point",
    "contrast_ci95_lo",
    "contrast_ci95_hi",
]

# NOT APPLICABLE -- the row has no such quantity. A score that emits a bare
# ranking emits no label set, so it has no coverage and no empty-set rate; two
# rows carry bootstrapped contrasts.
NOT_APPLICABLE = ""

DEV_KIND = "development procedure (OOF)"
ARTIFACT_KIND = "one-shot exact artifact"
UNIT = "method row"

NO_LABEL_SET = {
    "coverage_80": NOT_APPLICABLE,
    "coverage_80_ci_lo": NOT_APPLICABLE,
    "coverage_80_ci_hi": NOT_APPLICABLE,
    "coverage_90": NOT_APPLICABLE,
    "coverage_95": NOT_APPLICABLE,
    "empty_rate_80": NOT_APPLICABLE,
}
NO_CONTRAST = {
    "contrast_vs": NOT_APPLICABLE,
    "contrast_point": NOT_APPLICABLE,
    "contrast_ci95_lo": NOT_APPLICABLE,
    "contrast_ci95_hi": NOT_APPLICABLE,
}

NAME_RAW = "raw top PIP (uncorrected)"
NAME_TWO_CELL = "two-cell saturation-aware recalibration of PIP"
NAME_BEST_TRIVIAL = (
    "logistic regression (z-gap, saturation flag, "
    "total inclusion mass, top PIP)"
)
NAME_TRUST = "concord-trust"


def main() -> None:
    d = Display(
        name="table03",
        script="figures/table03_head_metrics.py",
        description=(
            "Table III -- K=1 calibration, discrimination, empirical label-set "
            "coverage and empty-set rate for concord-trust, with the "
            "saturation-aware and best-trivial baselines printed beside it; "
            "out-of-fold development results and fixed fits on held-out loci."
        ),
    )

    g4 = d.artifact(G4)
    sealed = d.artifact(SEALED)
    ladder = d.artifact(LADDER)

    dev_population = g4.get("evidence_scope.population")
    assert dev_population == "frozen 160-locus development set", dev_population
    assert g4.get("evidence_scope.kind") == "procedure_level_oof"
    assert not g4.get("evidence_scope.sealed_final_loci_used")

    assert sealed.get("evaluation_kind") == "exact_frozen_artifact_no_refit"
    assert sealed.get("scope.mode") == "SEALED_FINAL_ONE_SHOT"
    n_final_loci = sealed.get("scope.n_final_loci")
    artifact_population = f"{n_final_loci} held-out final loci"

    # Compare baselines and learned scores on the same runs.
    ladder_population = ladder.get("scope.population")
    assert ladder_population == "frozen 160-locus development partition", (
        ladder_population
    )
    dev_n = g4.get("data.n_rows")
    dev_base_rate = g4.get("data.base_rate")
    assert ladder.get("scope.n_rows") == dev_n
    assert ladder.get("scope.base_rate") == dev_base_rate
    ladder.get("scope.saturation_definition")
    ladder.get("scope.folds")

    # The two implementations sum ECE in a different order.
    raw_auroc = g4.get("baselines.raw_pip.auroc")
    raw_ece = g4.get("baselines.raw_pip.ece")
    trust_auroc = g4.get("concord_trust.auroc")
    trust_ece = g4.get("concord_trust.ece")
    assert ladder.get("ladder.raw_top_pip.auroc") == raw_auroc
    assert ladder.get("ladder.raw_top_pip.ece") == raw_ece
    assert ladder.get("ladder.concord_trust_oof.auroc") == trust_auroc
    ladder_trust_ece = ladder.get("ladder.concord_trust_oof.ece")
    ece_reconciliation_gap = abs(ladder_trust_ece - trust_ece)
    assert ece_reconciliation_gap < 1e-15, ece_reconciliation_gap

    # Use the 160 locus clusters for the primary comparison.
    assert g4.get("uncertainty.coverage.nominal_80.locus_cluster_ci.n_clusters") == 160

    contrast = "locus_clustered_contrasts.unrestricted.trust_minus_best_flag_baseline"
    assert ladder.get(f"{contrast}.n_clusters") == 160
    contrast_n_loci = ladder.get(f"{contrast}.n_clusters")
    ladder.get(f"{contrast}.n_boot")

    raw_pip_dev = {
        "row_id": "raw_pip_dev",
        "score": NAME_RAW,
        "evidence_kind": DEV_KIND,
        "population": dev_population,
        "unit": UNIT,
        "n": dev_n,
        "n_loci": g4.get("uncertainty.coverage.nominal_80.n_loci"),
        "base_rate": dev_base_rate,
        "ece": raw_ece,
        "auroc": raw_auroc,
        **NO_LABEL_SET,
        **NO_CONTRAST,
    }

    two_cell_dev = {
        "row_id": "two_cell_dev",
        "score": NAME_TWO_CELL,
        "evidence_kind": DEV_KIND,
        "population": ladder_population,
        "unit": UNIT,
        "n": ladder.get("scope.n_rows"),
        "n_loci": contrast_n_loci,
        "base_rate": ladder.get("scope.base_rate"),
        "ece": ladder.get("ladder.iso_pip_by_satflag.ece"),
        "auroc": ladder.get("ladder.iso_pip_by_satflag.auroc"),
        **NO_LABEL_SET,
        **NO_CONTRAST,
    }

    best_trivial_key = ladder.get("scope.best_flag_baseline")
    assert best_trivial_key == "logit_zgap_satflag_pipsum_pip", best_trivial_key
    best_trivial_dev = {
        "row_id": "best_trivial_dev",
        "score": NAME_BEST_TRIVIAL,
        "evidence_kind": DEV_KIND,
        "population": ladder_population,
        "unit": UNIT,
        "n": ladder.get("scope.n_rows"),
        "n_loci": contrast_n_loci,
        "base_rate": ladder.get("scope.base_rate"),
        "ece": ladder.get(f"ladder.{best_trivial_key}.ece"),
        "auroc": ladder.get(f"ladder.{best_trivial_key}.auroc"),
        **NO_LABEL_SET,
        **NO_CONTRAST,
    }

    # Contrast against the highest-AUROC baseline on the development folds.
    trust_dev = {
        "row_id": "trust_dev",
        "score": NAME_TRUST,
        "evidence_kind": DEV_KIND,
        "population": dev_population,
        "unit": UNIT,
        "n": dev_n,
        "n_loci": g4.get("uncertainty.coverage.nominal_80.n_loci"),
        "base_rate": dev_base_rate,
        "ece": trust_ece,
        "auroc": trust_auroc,
        "coverage_80": g4.get(
            "uncertainty.coverage.nominal_80.locus_cluster_ci.point"
        ),
        "coverage_80_ci_lo": g4.get(
            "uncertainty.coverage.nominal_80.locus_cluster_ci.ci95.0"
        ),
        "coverage_80_ci_hi": g4.get(
            "uncertainty.coverage.nominal_80.locus_cluster_ci.ci95.1"
        ),
        "coverage_90": g4.get(
            "uncertainty.coverage.nominal_90.locus_cluster_ci.point"
        ),
        "coverage_95": g4.get(
            "uncertainty.coverage.nominal_95.locus_cluster_ci.point"
        ),
        "empty_rate_80": g4.get(
            "uncertainty.set_composition.nominal_80.empty_rate"
        ),
        "contrast_vs": NAME_BEST_TRIVIAL,
        "contrast_point": ladder.get(f"{contrast}.point"),
        "contrast_ci95_lo": ladder.get(f"{contrast}.ci95.0"),
        "contrast_ci95_hi": ladder.get(f"{contrast}.ci95.1"),
    }

    raw_pip_artifact = {
        "row_id": "raw_pip_artifact",
        "score": NAME_RAW,
        "evidence_kind": ARTIFACT_KIND,
        "population": artifact_population,
        "unit": UNIT,
        "n": sealed.get("trust.n_rows"),
        "n_loci": sealed.get("trust.n_loci"),
        "base_rate": sealed.get("trust.base_rate"),
        "ece": sealed.get("trust.ece_raw_pip"),
        "auroc": sealed.get("trust.auroc_raw_pip"),
        **NO_LABEL_SET,
        **NO_CONTRAST,
    }

    trust_artifact = {
        "row_id": "trust_artifact",
        "score": NAME_TRUST,
        "evidence_kind": ARTIFACT_KIND,
        "population": artifact_population,
        "unit": UNIT,
        "n": sealed.get("trust.n_rows"),
        "n_loci": sealed.get("trust.n_loci"),
        "base_rate": sealed.get("trust.base_rate"),
        "ece": sealed.get("trust.ece_trust"),
        "auroc": sealed.get("trust.auroc_trust"),
        "coverage_80": sealed.get("trust.conformal_coverage.nominal_80"),
        "coverage_80_ci_lo": NOT_APPLICABLE,
        "coverage_80_ci_hi": NOT_APPLICABLE,
        "coverage_90": sealed.get("trust.conformal_coverage.nominal_90"),
        "coverage_95": sealed.get("trust.conformal_coverage.nominal_95"),
        "empty_rate_80": sealed.get(
            "trust.conformal_set_composition.nominal_80.empty_rate"
        ),
        **NO_CONTRAST,
    }
    assert trust_artifact["n_loci"] == n_final_loci

    correction = d.artifact("results/saturation/heldout_two_cell_recalibration.json")
    assert correction.get("scope.refit_on_held_out") is False
    assert correction.get("scope.held_out_population.n_rows") == raw_pip_artifact["n"]
    assert correction.get("scope.held_out_population.n_loci") == n_final_loci
    assert correction.get("point_estimates.raw_auroc") == raw_pip_artifact["auroc"]
    gain = "held_out_pooled.auroc_gain_iso_minus_raw"
    two_cell_artifact = {
        **raw_pip_artifact,
        "row_id": "two_cell_artifact",
        "evidence_kind": "fixed two-cell map on previously evaluated loci",
        "score": NAME_TWO_CELL,
        "auroc": correction.get("point_estimates.iso_auroc"),
        "ece": correction.get("point_estimates.iso_ece"),
        "contrast_vs": NAME_RAW,
        "contrast_point": correction.get(f"{gain}.point"),
        "contrast_ci95_lo": correction.get(f"{gain}.ci95.0"),
        "contrast_ci95_hi": correction.get(f"{gain}.ci95.1"),
    }

    rows = [
        raw_pip_dev, two_cell_dev, best_trivial_dev, trust_dev,
        raw_pip_artifact, two_cell_artifact, trust_artifact,
    ]
    for row in rows:
        assert set(row) == set(COLUMNS), sorted(set(row) ^ set(COLUMNS))

    notes = ['Development predictions are out of fold. The 40 held-out loci use a single development fit. Blank entries have no reported quantity. Intervals resample loci.']
    d.finish(rows=rows, fieldnames=COLUMNS, notes=notes)


if __name__ == "__main__":
    main()
