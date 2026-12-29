"""Combine design choices, input inventories and evaluation populations for Table I."""

from __future__ import annotations

import csv as _csv

from figures._provenance import REPO_ROOT, Display, sha256_file

G2_SC = "results/studies/M2.0_stress_benchmark/g2_results.json"
G2_MC = "results/studies/M2.5_multicausal_gate_adjudication/g2_multicausal_results.json"
G4 = "results/studies/M4.0_trust_score/g4_results.json"
SEALED = "results/studies/M4.1_sealed_final_eval/sealed_final_results.json"

# Input-provenance tables. Not JSON, so they are counted rather than accessed, and
# each count is registered as derived with the file's digest in its formula.
PROV_1000G = "data/1000g/provenance.csv"
PROV_PANUKBB = "data/panukbb/provenance.csv"
# The M2 campaign's own LD tables, not the sibling `provenance.csv` (6 rows, the
# M1 scaffold pull) or `provenance_m1.4.csv` (52 rows, the gate-evaluation
# subset). Counting either of those here would understate the campaign's inputs
# by a factor of thirty.
PROV_UKBB_LD = "data/ukbb_ld/provenance.m2.csv"
PROV_OOS_LD = "data/oos_ld/provenance.csv"

COLUMNS = ["section", "item", "value", "source"]

# The documents that fix each declared literal. A literal's `source` column names
# one of these, so a reader can check any value in the table against the file that
# decides it -- there is no value in this table whose origin is "the authors say
# so" with no file behind it.
DOC_METHODOLOGY = "docs/methods.md"
DOC_HISTORY = "docs/methods.md"
DOC_ALLOWLIST = "src/concord/features/allowlist.py"
DOC_HARNESS = "src/concord/harness/"
DOC_METHODS = "src/concord/methods/"


def _count_rows(relpath: str) -> tuple[int, str]:
    """Data-row count and sha256 of an input-provenance CSV."""
    path = REPO_ROOT / relpath
    with open(path, newline="") as fh:
        n = sum(1 for _ in _csv.DictReader(fh))
    return n, sha256_file(path)


def main() -> None:
    d = Display(
        name="table01",
        script="figures/table01_design.py",
        description=(
            "Table I -- study design: data sources and LD panels, simulation "
            "factors, fine-mappers, target definitions, feature and leakage "
            "controls, evaluation populations and estimands, reproducibility "
            "contract, and the unit vocabulary with its counts."
        ),
    )

    sc = d.artifact(G2_SC)
    mc = d.artifact(G2_MC)
    g4 = d.artifact(G4)
    sealed = d.artifact(SEALED)

    rows: list[dict[str, object]] = []

    def read(section: str, item: str, value: object, source: str) -> object:
        rows.append({
            "section": section, "item": item, "value": value, "source": source,
        })
        return value

    def literal(section: str, item: str, value: object, doc: str) -> object:
        rows.append({
            "section": section, "item": item, "value": value,
            "source": f"declared literal; fixed by {doc}",
        })
        return value

    ld_levels = mc.get_list("descriptive_recovery_spread.across_ld_tier.levels")
    k_levels = [int(k) for k in mc.get_list(
        "descriptive_recovery_spread.across_K.levels"
    )]
    assert ld_levels == ["in_sample", "1000g_eur", "1000g_mixed"], ld_levels
    assert k_levels == [2, 3, 5], k_levels

    sc_tests = sc.get_records("tests", ["ld_tier", "tau2_factor"])
    tau_levels = d.derived(
        "tau2_level_order",
        sorted({float(t["tau2_factor"]) for t in sc_tests}),
        "ascending numeric sort of the distinct `tests[].tau2_factor` values in "
        f"{G2_SC}; unlike ld_tier and K, no artifact records an ordered tau^2 "
        "level list",
    )
    assert tau_levels == [0.0, 0.5, 2.0, 5.0], tau_levels
    assert sorted({t["ld_tier"] for t in sc_tests}) == sorted(ld_levels)

    n_cells_sc = sc.get("n_cells")
    n_cells_mc = mc.get("n_divergent_cells")
    n_instances_mc = mc.get("exclusions.n_instances_total")
    n_method_rows_mc = mc.get("exclusions.n_method_rows_total")

    # Loci per cell, read rather than assumed: every multi-causal test records it.
    mc_loci = sorted({
        r["n_paired_loci"] for r in mc.get_records("all_tests", ["n_paired_loci"])
    })
    assert mc_loci == [200], mc_loci
    n_loci = mc_loci[0]

    # Replicates per cell is not recorded as a scalar in any artifact, but it is
    # forced by three that are: instances = cells x loci x replicates.
    n_reps = d.derived(
        "replicates_per_cell",
        n_instances_mc // (n_cells_mc * n_loci),
        f"{G2_MC}:exclusions.n_instances_total / (n_divergent_cells x loci per "
        "cell); no artifact records the replicate count as a scalar, so it is "
        "reconstructed from three that are recorded and asserted exact",
    )
    assert n_reps * n_cells_mc * n_loci == n_instances_mc, n_reps
    assert n_method_rows_mc == n_instances_mc * 3

    # Section: data and LD references
    n_1000g, sha_1000g = _count_rows(PROV_1000G)
    n_panukbb, sha_panukbb = _count_rows(PROV_PANUKBB)
    n_ukbb_ld, sha_ukbb_ld = _count_rows(PROV_UKBB_LD)
    n_oos_ld, sha_oos_ld = _count_rows(PROV_OOS_LD)
    for key, relpath, n, sha in [
        ("n_1000g_artifacts", PROV_1000G, n_1000g, sha_1000g),
        ("n_panukbb_traits", PROV_PANUKBB, n_panukbb, sha_panukbb),
        ("n_ukbb_ld_blocks", PROV_UKBB_LD, n_ukbb_ld, sha_ukbb_ld),
        ("n_oos_ld_references", PROV_OOS_LD, n_oos_ld, sha_oos_ld),
    ]:
        d.derived(
            key, n,
            f"count of data rows in {relpath} (sha256 {sha}); an input-provenance "
            "table, not JSON, so it is counted rather than read through the "
            "artifact accessor",
        )
    # One matched LD block per locus, and one aligned out-of-sample reference per
    # locus per out-of-sample tier. Both are asserted against the locus count read
    # from the divergence artifact, so a partial provenance table breaks the build
    # instead of printing a short count as if it were the campaign.
    assert n_ukbb_ld == n_loci, (n_ukbb_ld, n_loci)
    assert n_oos_ld == n_loci * (len(ld_levels) - 1), (n_oos_ld, n_loci)

    SEC = "Data and LD references"
    literal(
        SEC, "LD references",
        "matched: the UK Biobank block that generated the data. Mismatched: "
        "1000 Genomes European and mixed-ancestry, aligned per locus",
        DOC_METHODOLOGY,
    )
    read(
        SEC, "Input provenance",
        f"{n_ukbb_ld} matched blocks, {n_oos_ld} mismatched references, "
        f"{n_1000g} 1000G source files, {n_panukbb} Pan-UKBB traits; each with "
        "URL, size, sha256, fetch time",
        f"{PROV_UKBB_LD}, {PROV_OOS_LD}, {PROV_1000G}, {PROV_PANUKBB}",
    )

    # Section: simulation design
    SEC = "Simulation design"
    literal(
        SEC, "Generative model",
        "Zhu-Stephens RSS likelihood; each method receives its tier's reference "
        "LD, not the generating matrix",
        DOC_METHODOLOGY,
    )
    read(
        SEC, "LD-reference tiers",
        f"{len(ld_levels)}: matched, 1000G European, 1000G mixed-ancestry",
        f"{G2_MC}:descriptive_recovery_spread.across_ld_tier.levels",
    )
    read(
        SEC, "Polygenic-background levels",
        f"{len(tau_levels)}: background variance factor "
        + ", ".join(f"{t:g}" for t in tau_levels),
        f"{G2_SC}:tests[].tau2_factor (distinct values)",
    )
    read(
        SEC, "Causal variants per locus",
        f"1 (headline grid); {', '.join(str(k) for k in k_levels)} (multi-causal "
        "supplement)",
        f"{G2_MC}:descriptive_recovery_spread.across_K.levels",
    )
    read(
        SEC, "Replicates per cell",
        f"{n_reps} ({n_instances_mc:,} multi-causal instances, "
        f"{n_method_rows_mc:,} attempted runs)",
        f"derived from {G2_MC}:exclusions.n_instances_total",
    )
    literal(
        SEC, "Effect-size operating point",
        "causal-variant z = 8 at N = 100,000. AMENDED, NOT BLIND: z = 5 did not "
        "reliably emit credible sets; a scan over {6, 8, 11, 14} froze z = 8",
        DOC_HISTORY,
    )

    # Section: fine-mappers
    SEC = "Fine-mappers scored"
    methods = g4.get_list("data.methods")
    n_methods = g4.get("data.n_methods")
    assert methods == ["rsparsepro", "susie_inf", "susie_rss"], methods
    assert n_methods == len(methods)
    read(
        SEC, "Panel",
        "SuSiE-RSS, SuSiE-inf, RSparsePro, at their upstream defaults",
        f"{G4}:data.methods",
    )
    completed = {
        m: g4.get(f"survivorship.completion_by_method.{m}.n_completed")
        for m in methods
    }
    fractions = {
        m: g4.get(f"survivorship.completion_by_method.{m}.fraction_of_instances")
        for m in methods
    }
    read(
        SEC, "Completed runs (development)",
        "; ".join(f"{m} {completed[m]:,} ({fractions[m]:.1%})" for m in methods)
        + ". ASYMMETRIC BY CONSTRUCTION: the RSparsePro wrapper reports "
        "convergence unconditionally, so its 100% is not evidence of robustness",
        f"{G4}:survivorship.completion_by_method ({DOC_METHODS})",
    )

    # Section: what is predicted
    SEC = "Target"
    read(
        SEC, "Outcome scored",
        "recovery: the method's top-ranked variant is the planted causal one. "
        f"Base rate {g4.get('data.base_rate'):.4f} development, "
        f"{sealed.get('trust.base_rate'):.4f} held out",
        f"{G4}:data.base_rate; {SEALED}:trust.base_rate ({DOC_METHODOLOGY})",
    )

    # Section: features and leakage controls
    SEC = "Features and leakage controls"
    n_features = g4.get("leakage_controls.n_feature_cols")
    n_design = g4.get("leakage_controls.n_design_cols")
    leaky = g4.get_list("leakage_controls.leaky_columns")
    n_folds = g4.get("leakage_controls.n_folds")
    cv = g4.get("leakage_controls.cv")
    assert leaky == [], leaky
    read(
        SEC, "Inputs to the trust score",
        f"{n_features} diagnostics computed before any fine-mapper runs, plus the "
        "scored method's own top PIP and a method indicator. "
        f"{len(leaky)} leaky columns among {n_design}, on a version-pinned "
        "allowlist enforced in the test suite",
        f"{G4}:leakage_controls.n_feature_cols, .leaky_columns ({DOC_ALLOWLIST})",
    )
    read(
        SEC, "Cross-validation",
        f"{cv}, {n_folds} folds; no chromosome is in both a training and an "
        "evaluation fold",
        f"{G4}:leakage_controls.cv",
    )
    read(
        SEC, "Leakage control (global label shuffle)",
        f"trust AUROC falls to {g4.get('permutation_control.trust_auroc'):.3f}, "
        "its resolution to zero",
        f"{G4}:permutation_control.trust_auroc",
    )

    # Section: evaluation populations and estimands
    SEC = "Evaluation"
    split_sha = g4.get("evidence_scope.split_manifest_sha256")
    dev_rows = g4.get("data.n_rows")
    dev_instances = g4.get("survivorship.n_instances")
    attempted = d.derived(
        "development_rows_attempted",
        dev_instances * n_methods,
        f"{G4}:survivorship.n_instances x data.n_methods -- the attempted method "
        "rows on the development partition, against the completed data.n_rows",
    )
    read(
        SEC, "Development partition (procedure-level estimand)",
        f"160 loci, {dev_rows:,} of {attempted:,} method rows completed; "
        "evaluates the fitting procedure out of fold",
        f"{G4}:data.n_rows, survivorship.n_instances",
    )
    read(
        SEC, "Held-out partition (exact-artifact estimand)",
        f"{sealed.get('scope.n_final_loci')} loci, "
        f"{sealed.get('trust.n_rows'):,} method rows; shipped models scored once, "
        "no refit",
        f"{SEALED}:scope.n_final_loci, trust.n_rows",
    )
    read(
        SEC, "Split manifest",
        f"outcome-blind, hash-derived, frozen before training; sha256 "
        f"{split_sha[:12]}",
        f"{G4}:evidence_scope.split_manifest_sha256",
    )
    read(
        SEC, "Availability sensitivity",
        f"all three methods completed on "
        f"{g4.get('survivorship.complete_case_fraction'):.1%} of instances "
        f"({g4.get('complete_case_sensitivity.n_instances'):,}); both policies "
        "reported",
        f"{G4}:complete_case_sensitivity.n_instances",
    )
    literal(
        SEC, "Intervals",
        "locus-clustered bootstrap, 1,000 resamples; the 22-cluster "
        "chromosome-clustered branch is unused",
        DOC_METHODOLOGY,
    )

    # Section: reproducibility contract
    SEC = "Reproducibility contract"
    literal(
        SEC, "Content addressing",
        "a cell's address binds its full hyperparameter manifest, so a config "
        "change creates a new address rather than reusing a partial result",
        DOC_METHODOLOGY,
    )
    literal(
        SEC, "Seeds and checksums",
        "seeds: SHA-256 over canonical sorted JSON into SeedSequence/PCG64. "
        "Resume re-checks address, variant-ID order, causal truth, checksums",
        DOC_HARNESS,
    )

    # Section: unit vocabulary
    # Five units, five different n. Every count in the paper is in one of them,
    # and reading one as another misreads the evidence by up to three orders of
    # magnitude, so they are stated once here instead of qualified everywhere.
    SEC = "Unit vocabulary"
    literal(SEC, "locus",
            f"one LD sub-block. {n_loci} total: 160 development, "
            f"{sealed.get('scope.n_final_loci')} held out",
            DOC_METHODOLOGY)
    literal(SEC, "cell",
            f"one combination of stress factors. {n_cells_sc} single-causal, "
            f"{n_cells_mc} multi-causal",
            DOC_METHODOLOGY)
    literal(SEC, "instance",
            f"one simulated locus: locus x cell x replicate. {dev_instances:,} "
            "on the development partition",
            DOC_METHODOLOGY)
    literal(SEC, "method row",
            f"one fine-mapper run on one instance. {dev_rows:,} development; "
            "the unit concord-trust scores",
            DOC_METHODOLOGY)
    literal(SEC, "call",
            "one scored top-PIP variant with its probability and label set; one "
            "per method row",
            DOC_METHODOLOGY)

    for row in rows:
        assert set(row) == set(COLUMNS), sorted(set(row) ^ set(COLUMNS))
        assert all(str(v).strip() for v in row.values()), row

    notes = ['The operating point was amended after the credible-set emission scan. Completion depends on each wrapper.']
    d.finish(rows=rows, fieldnames=COLUMNS, notes=notes)


if __name__ == "__main__":
    main()
