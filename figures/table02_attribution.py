"""Report the four pair blocks of the AUROC difference in Table II."""

from __future__ import annotations

from figures._provenance import Display

SOURCE = "results/saturation/saturation_restricted.json"

COLUMNS = [
    "row_id",
    "block",
    "block_plain",
    "n_positive_runs",
    "n_negative_runs",
    "pair_weight",
    "auroc_raw_pip",
    "auroc_trust",
    "contribution",
]

BLOCK_KEYS = [
    ("C_pos x C_neg", "c_pos_c_neg",
     "neither run saturated"),
    ("S_pos x S_neg", "s_pos_s_neg",
     "both runs saturated"),
    ("S_pos x C_neg", "s_pos_c_neg",
     "a saturated success against an ordinary failure"),
    ("C_pos x S_neg", "c_pos_s_neg",
     "an ordinary success against a saturated failure"),
]

# Summary rows. These are recorded scalars in the artifact, not sums this script
# forms; the sums it does form are the reconciliation checks below.
SUMMARY_KEYS = [
    ("total", "pooled difference, all four blocks", "total_difference"),
    ("attributable_to_saturated",
     "fraction of that difference attributable to the saturated stratum",
     "fraction_attributable_to_saturated"),
    ("reconstruction_error",
     "largest absolute error in reconstructing either pooled AUROC from its "
     "four blocks",
     "reconstruction_max_abs_error"),
]

# A cell that does not apply to a summary row -- a fraction has no pair weight and
# no per-block AUROCs. Distinct from a field that is absent from the artifact;
# there are none of those in this table.
NOT_APPLICABLE = ""


def main() -> None:
    d = Display(
        name="table02",
        script="figures/table02_attribution.py",
        description=(
            "Table II -- exact additive decomposition of the raw-PIP-versus-trust "
            "AUROC difference over the four pair blocks formed by the saturated "
            "stratum and its complement, frozen 160-locus development partition."
        ),
    )

    art = d.artifact(SOURCE)

    population = art.get("scope.population")
    assert population == "frozen 160-locus development partition", population
    n_rows = art.get("scope.n_rows")
    assert art.get("scope.base_rate") == art.get("restrictions.unrestricted.pooled.base_rate")
    assert art.get("scope.split_manifest_sha256") == d.artifact("config/frozen_locus_split.json").get("manifest_sha256")
    assert n_rows == 280427, n_rows

    # The decomposition is of the *unrestricted* population -- all 280,427 rows,
    # with the saturated stratum partitioned rather than removed. The artifact
    # also carries two restricted populations, and reading a restricted AUROC into
    # this table would compare a subset against a partition of the whole.
    assert art.get("scope.n_excluded.unrestricted") == 0
    assert art.get("scope.n_excluded.excl_pip_eq_1") == 18581

    pooled_n = art.get("restrictions.unrestricted.pooled.n")
    pooled_raw = art.get("restrictions.unrestricted.pooled.auroc_raw_pip")
    pooled_trust = art.get("restrictions.unrestricted.pooled.auroc_trust")
    pooled_delta = art.get("restrictions.unrestricted.pooled.delta")
    assert pooled_n == n_rows, (pooled_n, n_rows)

    rows: list[dict[str, object]] = []
    for key, row_id, plain in BLOCK_KEYS:
        base = f"attribution_pip_eq_1.blocks.['{key}']"
        rows.append({
            "row_id": row_id,
            "block": key,
            "block_plain": plain,
            "n_positive_runs": art.get(f"{base}.n_pos"),
            "n_negative_runs": art.get(f"{base}.n_neg"),
            "pair_weight": art.get(f"{base}.pair_weight"),
            "auroc_raw_pip": art.get(f"{base}.auroc_raw_pip"),
            "auroc_trust": art.get(f"{base}.auroc_trust"),
            "contribution": art.get(f"{base}.contribution"),
        })

    # The two pooled AUROCs the blocks reconstruct, read as recorded.
    pooled_raw_recon = art.get("attribution_pip_eq_1.auroc_raw_reconstructed")
    pooled_trust_recon = art.get("attribution_pip_eq_1.auroc_trust_reconstructed")
    assert art.get("attribution_pip_eq_1.auroc_raw_pooled") == pooled_raw
    assert art.get("attribution_pip_eq_1.auroc_trust_pooled") == pooled_trust

    for row_id, plain, field in SUMMARY_KEYS:
        rows.append({
            "row_id": row_id,
            "block": NOT_APPLICABLE,
            "block_plain": plain,
            "n_positive_runs": NOT_APPLICABLE,
            "n_negative_runs": NOT_APPLICABLE,
            "pair_weight": NOT_APPLICABLE,
            "auroc_raw_pip": NOT_APPLICABLE,
            "auroc_trust": NOT_APPLICABLE,
            "contribution": art.get(f"attribution_pip_eq_1.{field}"),
        })

    total = rows[len(BLOCK_KEYS)]["contribution"]
    fraction = rows[len(BLOCK_KEYS) + 1]["contribution"]
    recon_error = rows[len(BLOCK_KEYS) + 2]["contribution"]
    assert total == pooled_delta, (total, pooled_delta)

    # The one block that carries the result, and the property that makes it
    # structural rather than a matter of degree.
    structural = next(r for r in rows if r["row_id"] == "c_pos_s_neg")
    assert structural["auroc_raw_pip"] == 0.0, structural["auroc_raw_pip"]
    assert structural["contribution"] == max(
        r["contribution"] for r in rows[: len(BLOCK_KEYS)]
    )

    # Checks, not table content. Each is registered as derived and none reaches
    # the CSV: the CSV carries the artifact's own recorded values throughout.
    weight_sum = d.derived(
        "pair_weight_sum",
        sum(r["pair_weight"] for r in rows[: len(BLOCK_KEYS)]),
        "sum of the four attribution_pip_eq_1.blocks.<block>.pair_weight values; "
        "the four blocks partition every positive-negative pair, so this must be "
        "1 up to float error",
    )
    assert abs(weight_sum - 1.0) < 1e-12, weight_sum

    contribution_sum = d.derived(
        "contribution_sum",
        sum(r["contribution"] for r in rows[: len(BLOCK_KEYS)]),
        "sum of the four attribution_pip_eq_1.blocks.<block>.contribution values, "
        "checked against the recorded attribution_pip_eq_1.total_difference and "
        "against restrictions.unrestricted.pooled.delta",
    )
    assert abs(contribution_sum - total) < 1e-12, (contribution_sum, total)

    saturated_share = d.derived(
        "saturated_contribution_check",
        sum(
            r["contribution"] for r in rows[: len(BLOCK_KEYS)]
            if r["row_id"] != "c_pos_c_neg"
        ) / total,
        "the three blocks that involve a saturated run on at least one side, as a "
        "fraction of the total; checked against the recorded "
        "attribution_pip_eq_1.fraction_attributable_to_saturated",
    )
    assert abs(saturated_share - fraction) < 1e-12, (saturated_share, fraction)

    # The recorded reconstruction error bounds both reconstructions, so checking
    # it against the pooled values is the check on the whole decomposition.
    assert abs(pooled_raw_recon - pooled_raw) <= recon_error
    assert abs(pooled_trust_recon - pooled_trust) <= recon_error
    assert recon_error < 1e-15, recon_error

    for row in rows:
        assert set(row) == set(COLUMNS), sorted(set(row) ^ set(COLUMNS))

    notes = ['S denotes a maximum PIP of exactly 1.0. Pair weights use the full development population.']
    d.finish(rows=rows, fieldnames=COLUMNS, notes=notes)


if __name__ == "__main__":
    main()
