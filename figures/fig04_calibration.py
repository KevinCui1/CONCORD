"""Plot ten-bin reliability curves and bin counts for the raw and learned scores."""

from __future__ import annotations

from figures import _style
from figures._provenance import Display

G4 = "results/studies/M4.0_trust_score/g4_results.json"
SEALED = "results/studies/M4.1_sealed_final_eval/sealed_final_results.json"

CURVE_FIELDS = ["bin", "lo", "hi", "count", "confidence", "accuracy"]

COLUMNS = ["panel", "series", "x", "y", "n", "source_field"]

# A cell with no source field in its artifact. It stays empty in the sidecar and the
# reason is enumerated in the provenance notes.
ABSENT = ""

HEIGHT_IN = 2.15

# Series labels. The development-procedure series and the exact-artifact series are
# never given parallel names: they do not measure the same thing. One evaluates the
# fitting procedure out-of-fold on the 160-locus development set; the other evaluates
# the single shipped model, scored once, on the disjoint 40 held-out loci.
LBL_RAW_DEV = "raw PIP, procedure"
LBL_TRUST_DEV = "concord-trust, procedure"
LBL_TRUST_ART = "concord-trust, artifact"

ABSENT_NOTES = [
    "raw-PIP reliability curve on the exact artifact: ABSENT -- "
    f"{SEALED} contains exactly two reliability curves, `trust.reliability_curve` "
    "and `resolve.reliability_curve`, and no `baselines` block at all. There is no "
    "raw-PIP curve for the 40 held-out loci. None was synthesised and none was "
    "borrowed from g4_results.json; the exact-artifact series is the calibrated "
    "curve only, so the panel shows two development curves against one artifact "
    "curve rather than a matched pair. The artifact does record the raw-PIP ECE "
    "as a scalar, which is why the caption can quote it and the curve cannot be "
    "drawn.",
    "bin counts for the exact-artifact series: NOT DRAWN -- the counts exist "
    "(`trust.reliability_curve.<i>.count`) and are recorded in the sidecar `n` "
    "column, but the count strip shows the two development series only. Mixing a "
    "40-locus count distribution into the same bars as two 160-locus "
    "distributions would invite a comparison of magnitudes that is an artefact of "
    "population size.",
    "intervals on any reliability point: ABSENT in both artifacts. Neither "
    "records a per-bin interval of any kind, and nothing in this script "
    "bootstraps, resamples, or otherwise manufactures one.",
]


def main() -> None:
    _style.apply()

    d = Display(
        name="fig04",
        script="figures/fig04_calibration.py",
        description=(
            "Fig. 4 -- reliability of raw PIP against calibrated concord-trust, "
            "development procedure and one-shot exact artifact, with per-bin "
            "scored-run counts."
        ),
    )

    g4 = d.artifact(G4)
    sealed = d.artifact(SEALED)

    # Read the populations from the artifacts and check they are the ones this
    # figure claims. A relabelled artifact must break the build, not silently
    # re-scope a curve.
    dev_population = g4.get("evidence_scope.population")
    assert dev_population == "frozen 160-locus development set", dev_population
    assert g4.get("evidence_scope.kind") == "procedure_level_oof"
    assert not g4.get("evidence_scope.sealed_final_loci_used")
    assert sealed.get("evaluation_kind") == "exact_frozen_artifact_no_refit"
    assert sealed.get("scope.mode") == "SEALED_FINAL_ONE_SHOT"

    n_dev = g4.get("uncertainty.coverage.nominal_80.n_loci")
    n_art = sealed.get("trust.n_loci")
    assert n_dev == 160 and n_art == 40, (n_dev, n_art)
    assert n_art == sealed.get("scope.n_final_loci")
    dev_rows = g4.get("data.n_rows")
    art_rows = sealed.get("trust.n_rows")

    raw_dev = g4.get_records("baselines.raw_pip.reliability_curve", CURVE_FIELDS)
    trust_dev = g4.get_records("concord_trust.reliability_curve", CURVE_FIELDS)
    trust_art = sealed.get_records("trust.reliability_curve", CURVE_FIELDS)

    for curve in (raw_dev, trust_dev, trust_art):
        assert len(curve) == 10, len(curve)
        assert [r["bin"] for r in curve] == list(range(10))
    # The count bars assume one shared bin grid; check rather than assume it.
    for a, b in ((raw_dev, trust_dev), (raw_dev, trust_art)):
        assert [r["lo"] for r in a] == [r["lo"] for r in b]
        assert [r["hi"] for r in a] == [r["hi"] for r in b]

    # Read, not measured off the curves. A ten-bin ECE recomputed from a plotted
    # reliability table would not equal the evaluator's, and Table III prints the
    # evaluator's.
    ece_raw_dev = g4.get("baselines.raw_pip.ece")
    ece_trust_dev = g4.get("concord_trust.ece")
    ece_raw_art = sealed.get("trust.ece_raw_pip")
    ece_trust_art = sealed.get("trust.ece_trust")
    assert ece_trust_art < ece_raw_art
    assert ece_trust_dev < ece_raw_dev

    # Draw
    fig, axes = _style.figure(
        width="single",
        height=HEIGHT_IN,
        nrows=2,
        gridspec_kw={"height_ratios": [3.1, 1]},
    )
    ax, ax_counts = axes

    # on_top: concord-trust lies along the diagonal, so drawn underneath it is
    # hidden exactly where the panel most needs it, and the raw-PIP departure has
    # nothing to be read against. Labelled, so the legend says what the line means.
    _style.reference_line(ax, "diagonal", label="perfectly calibrated", on_top=True)
    ax.plot(
        [r["confidence"] for r in raw_dev], [r["accuracy"] for r in raw_dev],
        color=_style.COLOR_RAW, linestyle="-", marker="o", label=LBL_RAW_DEV,
    )
    ax.plot(
        [r["confidence"] for r in trust_dev], [r["accuracy"] for r in trust_dev],
        color=_style.COLOR_CALIBRATED, linestyle="-", marker="s",
        label=LBL_TRUST_DEV,
    )
    ax.plot(
        [r["confidence"] for r in trust_art], [r["accuracy"] for r in trust_art],
        color=_style.COLOR_CALIBRATED, linestyle="--", marker="^",
        markerfacecolor="none", markeredgewidth=0.7, label=LBL_TRUST_ART,
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("how often it\nactually happened")
    ax.tick_params(labelbottom=False)
    # Upper left. The curves hug the diagonal, so this corner is the only block of
    # free space wide enough for four entries; the entries are kept short to keep
    # the box clear of the diagonal. "procedure" and "artifact" are the two evidence
    # kinds and are never interchanged -- see the provenance notes.
    ax.legend(
        loc="upper left", handletextpad=0.4, labelspacing=0.15,
        handlelength=1.5, borderpad=0.15, fontsize=6.5,
    )

    # Two development series, dodged within each bin so neither hides the other.
    widths = d.derived(
        "count_bar_half_widths",
        [(r["hi"] - r["lo"]) / 2.0 for r in raw_dev],
        "(hi - lo) / 2 per reliability bin, from the shared bin edges "
        "`<curve>.<i>.lo` and `<curve>.<i>.hi`; two series are dodged into each bin",
    )
    ax_counts.bar(
        [r["lo"] for r in raw_dev], [r["count"] for r in raw_dev],
        width=widths, align="edge", color=_style.COLOR_RAW, linewidth=0,
    )
    ax_counts.bar(
        [r["lo"] + w for r, w in zip(trust_dev, widths)],
        [r["count"] for r in trust_dev],
        width=widths, align="edge", color=_style.COLOR_CALIBRATED, linewidth=0,
    )
    ax_counts.set_yscale("log")
    ax_counts.set_xlim(*ax.get_xlim())
    ax_counts.set_ylim(1e3, 3e5)
    ax_counts.set_yticks([1e4, 1e5])
    ax_counts.set_xlabel("what the score said would happen")
    ax_counts.set_ylabel("runs\n(log)")

    offenders = _style.check_min_font_size(fig, floor_pt=6.0)
    assert not offenders, offenders
    _style.save(fig, "fig04")

    # Sidecar: one row per plotted element
    rows: list[dict[str, object]] = []

    def curve_rows(panel, series, artifact, path, records):
        for r in records:
            rows.append({
                "panel": panel,
                "series": series,
                "x": r["confidence"],
                "y": r["accuracy"],
                "n": r["count"],
                "source_field": (
                    f"{artifact}:{path}.{r['bin']}.{{confidence,accuracy,count}}"
                ),
            })

    curve_rows("reliability", LBL_RAW_DEV, G4,
               "baselines.raw_pip.reliability_curve", raw_dev)
    curve_rows("reliability", LBL_TRUST_DEV, G4,
               "concord_trust.reliability_curve", trust_dev)
    curve_rows("reliability", LBL_TRUST_ART, SEALED,
               "trust.reliability_curve", trust_art)

    for series, artifact, path, records in [
        (LBL_RAW_DEV, G4, "baselines.raw_pip.reliability_curve", raw_dev),
        (LBL_TRUST_DEV, G4, "concord_trust.reliability_curve", trust_dev),
    ]:
        for r in records:
            rows.append({
                "panel": "counts",
                "series": f"bin count: {series}",
                "x": r["lo"],
                "y": r["count"],
                "n": r["count"],
                "source_field": f"{artifact}:{path}.{r['bin']}.{{lo,hi,count}}",
            })

    # The four ECE scalars the caption quotes. They are not drawn as geometry, so
    # they carry no x, but they are in the sidecar because a caption number with
    # no field path behind it is exactly what this package exists to prevent --
    # and because tests/reproducibility/test_figures.py cross-checks them against Table III.
    for series, value, artifact, path in [
        (f"ECE quoted in caption: {LBL_RAW_DEV}", ece_raw_dev, G4,
         "baselines.raw_pip.ece"),
        (f"ECE quoted in caption: {LBL_TRUST_DEV}", ece_trust_dev, G4,
         "concord_trust.ece"),
        ("ECE quoted in caption: raw PIP, artifact", ece_raw_art, SEALED,
         "trust.ece_raw_pip"),
        (f"ECE quoted in caption: {LBL_TRUST_ART}", ece_trust_art, SEALED,
         "trust.ece_trust"),
    ]:
        rows.append({
            "panel": "caption",
            "series": series,
            "x": ABSENT,
            "y": value,
            "n": dev_rows if artifact == G4 else art_rows,
            "source_field": f"{artifact}:{path}",
        })

    for row in rows:
        assert set(row) == set(COLUMNS), sorted(set(row) ^ set(COLUMNS))

    notes = ['The held-out raw-PIP record contains scalar error only. Bin counts refer to completed method rows.']
    d.finish(rows=rows, fieldnames=COLUMNS, notes=notes)


if __name__ == "__main__":
    main()
