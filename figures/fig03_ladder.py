"""Plot SuSiE-inf recovery and credible-set containment against maximum PIP."""

from __future__ import annotations

from figures import _style
from figures._provenance import Display

COLUMN_IN = _style.SINGLE_COL_IN
HEIGHT_IN = 2.2


def main() -> None:
    _style.apply()
    d = Display(
        name="fig03",
        script="figures/fig03_ladder.py",
        description=(
            "SuSiE-inf confidence ladder: recovery and 95% credible-set containment "
            "against reported top-PIP bin, development partition."
        ),
    )
    art = d.artifact("results/saturation/confidence_ladder.json")
    bins = art.get_records(
        "bins", ["label", "n", "recovery", "causal_in_cs95"]
    )

    labels = [b["label"] for b in bins]
    counts = [b["n"] for b in bins]
    recovery = [b["recovery"] for b in bins]
    contained = [b["causal_in_cs95"] for b in bins]
    x = list(range(len(bins)))

    d.derived(
        "recovery_drop_final_bin",
        recovery[-2] - recovery[-1],
        "recovery[0.99-1.0] - recovery[exactly 1.0]",
    )

    fig, ax = _style.figure(width=COLUMN_IN, height=HEIGHT_IN)

    ax.plot(
        x, recovery,
        color=_style.COLOR_CALIBRATED, marker="o", markersize=3.4, linewidth=1.4,
        label="top-ranked variant is the true one", zorder=4,
    )
    ax.plot(
        x, contained,
        color=_style.COLOR_COMPARATOR, marker="s", markersize=3.0, linewidth=1.2,
        linestyle=(0, (3, 1.5)), label="reported 95% set contains it", zorder=3,
    )

    ax.axvspan(len(x) - 1.5, len(x) - 0.5, color="#000000", alpha=0.055, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.45, len(x) - 0.45)
    ax.set_ylim(-0.04, 1.06)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Confidence the method reported")
    ax.set_ylabel("Fraction of runs that were right")

    # Bin sizes, so the reader can see the final bin is not a rare corner.
    for xi, n in zip(x, counts):
        ax.text(xi, 1.035, f"{n:,}", fontsize=6, ha="center", va="center",
                color="#4D4D4D")

    ax.legend(loc="lower left", fontsize=7, frameon=False,
              handlelength=1.8, borderaxespad=0.2)

    offenders = _style.check_min_font_size(fig, floor_pt=6.0)
    assert not offenders, offenders
    _style.save(fig, "fig03")

    d.finish(
        rows=[
            {
                "bin": b["label"],
                "n": b["n"],
                "recovery": b["recovery"],
                "causal_in_cs95": b["causal_in_cs95"],
            }
            for b in bins
        ],
        fieldnames=["bin", "n", "recovery", "causal_in_cs95"],
        notes=[
            "Single-column at the manuscript's measured 3.37 in column width.",
            "Bin counts are annotated so the saturated bin is not read as a rare corner.",
        ],
    )


if __name__ == "__main__":
    main()
