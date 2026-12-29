"""Count significant method differences by LD tier and causal count."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np

from figures import _style
from figures._provenance import Display, quote_key

# Primary and complete-case comparisons for each campaign.
SC = "results/studies/M2.0_stress_benchmark/g2_results.json"
SCC = "results/studies/M2.0_stress_benchmark/g2_results_complete_case.json"
MC = "results/studies/M2.5_multicausal_gate_adjudication/g2_multicausal_results.json"
MCC = "results/studies/M2.5_multicausal_gate_adjudication/g2_multicausal_complete_case.json"

SC_FIELDS = ["cell_key", "ld_tier", "tau2_factor", "pair", "metric",
             "significant_divergence"]
MC_FIELDS = ["cell", "K", "ld_tier", "tau2_factor", "pair", "metric",
             "n_paired_loci", "significant_divergence"]

# Six tests per stress cell -- three method pairs x two metrics -- and four
# background levels summed into each square, so 24 is the full complement and the
# colour scale runs 0-24: the range the count can take, not the range observed.
TESTS_PER_CELL = 6
TAU_LEVELS = 4
TESTS_PER_SQUARE = TESTS_PER_CELL * TAU_LEVELS

COLUMNS = [
    "campaign", "K", "ld_tier", "ld_tier_plain", "tau2_levels_summed",
    "n_significant", "n_tests_in_square", "complete_case_n_significant",
    "differs_under_complete_case",
]

# Thin borders separate adjacent squares with the same count.
CELL_SEPARATOR = "white"
GLYPH_FACE, GLYPH_EDGE = "white", "black"

# The K=1 evaluator omits the constant causal count.
SC_K_LABEL = 1
SC_CAMPAIGN = "single-causal"

LD_PLAIN = {
    "in_sample": "matched",
    "1000g_eur": "European",
    "1000g_mixed": "mixed-ancestry",
}

# Figure geometry. Single column at the manuscript's measured width; the height
# is set by three rows of squares plus the campaign titles and the colorbar.
HEIGHT_IN = 2.05


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _ink(rgba) -> str:
    """Black or white, whichever the square's background can actually carry.

    In-cell numerals must be readable at both ends of the scale: viridis runs from
    a very dark purple at 0 to a bright yellow at 24, and a single fixed ink colour
    is illegible at one end or the other. The choice is the higher of the two WCAG
    contrast ratios against the square's relative luminance, not a guessed cutoff --
    the mid-scale teals and greens are exactly where a guess goes wrong.
    """
    r, g, b = (_srgb_to_linear(v) for v in rgba[:3])
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    against_white = 1.05 / (luminance + 0.05)
    against_black = (luminance + 0.05) / 0.05
    return "black" if against_black >= against_white else "white"


def _tally(records, cell_field: str) -> dict[str, dict]:
    """Count significant divergences per stress cell, checking the cell is what we think.

    Returns cell_key -> {n_significant, n_tests, pairs, metrics}. Raises if any
    cell does not hold exactly the expected three-pairs-by-two-metrics block, so a
    reshaped artifact breaks the build rather than quietly rescaling the colour.
    The tau^2 aggregation happens after this, on cells verified to be intact.
    """
    cells: dict[str, dict] = {}
    for r in records:
        cell = cells.setdefault(
            r[cell_field],
            {"n_significant": 0, "n_tests": 0, "pairs": set(), "metrics": set()},
        )
        cell["n_tests"] += 1
        cell["n_significant"] += int(bool(r["significant_divergence"]))
        cell["pairs"].add(r["pair"])
        cell["metrics"].add(r["metric"])
    for key, cell in cells.items():
        assert cell["n_tests"] == TESTS_PER_CELL, (key, cell["n_tests"])
        assert len(cell["pairs"]) == 3, (key, sorted(cell["pairs"]))
        assert len(cell["metrics"]) == 2, (key, sorted(cell["metrics"]))
    return cells


def main() -> None:
    _style.apply()

    d = Display(
        name="fig02",
        script="figures/fig02_divergence.py",
        description=(
            "Fig. 2 -- divergence tests finding a difference between two "
            "fine-mappers, out of 24 per square, by LD reference and number of "
            "causal variants; polygenic-background levels summed, complete-case "
            "sensitivity marked."
        ),
    )

    sc = d.artifact(SC)
    scc = d.artifact(SCC)
    mc = d.artifact(MC)
    mcc = d.artifact(MCC)

    # K = 1 uses the original variance model. The other columns hold total genetic variance fixed.
    scc_population = scc.get("population")
    mc_population = mc.get("population")
    mcc_population = mcc.get("population")
    assert scc_population == "complete_case", scc_population
    assert mc_population == "all_200_loci", mc_population
    assert mcc_population == "complete_case_all3ok", mcc_population
    assert mc.get("schema_version") == mcc.get("schema_version")

    # Both campaigns passed their gate under both exclusion policies; the figure
    # shows the evidence behind that, so a flipped verdict must break the build.
    for art in (sc, scc, mc, mcc):
        assert art.get("verdict") == "PASS", art.relpath

    # Read from all four artifacts and checked equal. They are the reason colour
    # is a count: the two metrics are not on a common scale, so their |delta|
    # values cannot share a colour axis.
    sc_delta_coverage = sc.get("thresholds_verbatim.delta_coverage")
    sc_delta_fdr = sc.get("thresholds_verbatim.delta_fdr")
    assert scc.get("thresholds_verbatim.delta_coverage") == sc_delta_coverage
    assert scc.get("thresholds_verbatim.delta_fdr") == sc_delta_fdr
    assert mc.get("thresholds.delta_coverage") == sc_delta_coverage == 0.05
    assert mc.get("thresholds.delta_fdr") == sc_delta_fdr == 0.1
    assert mcc.get("thresholds.delta_coverage") == sc_delta_coverage
    assert mcc.get("thresholds.delta_fdr") == sc_delta_fdr
    assert sc_delta_coverage != sc_delta_fdr, "the two metrics share a threshold"
    sc_bh_q = sc.get("bh_q")
    assert scc.get("bh_q") == sc_bh_q
    sc_fdr_level = sc.get("pip_level_for_fdr")
    assert scc.get("pip_level_for_fdr") == sc_fdr_level
    assert mc.get("thresholds.fdr_pip_level") == sc_fdr_level
    assert mcc.get("thresholds.fdr_pip_level") == sc_fdr_level

    sc_tests = sc.get_records("tests", SC_FIELDS)
    scc_tests = scc.get_records("tests", SC_FIELDS)
    mc_tests = mc.get_records("all_tests", MC_FIELDS)
    mcc_tests = mcc.get_records("all_tests", MC_FIELDS)
    assert len(sc_tests) == sc.get("n_tests") == 72
    assert len(scc_tests) == scc.get("n_tests") == 72
    assert len(mc_tests) == mc.get("n_tests") == 216
    assert len(mcc_tests) == mcc.get("n_tests") == 216

    # The pair orderings are reversed between campaigns and are left that way. No
    # mapping from one naming onto the other is constructed anywhere in this
    # script, because constructing one is the first step of plotting a signed
    # delta across both campaigns.
    sc_pairs = sorted({r["pair"] for r in sc_tests})
    mc_pairs = sorted({r["pair"] for r in mc_tests})
    assert sc_pairs == ["susie_inf-vs-rsparsepro", "susie_rss-vs-rsparsepro",
                        "susie_rss-vs-susie_inf"], sc_pairs
    assert mc_pairs == ["rsparsepro|susie_inf", "rsparsepro|susie_rss",
                        "susie_inf|susie_rss"], mc_pairs
    assert not set(sc_pairs) & set(mc_pairs)
    # A complete-case artifact keeps its own campaign's naming.
    assert sorted({r["pair"] for r in scc_tests}) == sc_pairs
    assert sorted({r["pair"] for r in mcc_tests}) == mc_pairs
    # The pair *names* share nothing; the three methods behind them are the same
    # three. Establishing that from the read names is as far as the two namings
    # are ever brought together here -- no pair-to-pair mapping is built.
    methods = sorted({m for p in sc_pairs for m in p.split("-vs-")})
    assert methods == sorted({m for p in mc_pairs for m in p.split("|")})
    assert methods == ["rsparsepro", "susie_inf", "susie_rss"], methods

    ld_order = mc.get_list("descriptive_recovery_spread.across_ld_tier.levels")
    k_order_raw = mc.get_list("descriptive_recovery_spread.across_K.levels")
    assert ld_order == ["in_sample", "1000g_eur", "1000g_mixed"], ld_order
    assert set(ld_order) == set(LD_PLAIN), sorted(set(ld_order) ^ set(LD_PLAIN))
    k_order = [int(k) for k in k_order_raw]
    assert k_order == [2, 3, 5], k_order

    tau_order = d.derived(
        "tau2_levels_summed",
        sorted({float(r["tau2_factor"]) for r in sc_tests + mc_tests}),
        "ascending numeric sort of the distinct `tau2_factor` values read from "
        "the test records; none of the four artifacts records an ordered tau^2 "
        "level list, unlike ld_tier and K, which are read from "
        "`descriptive_recovery_spread`. These are the levels this figure SUMS "
        "over -- they are not an axis of the drawn grid.",
    )
    assert tau_order == [0.0, 0.5, 2.0, 5.0], tau_order
    assert len(tau_order) == TAU_LEVELS

    # All four artifacts must span the same factor levels, or the squares are not
    # comparable position by position and the two sensitivities are not
    # comparable to their primaries.
    for records in (sc_tests, scc_tests, mc_tests, mcc_tests):
        assert sorted({r["ld_tier"] for r in records}) == sorted(ld_order)
        assert sorted({float(r["tau2_factor"]) for r in records}) == tau_order
    assert sorted({int(r["K"]) for r in mc_tests}) == k_order
    assert sorted({int(r["K"]) for r in mcc_tests}) == k_order

    sc_cells = _tally(sc_tests, "cell_key")
    scc_cells = _tally(scc_tests, "cell_key")
    mc_cells = _tally(mc_tests, "cell")
    mcc_cells = _tally(mcc_tests, "cell")
    assert len(sc_cells) == sc.get("n_cells") == 12
    assert len(scc_cells) == scc.get("n_cells") == 12
    assert len(mc_cells) == len(mcc_cells) == 36
    assert set(sc_cells) == set(scc_cells)
    assert set(mc_cells) == set(mcc_cells)

    # Each test record carries its own factor levels *and* a cell key that encodes
    # them. Cross-check the two against each other: if a cell key ever stops
    # agreeing with the fields it names, the grid this figure draws is wrong.
    for r in sc_tests + scc_tests:
        assert r["cell_key"] == f"{r['ld_tier']}|tau2x{float(r['tau2_factor']):g}"
    for r in mc_tests + mcc_tests:
        assert r["cell"] == (
            f"K={int(r['K'])}|ld={r['ld_tier']}|tau2f={float(r['tau2_factor']):g}"
        )

    mc_loci = sorted({r["n_paired_loci"] for r in mc_tests})
    mcc_loci = sorted({r["n_paired_loci"] for r in mcc_tests})
    sc_loci = sorted({
        art.get(f"per_cell_metrics.{quote_key(cell)}.{method}.n_loci")
        for art, cells in ((sc, sc_cells), (scc, scc_cells))
        for cell in sorted(cells)
        for method in methods
    })
    assert sc_loci == mc_loci == mcc_loci == [200], (sc_loci, mc_loci, mcc_loci)

    # This is the operation the figure exists to perform, so it is registered as
    # derived and the per-cell counts it sums are registered beside it. Nothing
    # is averaged: four cells of six tests become one square of 24, and the
    # sidecar carries the square while the derived block carries both.
    sc_cell_counts = d.derived(
        "stress_cell.single_causal.n_significant",
        {k: v["n_significant"] for k, v in sorted(sc_cells.items())},
        "per stress cell, the number of the six `tests[].significant_divergence` "
        "flags that are true; grouped by `tests[].cell_key`. The flag is read as "
        "recorded and never recomputed from p / bh_reject / over_threshold.",
    )
    scc_cell_counts = d.derived(
        "stress_cell.single_causal.complete_case_n_significant",
        {k: v["n_significant"] for k, v in sorted(scc_cells.items())},
        "the same count over the single-causal complete-case artifact, whose "
        f"`population` is '{scc_population}'",
    )
    mc_cell_counts = d.derived(
        "stress_cell.multi_causal.n_significant",
        {k: v["n_significant"] for k, v in sorted(mc_cells.items())},
        "per stress cell, the number of the six "
        "`all_tests[].significant_divergence` flags that are true; grouped by "
        "`all_tests[].cell`.",
    )
    mcc_cell_counts = d.derived(
        "stress_cell.multi_causal.complete_case_n_significant",
        {k: v["n_significant"] for k, v in sorted(mcc_cells.items())},
        "the same count over the multi-causal complete-case artifact, whose "
        "exclusion policy is `complete_case_all3ok` rather than "
        "`availability_conditional`.",
    )

    def collapse_sc(counts: dict[str, int]) -> dict[str, int]:
        return {
            ld: sum(counts[f"{ld}|tau2x{t:g}"] for t in tau_order)
            for ld in ld_order
        }

    def collapse_mc(counts: dict[str, int]) -> dict[tuple[int, str], int]:
        return {
            (k, ld): sum(counts[f"K={k}|ld={ld}|tau2f={t:g}"] for t in tau_order)
            for k in k_order for ld in ld_order
        }

    sc_squares = d.derived(
        "square.single_causal.n_significant",
        collapse_sc(sc_cell_counts),
        f"per LD tier, the sum of `stress_cell.single_causal.n_significant` over "
        f"the {TAU_LEVELS} polygenic-background levels {tau_order}. Each square "
        f"therefore aggregates {TESTS_PER_SQUARE} tests.",
    )
    scc_squares = d.derived(
        "square.single_causal.complete_case_n_significant",
        collapse_sc(scc_cell_counts),
        "the same sum over the single-causal complete-case counts",
    )
    mc_squares = d.derived(
        "square.multi_causal.n_significant",
        {f"K={k}|{ld}": v for (k, ld), v in collapse_mc(mc_cell_counts).items()},
        f"per (K, LD tier), the sum of "
        f"`stress_cell.multi_causal.n_significant` over the {TAU_LEVELS} "
        f"polygenic-background levels; {TESTS_PER_SQUARE} tests per square",
    )
    mcc_squares = d.derived(
        "square.multi_causal.complete_case_n_significant",
        {f"K={k}|{ld}": v for (k, ld), v in collapse_mc(mcc_cell_counts).items()},
        "the same sum over the multi-causal complete-case counts",
    )

    # Reconcile each aggregate with the cell counts recorded by its evaluator.
    sc_total = d.derived(
        "single_causal.n_significant_total", sum(sc_squares.values()),
        "sum over the three squares of square.single_causal.n_significant. "
        "Neither single-causal artifact records an `n_significant` scalar to "
        "check this against -- unlike the multi-causal pair -- so only the "
        "divergent-cell set below is independently reconciled.",
    )
    scc_total = d.derived(
        "single_causal.complete_case_n_significant_total", sum(scc_squares.values()),
        "the same total under the complete-case policy; likewise reconciled only "
        "through the divergent-cell set",
    )
    assert sc_total == sum(sc_cell_counts.values())
    assert scc_total == sum(scc_cell_counts.values())

    sc_divergent = d.derived(
        "single_causal.divergent_stress_cells",
        sorted(k for k, v in sc_cell_counts.items() if v > 0),
        "stress cells (before the tau^2 sum) with at least one significant "
        "divergence, i.e. a non-zero count",
    )
    scc_divergent = d.derived(
        "single_causal.complete_case_divergent_stress_cells",
        sorted(k for k, v in scc_cell_counts.items() if v > 0),
        "the same, over the single-causal complete-case artifact",
    )
    for counts_divergent, art, path in (
        (sc_divergent, sc, SC), (scc_divergent, scc, SCC),
    ):
        assert sorted(art.get_list("diverging_cells")) == counts_divergent, path
        assert len(counts_divergent) == art.get("n_diverging_cells") == 8, path
    # The exclusion policy moves one count but not which cells diverge at all.
    assert sc_divergent == scc_divergent

    mc_total = d.derived(
        "multi_causal.n_significant_total", sum(mc_squares.values()),
        "sum over the nine squares of square.multi_causal.n_significant; "
        "reconciled against the artifact's own `n_significant`",
    )
    assert mc_total == mc.get("n_significant") == 147, mc_total
    assert len([k for k, v in mc_cell_counts.items() if v > 0]) == mc.get(
        "n_divergent_cells") == 36

    mcc_total = d.derived(
        "multi_causal.complete_case_n_significant_total", sum(mcc_squares.values()),
        "sum over the nine squares of "
        "square.multi_causal.complete_case_n_significant; reconciled against the "
        "complete-case artifact's own `n_significant` and against the copy of it "
        "carried in the primary artifact's `complete_case_sensitivity` block",
    )
    assert mcc_total == mcc.get("n_significant") == 146, mcc_total
    assert mcc_total == mc.get("complete_case_sensitivity.n_significant")
    assert len([k for k, v in mcc_cell_counts.items() if v > 0]) == mcc.get(
        "n_divergent_cells") == 36
    assert mc.get("complete_case_sensitivity.n_divergent_cells") == 36
    assert mc.get("complete_case_sensitivity.verdict") == "PASS"

    # The justification for collapsing the axis is that it is inert, and that is
    # measured here rather than asserted: the largest spread across the four
    # background levels, within any stress cell of either campaign.
    def max_spread(counts, keys) -> int:
        return max(
            max(counts[k] for k in group) - min(counts[k] for k in group)
            for group in keys
        )

    tau_spread = d.derived(
        "max_count_spread_across_tau2_levels",
        max(
            max_spread(sc_cell_counts,
                       [[f"{ld}|tau2x{t:g}" for t in tau_order] for ld in ld_order]),
            max_spread(mc_cell_counts,
                       [[f"K={k}|ld={ld}|tau2f={t:g}" for t in tau_order]
                        for k in k_order for ld in ld_order]),
        ),
        "the largest range of the per-cell significant-test count across the four "
        "polygenic-background levels, over every LD tier and every K in both "
        "campaigns. This is the quantity the collapse costs, and it is measured "
        "here rather than assumed.",
    )
    assert tau_spread <= 1, (
        f"the polygenic-background factor now moves the divergence count by "
        f"{tau_spread}; summing over it is no longer defensible and the caption "
        f"saying the axis is inert is stale"
    )

    # It moves one test in each campaign, and in opposite directions: the
    # single-causal grid gains a divergence, the multi-causal grid loses one. Both
    # are `fdr` tests sitting on the 0.1 bar. Neither is stable under the policy,
    # so both are marked.
    sc_differing = d.derived(
        "single_causal.squares_differing_under_complete_case",
        sorted(k for k in sc_squares if sc_squares[k] != scc_squares[k]),
        "LD tiers where square.single_causal.n_significant and its complete-case "
        "counterpart disagree",
    )
    mc_differing = d.derived(
        "multi_causal.squares_differing_under_complete_case",
        sorted(k for k in mc_squares if mc_squares[k] != mcc_squares[k]),
        "(K, LD tier) squares where square.multi_causal.n_significant and its "
        "complete-case counterpart disagree",
    )
    assert scc_total - sc_total == 1, (sc_total, scc_total)
    assert mc_total - mcc_total == 1, (mc_total, mcc_total)
    assert len(sc_differing) == len(mc_differing) == 1

    n_instances_total = mc.get("exclusions.n_instances_total")
    n_all3_ok = mc.get("exclusions.n_instances_all3_methods_ok")
    n_dropped = mc.get("exclusions.n_instances_dropped_by_complete_case")
    mc_policy = mc.get("exclusions.policy")
    mcc_policy = mcc.get("exclusions.policy")
    assert mcc.get("exclusions.n_instances_total") == n_instances_total
    assert mcc.get("exclusions.n_instances_all3_methods_ok") == n_all3_ok
    assert mcc.get("exclusions.n_instances_dropped_by_complete_case") == n_dropped
    assert n_all3_ok + n_dropped == n_instances_total
    assert mc_policy == "availability_conditional"
    assert mcc_policy == "complete_case_all3ok"
    d.derived(
        "complete_case_dropped_share",
        n_dropped / n_instances_total,
        "exclusions.n_instances_dropped_by_complete_case / "
        "exclusions.n_instances_total, multi-causal campaign only -- neither "
        "single-causal artifact carries an `exclusions` block",
    )

    # Draw
    cmap = mpl.colormaps[_style.SEQUENTIAL]
    # Continuous over the attainable range 0-24. Discrete bands were right when a
    # square held six tests and every level was distinguishable; at 25 levels the
    # bands are narrower than the eye resolves and the colorbar becomes a stripe,
    # so the count is carried by the printed numeral and colour is the gradient.
    norm = mpl.colors.Normalize(vmin=0, vmax=TESTS_PER_SQUARE)

    # width_ratios: the single-causal column is one square wide, the multi-causal
    # block is three, and the spacer keeps the two campaigns visibly apart -- they
    # are different experiments and must not read as one four-wide grid.
    fig, axes = _style.figure(
        width="single", height=HEIGHT_IN, ncols=4,
        gridspec_kw={"width_ratios": [1, 0.42, 3, 0.20]},
    )
    ax_sc, spacer, ax_mc, cax = axes
    spacer.remove()

    def draw(ax, grid, xticklabels, show_y: bool):
        im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", origin="upper")
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels)
        ax.set_yticks(range(len(ld_order)))
        ax.set_yticklabels([LD_PLAIN[ld] for ld in ld_order] if show_y else [])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, len(xticklabels)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ld_order)), minor=True)
        ax.grid(which="minor", color=CELL_SEPARATOR, linewidth=0.5)
        ax.set_axisbelow(False)
        # No tick marks: the labels sit against the squares they name, and a tick
        # mark between the two grids reads as a stray separator.
        ax.tick_params(which="both", length=0)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = int(grid[i, j])
                ax.text(j, i, str(v), ha="center", va="center",
                        color=_ink(cmap(norm(v))))
        return im

    grid_sc = np.array([[sc_squares[ld]] for ld in ld_order], dtype=int)
    grid_mc = np.array(
        [[mc_squares[f"K={k}|{ld}"] for k in k_order] for ld in ld_order],
        dtype=int,
    )

    im = draw(ax_sc, grid_sc, [str(SC_K_LABEL)], show_y=True)
    draw(ax_mc, grid_mc, [str(k) for k in k_order], show_y=False)
    ax_sc.set_title("one", pad=3)
    ax_mc.set_title("two or more", pad=3)
    ax_sc.set_ylabel("LD reference given\nto the fine-mapper")

    # One x label under both grids. The two campaigns share the quantity on that
    # axis -- how many causal variants were simulated -- while remaining separate
    # experiments, which is what the two titles and the gap say.
    fig.supxlabel("causal variants simulated per locus", fontsize=8)

    # Mark counts that change when all methods must have completed.
    def mark(ax, col: int, ld: str) -> None:
        ax.plot(
            [col + 0.30], [ld_order.index(ld) - 0.30],
            marker="o", linestyle="none", markersize=3.0,
            markerfacecolor=GLYPH_FACE, markeredgecolor=GLYPH_EDGE,
            markeredgewidth=0.7,
        )

    for ld in sc_differing:
        mark(ax_sc, 0, ld)
    for key in mc_differing:
        k, ld = key.split("|")
        mark(ax_mc, k_order.index(int(k.removeprefix("K="))), ld)

    cbar = fig.colorbar(im, cax=cax, ticks=[0, 6, 12, 18, TESTS_PER_SQUARE])
    cbar.set_label(f"tests finding a difference (of {TESTS_PER_SQUARE})")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(which="both", length=0)


    offenders = _style.check_min_font_size(fig)
    assert not offenders, offenders
    _style.save(fig, "fig02")

    # Sidecar: one row per drawn square
    tau_summed = ";".join(f"{t:g}" for t in tau_order)
    rows: list[dict[str, object]] = []
    for ld in ld_order:
        rows.append({
            "campaign": SC_CAMPAIGN,
            "K": SC_K_LABEL,
            "ld_tier": ld,
            "ld_tier_plain": LD_PLAIN[ld],
            "tau2_levels_summed": tau_summed,
            "n_significant": sc_squares[ld],
            "n_tests_in_square": TESTS_PER_SQUARE,
            "complete_case_n_significant": scc_squares[ld],
            "differs_under_complete_case": ld in sc_differing,
        })
    for k in k_order:
        for ld in ld_order:
            key = f"K={k}|{ld}"
            rows.append({
                "campaign": f"multi-causal, {mc_population}",
                "K": k,
                "ld_tier": ld,
                "ld_tier_plain": LD_PLAIN[ld],
                "tau2_levels_summed": tau_summed,
                "n_significant": mc_squares[key],
                "n_tests_in_square": TESTS_PER_SQUARE,
                "complete_case_n_significant": mcc_squares[key],
                "differs_under_complete_case": key in mc_differing,
            })

    assert len(rows) == 12, len(rows)
    for row in rows:
        assert set(row) == set(COLUMNS), sorted(set(row) ^ set(COLUMNS))

    notes = ['Each square aggregates 24 tests. Rings indicate a change under complete-case analysis.']
    d.finish(rows=rows, fieldnames=COLUMNS, notes=notes)


if __name__ == "__main__":
    main()
