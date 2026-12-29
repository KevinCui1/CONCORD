"""Aggregate recovery and credible-set containment for Figure 3."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "data/derived/per_run_diagnostics.parquet"
DST = REPO_ROOT / "results/work/confidence_ladder.json"

METHOD = "susie_inf"

# (key, label, lower bound inclusive, upper bound exclusive); the last bin is the
# saturated stratum, top PIP exactly 1.0.
BINS = [
    ("lt_0.5", "< 0.5", 0.0, 0.5),
    ("0.5_0.9", "0.5-0.9", 0.5, 0.9),
    ("0.9_0.99", "0.9-0.99", 0.9, 0.99),
    ("0.99_1.0", "0.99-1.0", 0.99, 1.0),
    ("eq_1.0", "exactly 1.0", 1.0, None),
]


def _bin_expr() -> pl.Expr:
    expr = pl.when(pl.col("top_pip") < BINS[0][3]).then(pl.lit(BINS[0][0]))
    for key, _, _, hi in BINS[1:-1]:
        expr = expr.when(pl.col("top_pip") < hi).then(pl.lit(key))
    return expr.otherwise(pl.lit(BINS[-1][0])).alias("bin")


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"{SRC} not found. Run analysis/saturation/diagnostics.py first.")
    df = pl.read_parquet(SRC)
    runs = df.filter((pl.col("method") == METHOD) & (pl.col("status") == "ok"))

    agg = (
        runs.with_columns(_bin_expr())
        .group_by("bin")
        .agg(
            pl.len().alias("n"),
            pl.col("y").mean().alias("recovery"),
            pl.col("causal_in_cs95").mean().alias("causal_in_cs95"),
            pl.col("pip_sum").median().alias("median_pip_sum"),
        )
    )
    by_key = {r["bin"]: r for r in agg.to_dicts()}

    payload = {
        "scope": {
            "question": (
                "Conditional on the confidence SuSiE-inf reports, how often is its "
                "top-ranked variant the planted causal variant, and how often does "
                "its reported 95% credible set contain it?"
            ),
            "source_parquet": str(SRC.relative_to(REPO_ROOT)),
            "population": "frozen 160-locus development partition",
            "method": METHOD,
            "n_rows_all_methods": df.height,
            "n_rows_method_completed": runs.height,
            "completion_filter": "status == 'ok'",
            "recovery_definition": (
                "argmax-PIP variant equals the planted causal variant, ties broken "
                "by lowest variant index"
            ),
        },
        "bins": [
            {
                "key": key,
                "label": label,
                "top_pip_lo": lo,
                "top_pip_hi": hi,
                "n": int(by_key[key]["n"]),
                "recovery": float(by_key[key]["recovery"]),
                "causal_in_cs95": float(by_key[key]["causal_in_cs95"]),
                "median_pip_sum": float(by_key[key]["median_pip_sum"]),
            }
            for key, label, lo, hi in BINS
        ],
    }

    total = sum(b["n"] for b in payload["bins"])
    if total != runs.height:
        raise AssertionError(f"bin counts sum to {total}, expected {runs.height}")

    DST.parent.mkdir(parents=True, exist_ok=True)
    with open(DST, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {DST.relative_to(REPO_ROOT)} ({runs.height} completed {METHOD} runs)")


if __name__ == "__main__":
    main()
