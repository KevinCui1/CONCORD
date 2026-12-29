"""Method-specific recovery in simulations and prevalence in the Pan-UKBB probe."""

from pathlib import Path
import json

import polars as pl
from sklearn.metrics import roc_auc_score

from analysis.saturation.heldout import OUT

DIAGNOSTICS = Path("data/derived/per_run_diagnostics.parquet")
REAL = Path("results/realdata/realdata_predictions.parquet")


def recovery(rows, keys):
    return (
        rows.group_by(keys)
        .agg(
            pl.len().alias("n"),
            pl.col("y").mean().alias("recovery"),
            pl.col("causal_in_cs95").mean().alias("containment"),
            pl.col("pip_sum").median().alias("median_mass"),
        )
        .sort(keys)
        .to_dicts()
    )


def prevalence(rows, keys):
    return (
        rows.group_by(keys)
        .agg(pl.len().alias("n"), (pl.col("top_pip") == 1.0).sum().alias("n_exact_one"))
        .sort(keys)
        .to_dicts()
    )


def probe(rows):
    high = rows.filter(
        (pl.col("ld_tier") == "ukbb_highoverlap") & (pl.col("rfr_top_pip_full") >= 0.9)
    )
    return {
        "rows": rows.height,
        "by_method": prevalence(rows, ["method"]),
        "by_tier": prevalence(rows, ["method", "ld_tier"]),
        "high_pip_calls": high.height,
        "retention_auroc_average_ranks": {
            name: float(roc_auc_score(high["rfr_retained_p90"], high[name]))
            for name in ("trust_score", "resolvability")
        },
    }


def summarize():
    dev = pl.read_parquet(DIAGNOSTICS).filter(pl.col("status") == "ok")
    dev = dev.with_columns((pl.col("top_pip") == 1.0).alias("exact_one"))
    inf = dev.filter(pl.col("method") == "susie_inf")
    sat = inf.filter(pl.col("exact_one"))
    real = pl.read_parquet(REAL)
    return {
        "development": {
            "by_method": recovery(dev, ["method", "exact_one"]),
            "by_tier": recovery(dev, ["method", "ld_tier", "exact_one"]),
            "susie_inf_saturated": {
                "median_ties": sat["n_tied_max_exact"].median(),
                "unique_max_fraction": (sat["n_tied_max_exact"] == 1).mean(),
                "causal_among_maxima": sat["causal_in_tied_exact"].mean(),
                "median_causal_rank": sat["causal_rank"].median(),
                "out_of_sample_fraction": (sat["ld_tier"] != "in_sample").mean(),
            },
            "susie_inf_stress": inf.group_by("ld_tier", "tau2_factor")
            .agg(
                pl.col("exact_one").mean().alias("fraction"),
                pl.col("causal_in_cs95").mean().alias("containment"),
            )
            .sort("ld_tier", "tau2_factor")
            .to_dicts(),
        },
        "pan_ukbb": {
            "trait_locus_units": real.select("trait", "prefix").unique().height,
            "loci": real["prefix"].n_unique(),
            "returned": probe(real),
            "converged_only": probe(real.filter(pl.col("converged"))),
        },
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summarize(), indent=2) + "\n")
