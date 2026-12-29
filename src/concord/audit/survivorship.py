"""Symmetric complete-case sensitivity for method-dependent completion.

The trust table contains successful method rows. Complete-case analyses retain only instances with
every evaluated method, ensuring identical method availability across retained comparisons.
"""

from __future__ import annotations

from collections import Counter

import polars as pl

EXPECTED_CORE_METHODS = ("rsparsepro", "susie_inf", "susie_rss")


def instance_key(df: pl.DataFrame) -> pl.Expr:
    """The ``cell_hash|rep`` instance key used across the target audit / resolve head."""
    return df["cell_hash"].cast(str) + "|" + df["rep"].cast(str)


def _validate_rows(df: pl.DataFrame, expected_methods) -> tuple[str, ...]:
    expected = tuple(sorted(str(m) for m in expected_methods))
    present = tuple(sorted(str(m) for m in df["method"].unique().to_list()))
    if present != expected:
        raise ValueError(f"core-method set mismatch: present={present}, expected={expected}")
    work = df.with_columns(instance_key(df).alias("_inst"))
    dup = (work.group_by(["_inst", "method"]).len().filter(pl.col("len") != 1))
    if dup.height:
        raise ValueError(f"duplicate method/instance rows detected ({dup.height} pairs)")
    return expected


def survivorship_summary(df: pl.DataFrame, expected_methods=EXPECTED_CORE_METHODS) -> dict:
    """Per-method retained-row counts + the methods-per-instance histogram."""
    methods = list(_validate_rows(df, expected_methods))
    counts = df.group_by("method").len().sort("method")
    n_method_rows = dict(zip(counts["method"].to_list(), counts["len"].to_list()))
    work = df.with_columns(instance_key(df).alias("_inst"))
    per_inst = work.group_by("_inst").agg(pl.col("method").n_unique().alias("k"))
    hist = Counter(per_inst["k"].to_list())
    n_inst = int(per_inst.height)
    n_complete = int((per_inst["k"] == len(methods)).sum())
    # Explicit method/cell/locus completion summaries. These quantify both the training-distribution
    # shift and the evaluation estimand induced by method-dependent non-completion.
    def _by(unit: str) -> list[dict]:
        inst = [unit, "cell_hash", "rep"] if unit == "ld_id" else [unit, "rep"]
        totals = (work.select(inst).unique().group_by(unit).len().rename({"len": "n_instances"}))
        rows = (work.group_by([unit, "method"]).len().rename({"len": "n_completed"})
                .join(totals, on=unit, how="left")
                .with_columns((pl.col("n_completed") / pl.col("n_instances")).alias("fraction"))
                .sort([unit, "method"]))
        grouped = rows.group_by(unit, maintain_order=True).agg(
            pl.struct(["method", "n_completed", "n_instances", "fraction"]).alias("methods"))
        return grouped.to_dicts()

    all_base = float(df["y"].mean()) if "y" in df.columns and df.height else None
    result = {
        "methods": methods,
        "n_method_rows": n_method_rows,
        "n_instances": n_inst,
        "n_complete_case_instances": n_complete,
        "complete_case_fraction": (n_complete / n_inst) if n_inst else None,
        "methods_per_instance_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "completion_by_method": {
            m: {"n_completed": int(n_method_rows.get(m, 0)), "fraction_of_instances":
                (int(n_method_rows.get(m, 0)) / n_inst if n_inst else None)} for m in methods},
        "completion_by_cell": _by("cell_hash") if "cell_hash" in df.columns else [],
        "completion_by_locus": _by("ld_id") if "ld_id" in df.columns else [],
        "training_distribution": {"availability_conditional_rows": int(df.height),
                                  "availability_conditional_positive_rate": all_base},
        "evaluation_estimands": {
            "primary": "procedure-level OOF on availability-conditional rows",
            "complete_case_sensitivity": "procedure retrained and reevaluated on all-method-complete instances",
            "fixed_procedure_subset": "not estimated by the complete-case retraining sensitivity",
            "exact_artifact_subset": "not estimated; sealed final evaluation required",
        },
    }
    return result


def complete_case_subset(df: pl.DataFrame, expected_methods=EXPECTED_CORE_METHODS) -> pl.DataFrame:
    """Return the rows of instances for which ALL evaluated core methods are present (all succeeded)."""
    methods = _validate_rows(df, expected_methods)
    k = len(methods)
    work = df.with_columns(instance_key(df).alias("_inst"))
    good = (work.group_by("_inst")
            .agg(pl.col("method").n_unique().alias("_k"))
            .filter(pl.col("_k") == k)["_inst"])
    return work.join(good.to_frame(), on="_inst", how="semi").drop("_inst")
