"""Compute raw and diagnostic-adjusted recovery scores for comparison with trust."""

from __future__ import annotations

import numpy as np
import polars as pl

# SLALOM flags a locus "suspicious" when its summary stats deviate from the LD reference; we operationalize
# it with the existing DENTIST-S outlier count (variants with DENTIST-S p<1e-4), the same statistic SLALOM
# is built on (Kanai et al. 2022). A locus with ≥1 such outlier is suspicious.
SLALOM_OUTLIER_MIN = 1


def raw_pip(df: pl.DataFrame) -> np.ndarray:
    """Use the maximum PIP as the recovery score."""
    return df["top_pip"].to_numpy().astype(float)


def good_cs_pip(df: pl.DataFrame) -> np.ndarray:
    """Weight the maximum PIP by the credible-set quality indicator."""
    pip = df["top_pip"].to_numpy().astype(float)
    good = df["top_in_good_cs"].to_numpy().astype(bool)
    return np.where(good, pip, 0.0)


def slalom_zeroed_pip(df: pl.DataFrame) -> np.ndarray:
    """Set the maximum PIP to zero for loci flagged by the SLALOM rule."""
    pip = df["top_pip"].to_numpy().astype(float)
    suspicious = df["n_dentist_outliers"].to_numpy().astype(float) >= SLALOM_OUTLIER_MIN
    return np.where(suspicious, 0.0, pip)


def all_baselines(df: pl.DataFrame) -> dict[str, np.ndarray]:
 """Return the configured baseline panel as {name: trust-score array}."""
 return {"raw_pip": raw_pip(df), "good_cs_pip": good_cs_pip(df),
 "slalom_zeroed": slalom_zeroed_pip(df)}
