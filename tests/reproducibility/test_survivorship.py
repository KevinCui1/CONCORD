"""Tests for the complete-case (symmetric-drop) survivorship helpers (audit/survivorship.py)."""

from __future__ import annotations

import polars as pl
import pytest

from concord.audit.survivorship import complete_case_subset, survivorship_summary


def _df():
    # 3 instances. inst A: all 3 methods; inst B: 2 methods (susie_rss dropped); inst C: 1 method.
    rows = []
    for m in ["susie_rss", "susie_inf", "rsparsepro"]:
        rows.append({"cell_hash": "A", "rep": 0, "method": m, "y": 1, "chrom": 1})
    for m in ["susie_inf", "rsparsepro"]:
        rows.append({"cell_hash": "B", "rep": 0, "method": m, "y": 0, "chrom": 2})
    rows.append({"cell_hash": "C", "rep": 0, "method": "rsparsepro", "y": 1, "chrom": 3})
    return pl.DataFrame(rows)


def test_complete_case_keeps_only_full_instances():
    df = _df()
    sub = complete_case_subset(df)
    # only instance A has all three methods
    keys = set((sub["cell_hash"].cast(str) + "|" + sub["rep"].cast(str)).to_list())
    assert keys == {"A|0"}
    assert sub.height == 3                                  # A's three method rows
    assert "_inst" not in sub.columns                       # helper column dropped


def test_survivorship_summary_counts():
    s = survivorship_summary(_df())
    assert s["n_instances"] == 3
    assert s["n_complete_case_instances"] == 1
    assert abs(s["complete_case_fraction"] - 1 / 3) < 1e-9
    assert s["n_method_rows"] == {"rsparsepro": 3, "susie_inf": 2, "susie_rss": 1}
    # methods-per-instance histogram: one instance each with 3, 2, 1 methods
    assert s["methods_per_instance_hist"] == {"1": 1, "2": 1, "3": 1}


def test_expected_method_absence_and_duplicate_rows_fail_loudly():
    with pytest.raises(ValueError, match="method set mismatch"):
        survivorship_summary(_df().filter(pl.col("method") != "susie_rss"))
    with pytest.raises(ValueError, match="duplicate"):
        survivorship_summary(pl.concat([_df(), _df().head(1)]))
