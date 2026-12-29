from __future__ import annotations

import json

import numpy as np
import pytest
import pandas as pd

from concord.harness.locus_bundle import (
    LocusBundle, read_locus_bundle, validate_locus_bundle, write_locus_bundle,
)
from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf
from workflow.cluster.campaign import build_campaign, canonical_sha256, validate_campaign
from concord.harness.ukbb_ld import LDBlock


def _bundle(seed=1):
    p = 8
    rng = np.random.default_rng(seed)
    R = synthetic_ld(p, rng)
    return LocusBundle(
        index=0, locus_id="chr1_x", chrom=np.ones(p, dtype=int), position=np.arange(10, 10 + p),
        a1=("A",) * p, a2=("C",) * p,
        variant_ids=tuple(f"1:{10+i}:A:C" for i in range(p)),
        maf_gen=synthetic_maf(p, rng), R_gen=R,
        R_fit_by_tier={"in_sample": R, "1000g_eur": synthetic_ld(p, np.random.default_rng(2)),
                       "1000g_mixed": synthetic_ld(p, np.random.default_rng(3))},
        source_provenance={"kind": "test"},
    )


def test_bundle_roundtrip_and_tamper_detection(tmp_path):
    path = write_locus_bundle(_bundle(), tmp_path / "bundle")
    loaded = read_locus_bundle(path)
    assert loaded.bundle_sha256 and loaded.variant_ids == _bundle().variant_ids
    with (path / "R_fit.1000g_eur.npy").open("ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        read_locus_bundle(path)


def test_bundle_validation_rejects_duplicate_ids_missing_tier_and_bad_maf():
    good = _bundle()
    with pytest.raises(ValueError, match="unique"):
        validate_locus_bundle(LocusBundle(**{**good.__dict__, "variant_ids": (good.variant_ids[0],) * 8}))
    with pytest.raises(ValueError, match="exactly"):
        validate_locus_bundle(LocusBundle(**{**good.__dict__, "R_fit_by_tier": {"in_sample": good.R_gen}}))
    bad_maf = good.maf_gen.copy(); bad_maf[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_locus_bundle(LocusBundle(**{**good.__dict__, "maf_gen": bad_maf}))
    bad_shape = dict(good.R_fit_by_tier); bad_shape["1000g_eur"] = np.eye(7)
    with pytest.raises(ValueError, match="shape"):
        validate_locus_bundle(LocusBundle(**{**good.__dict__, "R_fit_by_tier": bad_shape}))
    reversed_ids = tuple(reversed(good.variant_ids))
    with pytest.raises(ValueError, match="exactly encode"):
        validate_locus_bundle(LocusBundle(**{**good.__dict__, "variant_ids": reversed_ids}))


def test_bundle_refuses_nonidentical_overwrite(tmp_path):
    path = write_locus_bundle(_bundle(), tmp_path / "bundle")
    with pytest.raises(FileExistsError, match="non-identical"):
        write_locus_bundle(_bundle(seed=11), path)


def test_campaign_counts_and_frozen_requirements():
    ref = {"index": 0, "locus_id": "chr1_x", "bundle_sha256": "a" * 64,
           "relative_path": "locus=000", "role": "fit"}
    campaign = build_campaign(
        run_id="draft", purpose="test", run_type="unit", base_seed=1, n_reps=50,
        bundles=[ref], code_provenance={"source_release": "working-tree", "dirty": True},
    )
    assert campaign.document["expected"] == {
        "n_loci": 1, "cells_per_locus": 36, "n_cells": 36,
        "n_replicates": 1800, "method_results": 5400,
    }
    doc = dict(campaign.document); doc["state"] = "frozen"
    doc["campaign_sha256"] = canonical_sha256({k: v for k, v in doc.items() if k != "campaign_sha256"})
    with pytest.raises(ValueError, match="clean"):
        validate_campaign(doc)
    wrong = dict(campaign.document); wrong["expected"] = dict(wrong["expected"], n_cells=35)
    wrong["campaign_sha256"] = canonical_sha256({k: v for k, v in wrong.items()
                                                   if k != "campaign_sha256"})
    with pytest.raises(ValueError, match="expected counts"):
        validate_campaign(wrong)
    with pytest.raises(ValueError, match="at least one"):
        build_campaign(
            run_id="empty", purpose="test", run_type="unit", base_seed=1, n_reps=1,
            bundles=[], code_provenance={"source_release": "working-tree", "dirty": True},
        )
    with pytest.raises(ValueError, match="at least five"):
        build_campaign(
            run_id="bad-p", purpose="test", run_type="unit", base_seed=1, n_reps=1,
            bundles=[dict(ref, n_variants=4)],
            code_provenance={"source_release": "working-tree", "dirty": True},
        )


def test_draft_campaign_rejects_final_locus():
    with pytest.raises(PermissionError, match="final"):
        build_campaign(
            run_id="bad", purpose="test", run_type="unit", base_seed=1, n_reps=1,
            bundles=[{"index": 0, "locus_id": "sealed", "bundle_sha256": "b" * 64,
                      "relative_path": "locus=000", "role": "final"}],
            code_provenance={"source_release": "working-tree", "dirty": True},
        )


def test_real_loader_rejects_bad_kept_indices(tmp_path, monkeypatch):
    from concord.harness import locus_bundle as lb
    p = 6
    snps = pd.DataFrame({"CHR": [1] * p, "BP": range(10, 10 + p),
                          "A1": ["A"] * p, "A2": ["G"] * p})
    monkeypatch.setattr(lb, "window_block", lambda *a, **k: LDBlock(np.eye(p), snps, None, "chr1_x"))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"loci": [{"ld_id": "chr1_x", "role": "fit"}]}))
    oos = tmp_path / "oos"; oos.mkdir()
    (oos / "chr1_x.kept.json").write_text(json.dumps({"kept": [0, 1, 99]}))
    with pytest.raises(ValueError, match="outside"):
        lb.load_real_locus(
            {"prefix": "chr1_x", "chrom": 1, "bp_start": 10, "bp_end": 15}, index=0,
            ld_dir=tmp_path, oos_dir=oos, info_dir=tmp_path, frozen_split_path=split,
        )


def test_real_loader_rejects_final_role_before_data_access(tmp_path):
    from concord.harness.locus_bundle import load_real_locus
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"loci": [{"ld_id": "sealed", "role": "final"}]}))
    with pytest.raises(PermissionError, match="sealed"):
        load_real_locus(
            {"prefix": "sealed", "chrom": 1, "bp_start": 1, "bp_end": 2}, index=0,
            ld_dir=tmp_path, oos_dir=tmp_path, info_dir=tmp_path, frozen_split_path=split,
        )
