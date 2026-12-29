from __future__ import annotations

import types

import numpy as np
import polars as pl

from analysis.realdata import run_realdata as rr
from concord.models import MANIFEST, RESOLVE_ARTIFACT, TRUST_ARTIFACT
from analysis.realdata.evaluate_g5 import _real_trust_X, _sha256
from concord.trust.concord_trust import design_columns


def test_chrom_of():
    assert rr._chrom_of("chr1_8000001_11000001") == 1
    assert rr._chrom_of("chr22_1_3000001") == 22


def test_cs_summary_counts_sets_and_variants():
    fake = types.SimpleNamespace(credible_sets=[
        types.SimpleNamespace(indices=np.array([1, 2, 3])),
        types.SimpleNamespace(indices=np.array([7])),
    ])
    assert rr._cs_summary(fake) == (2, 4)
    empty = types.SimpleNamespace(credible_sets=[])
    assert rr._cs_summary(empty) == (0, 0)


def test_constants_contract():
    assert rr.LD_TIERS == ("ukbb_highoverlap", "1000g_eur")
    assert set(rr.METHODS) == {"susie_rss", "susie_inf", "rsparsepro"}
    assert rr.RFR_N_TARGET == 100_000.0
    assert rr.MIN_MATCH >= 1


def test_chunk_loci_disjoint_and_exhaustive():
    loci = list(range(200))
    k = 5
    chunks = [rr._chunk_loci(loci, i, k) for i in range(k)]
    # exhaustive (every locus appears) and disjoint (no locus twice)
    seen = [x for c in chunks for x in c]
    assert sorted(seen) == loci
    assert len(seen) == len(set(seen))
    # strided balance: chunk sizes differ by at most 1
    sizes = [len(c) for c in chunks]
    assert max(sizes) - min(sizes) <= 1


def test_real_trust_design_matches_trained_column_order():
    feat_names = ["lead_z", "z_gap"]
    methods = ["rsparsepro", "susie_inf", "susie_rss"]
    rows = pl.DataFrame({
        "lead_z": [6.0, 7.0], "z_gap": [1.0, 2.0],
        "top_pip": [0.4, 0.9], "method": ["susie_rss", "susie_inf"],
    })
    X = _real_trust_X(rows, feat_names, methods)
    cols = design_columns(feat_names, methods)
    assert X.shape == (2, len(cols))
    # features block first, then top_pip, then sorted method one-hot
    assert np.allclose(X[:, :2], [[6.0, 1.0], [7.0, 2.0]])
    assert np.allclose(X[:, 2], [0.4, 0.9])
    onehot = X[:, 3:]
    # row0 = susie_rss, row1 = susie_inf; sorted(methods)=[rsparsepro,susie_inf,susie_rss]
    assert np.allclose(onehot[0], [0, 0, 1])
    assert np.allclose(onehot[1], [0, 1, 0])


def test_g5_exact_artifacts_match_manifest():
    import json

    manifest = json.loads(MANIFEST.read_text())
    assert manifest["artifact_sha256"] == {
        TRUST_ARTIFACT.name: _sha256(TRUST_ARTIFACT),
        RESOLVE_ARTIFACT.name: _sha256(RESOLVE_ARTIFACT),
    }
    assert manifest["frozen_split"]["status_at_split_creation"] == "SEALED_NOT_EVALUATED"
    assert manifest["frozen_split"]["evaluation_event"].endswith("sealed_final_results.json")
