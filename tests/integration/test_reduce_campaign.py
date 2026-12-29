from __future__ import annotations

import json
import numpy as np

from concord.harness.locus_bundle import LocusBundle, read_locus_bundle, write_locus_bundle
from workflow.cluster.campaign import build_campaign
from workflow.cluster.reduce_campaign import reduce_campaign
from workflow.cluster.run_locus import run_locus_grid
from concord.harness.locus_bundle import sha256_file
from concord.methods.base import FineMapResult


class _Fake:
    @staticmethod
    def run(z, R, n, maf=None):
        return FineMapResult(method="fake", pip=np.full(len(z), 1 / len(z)), status="ok", converged=True)


def _setup(tmp_path, *, run=True):
    p = 8
    R = np.ones((p, p), dtype=float)
    ids = tuple(f"1:{i+1}:A:G" for i in range(p))
    raw = LocusBundle(
        index=0, locus_id="chrR", chrom=np.ones(p, dtype=int), position=np.arange(1, p + 1),
        a1=("A",) * p, a2=("G",) * p, variant_ids=ids, maf_gen=np.full(p, 0.2), R_gen=R,
        R_fit_by_tier={"in_sample": R, "1000g_eur": R, "1000g_mixed": R},
        source_provenance={"kind": "test"},
    )
    bundle_root = tmp_path / "bundles"
    bundle = read_locus_bundle(write_locus_bundle(raw, bundle_root / "locus=000"))
    campaign = build_campaign(
        run_id="reduce", purpose="test", run_type="unit", base_seed=17, n_reps=1,
        bundles=[{"index": 0, "locus_id": "chrR", "bundle_sha256": bundle.bundle_sha256,
                  "relative_path": "locus=000", "role": "fit"}],
        code_provenance={"source_release": "working-tree", "dirty": True},
    )
    output_root = tmp_path / "output"
    if run:
        methods = {name: _Fake for name in campaign.document["methods"]}
        run_locus_grid(output_root / "concord" / campaign.run_id / "locus=000",
                       bundle, campaign, methods=methods)
    return bundle_root, output_root, campaign


def test_reducer_complete_counts_and_fallback_strata(tmp_path):
    bundle_root, output_root, campaign = _setup(tmp_path)
    report = reduce_campaign(campaign, bundle_root=bundle_root, output_root=output_root)
    assert report["status"] == "complete"
    assert report["observed"] == {
        "n_loci": 1, "n_cells": 36, "n_replicates": 36, "method_results": 108,
    }
    assert report["headline_metrics_allowed"] is True
    assert sum(report["replicate_strata"].values()) == 36
    assert report["fallback_replicates"] > 0 and report["needs_fallback_sensitivity"] is True


def test_reducer_marks_absent_completion_incomplete(tmp_path):
    bundle_root, output_root, campaign = _setup(tmp_path, run=False)
    report = reduce_campaign(campaign, bundle_root=bundle_root, output_root=output_root)
    assert report["status"] == "incomplete" and not report["headline_metrics_allowed"]
    assert any("completion marker absent" in error for error in report["errors"])
    assert all(any(f"globally absent: {method}" in error for error in report["errors"])
               for method in campaign.document["methods"])


def test_reducer_detects_tampered_artifact(tmp_path):
    bundle_root, output_root, campaign = _setup(tmp_path)
    target = next((output_root / "concord" / campaign.run_id).glob("locus=*/cell=*/*.methods_meta.json"))
    target.write_text(target.read_text() + " ")
    report = reduce_campaign(campaign, bundle_root=bundle_root, output_root=output_root)
    assert report["status"] == "incomplete"
    assert any("checksum" in error for error in report["errors"])


def test_reducer_detects_missing_method_even_if_completion_hash_is_rewritten(tmp_path):
    bundle_root, output_root, campaign = _setup(tmp_path)
    locus = output_root / "concord" / campaign.run_id / "locus=000"
    target = next(locus.glob("cell=*/0.methods_meta.json"))
    meta = json.loads(target.read_text())
    meta.pop(campaign.document["methods"][0])
    target.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    completion_path = locus / "locus.complete.json"
    completion = json.loads(completion_path.read_text())
    completion["artifacts"][str(target.relative_to(locus))] = sha256_file(target)
    completion_path.write_text(json.dumps(completion, sort_keys=True, indent=2) + "\n")
    report = reduce_campaign(campaign, bundle_root=bundle_root, output_root=output_root)
    assert report["status"] == "incomplete"
    assert any("invalid replicate" in error for error in report["errors"])


def test_reducer_rejects_duplicate_completion_cell_hash(tmp_path):
    bundle_root, output_root, campaign = _setup(tmp_path)
    locus = output_root / "concord" / campaign.run_id / "locus=000"
    completion_path = locus / "locus.complete.json"
    completion = json.loads(completion_path.read_text())
    completion["cell_hashes"][1] = completion["cell_hashes"][0]
    completion_path.write_text(json.dumps(completion, sort_keys=True, indent=2) + "\n")
    report = reduce_campaign(campaign, bundle_root=bundle_root, output_root=output_root)
    assert report["status"] == "incomplete"
    assert any("unique cell hashes" in error for error in report["errors"])
