"""Local-only validation of the gated per-locus infrastructure worker."""

from __future__ import annotations

import json

import numpy as np
import pytest

from concord.harness.locus_bundle import LocusBundle, read_locus_bundle, write_locus_bundle
from concord.harness.rused import r_used_hash
from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf
from workflow.cluster.campaign import build_campaign, write_campaign
from concord.methods.base import FineMapResult
from workflow.cluster import run_locus as worker


class _FakeMethod:
    seen_R: list[str] = []

    @classmethod
    def run(cls, z, R, n, maf=None):
        cls.seen_R.append(r_used_hash(R))
        p = len(z)
        return FineMapResult(method="fake", pip=np.full(p, 1.0 / p), status="ok", converged=True)


def _fixture(tmp_path, *, seed=4):
    rng = np.random.default_rng(seed)
    p = 10
    R = synthetic_ld(p, rng)
    Re = synthetic_ld(p, np.random.default_rng(seed + 1))
    Rm = synthetic_ld(p, np.random.default_rng(seed + 2))
    maf = synthetic_maf(p, rng)
    ids = tuple(f"1:{i + 1}:A:G" for i in range(p))
    raw = LocusBundle(
        index=0, locus_id="chrT", chrom=np.ones(p, dtype=int), position=np.arange(1, p + 1),
        a1=("A",) * p, a2=("G",) * p, variant_ids=ids, maf_gen=maf, R_gen=R,
        R_fit_by_tier={"in_sample": R, "1000g_eur": Re, "1000g_mixed": Rm},
        source_provenance={"kind": "test"},
    )
    path = write_locus_bundle(raw, tmp_path / "bundles" / "locus=000")
    bundle = read_locus_bundle(path)
    campaign = build_campaign(
        run_id="test-run", purpose="test", run_type="unit", base_seed=1, n_reps=1,
        bundles=[{"index": 0, "locus_id": bundle.locus_id,
                  "bundle_sha256": bundle.bundle_sha256,
                  "relative_path": "locus=000", "role": "fit"}],
        code_provenance={"source_release": "working-tree", "dirty": True},
    )
    methods = {name: _FakeMethod for name in campaign.document["methods"]}
    return bundle, campaign, methods


def test_completion_index_validation(monkeypatch):
    monkeypatch.setenv("JOB_COMPLETION_INDEX", "3")
    assert worker.locus_index(5) == 3
    monkeypatch.setenv("JOB_COMPLETION_INDEX", "5")
    with pytest.raises(ValueError, match="outside"):
        worker.locus_index(5)
    monkeypatch.setenv("JOB_COMPLETION_INDEX", "bad")
    with pytest.raises(ValueError, match="integer"):
        worker.locus_index(5)


def test_worker_selects_each_tier_and_writes_completion_last(tmp_path):
    bundle, campaign, methods = _fixture(tmp_path)
    _FakeMethod.seen_R = []
    out = tmp_path / "out"
    result = worker.run_locus_grid(out, bundle, campaign, methods=methods)
    assert result["written"] == 36
    expected = {r_used_hash(bundle.R_fit_by_tier[spec.ld_tier]) for spec in worker.STRESS_CELLS[::4]}
    assert set(_FakeMethod.seen_R) == expected
    assert {h: _FakeMethod.seen_R.count(h) for h in expected} == {h: 36 for h in expected}
    complete = json.loads((out / "locus.complete.json").read_text())
    assert complete["n_cells"] == 36 and complete["n_replicates"] == 36
    manifests = [json.loads(p.read_text()) for p in out.glob("cell=*/manifest.json")]
    for tier in ("in_sample", "1000g_eur", "1000g_mixed"):
        hashes = {m["r_fit_sha256"] for m in manifests if m["ld_tier"] == tier}
        assert hashes == {r_used_hash(bundle.R_fit_by_tier[tier])}


def test_worker_precomputes_covariance_once_and_duplicate_is_idempotent(tmp_path, monkeypatch):
    bundle, campaign, methods = _fixture(tmp_path)
    original = worker.precompute_sqrt
    calls = []

    def counted(R):
        calls.append(R)
        return original(R)

    monkeypatch.setattr(worker, "precompute_sqrt", counted)
    first = worker.run_locus_grid(tmp_path / "out", bundle, campaign, methods=methods)
    second = worker.run_locus_grid(tmp_path / "out", bundle, campaign, methods=methods)
    assert len(calls) == 1 and first["written"] == 36
    assert second["written"] == 0 and second["skipped"] == 36


def test_worker_repairs_only_invalid_partial_replicate_before_completion(tmp_path):
    bundle, campaign, methods = _fixture(tmp_path)
    out = tmp_path / "out"
    worker.run_locus_grid(out, bundle, campaign, methods=methods)
    (out / "locus.complete.json").unlink()
    broken = next(out.glob("cell=*/0.methods_meta.json"))
    broken.write_text("{}\n")
    result = worker.run_locus_grid(out, bundle, campaign, methods=methods)
    assert result["written"] == 1 and result["skipped"] == 35 and result["cleaned"] == 1
    worker.validate_completion(out, campaign, bundle)


def test_worker_rejects_campaign_bundle_mismatch(tmp_path):
    bundle, campaign, methods = _fixture(tmp_path)
    other, _campaign2, _ = _fixture(tmp_path / "other", seed=20)
    bad_doc = dict(campaign.document)
    bad_doc["bundles"] = [dict(bad_doc["bundles"][0], bundle_sha256=other.bundle_sha256)]
    from workflow.cluster.campaign import canonical_sha256, validate_campaign
    bad_doc["campaign_sha256"] = canonical_sha256({k: v for k, v in bad_doc.items()
                                                     if k != "campaign_sha256"})
    with pytest.raises(ValueError, match="checksum"):
        worker.run_locus_grid(tmp_path / "out", bundle, validate_campaign(bad_doc), methods=methods)


def test_production_main_rejects_missing_environment(monkeypatch):
    for name in ("CONCORD_RUN_ID", "CONCORD_DGP_VERSION", "CONCORD_BASE_SEED", "CONCORD_K_GRID",
                 "CONCORD_PLACEMENT", "CONCORD_RUN_TYPE", "CONCORD_PURPOSE", "CONCORD_N_LOCI",
                 "CONCORD_S3_ENDPOINT", "CONCORD_S3_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    assert worker.main([]) == worker.EXIT_FATAL_CONFIG


def test_s3_selection_requires_configuration(tmp_path, monkeypatch):
    from workflow.cluster.storage import artifact_store
    monkeypatch.delenv("CONCORD_S3_ENDPOINT", raising=False)
    monkeypatch.delenv("CONCORD_S3_BUCKET", raising=False)
    with pytest.raises(ValueError, match="required"):
        artifact_store("s3", tmp_path)


def test_local_cli_consumes_campaign_and_bundle_index(tmp_path, monkeypatch):
    bundle, campaign, methods = _fixture(tmp_path)
    campaign_path = write_campaign(campaign, tmp_path / "campaign.json")
    monkeypatch.setattr(worker, "METHODS", methods)
    rc = worker.main([
        "--campaign", str(campaign_path), "--bundle-root", str(tmp_path / "bundles"),
        "--output-root", str(tmp_path / "cli-output"), "--index", "0",
    ])
    assert rc == worker.EXIT_OK
    assert (tmp_path / "cli-output" / "concord" / campaign.run_id /
            "locus=000" / "locus.complete.json").is_file()


def test_local_campaign_cli_rejects_s3(tmp_path):
    _bundle, campaign, _methods = _fixture(tmp_path)
    campaign_path = write_campaign(campaign, tmp_path / "campaign.json")
    rc = worker.main([
        "--campaign", str(campaign_path), "--bundle-root", str(tmp_path / "bundles"),
        "--output-root", str(tmp_path / "unused"), "--storage", "s3", "--index", "0",
    ])
    assert rc == worker.EXIT_FATAL_CONFIG


def test_cluster_environment_must_match_frozen_campaign(tmp_path, monkeypatch):
    _bundle, campaign, _methods = _fixture(tmp_path)
    for name, value in {
        "CONCORD_DGP_VERSION": "v2", "CONCORD_BASE_SEED": "1",
        "CONCORD_K_GRID": "2,3,5", "CONCORD_PLACEMENT": "neutral",
        "CONCORD_RUN_TYPE": "unit", "CONCORD_PURPOSE": "test", "CONCORD_N_LOCI": "1",
    }.items():
        monkeypatch.setenv(name, value)
    worker._validate_cluster_campaign_env(campaign)
    monkeypatch.setenv("CONCORD_BASE_SEED", "2")
    with pytest.raises(ValueError, match="disagrees"):
        worker._validate_cluster_campaign_env(campaign)
