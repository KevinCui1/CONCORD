from __future__ import annotations

import numpy as np
import pytest
import shutil
import importlib.util

from workflow.cluster.method_checks import assert_af_equivalence, compare_susie_versions
from concord.harness.synthetic_ld import synthetic_ld
from concord.harness.stress import METHODS
from concord.methods.base import FineMapResult
from workflow.cluster.susie_bridge import compare_snapshots, validate_fixture_manifest
from concord.harness.locus_bundle import sha256_file


class _IgnoreMaf:
    @staticmethod
    def run(z, R, n, maf=None):
        return FineMapResult(method="x", pip=np.abs(z) / np.abs(z).sum(), status="ok", converged=True)


class _UseMaf:
    @staticmethod
    def run(z, R, n, maf=None):
        pip = np.asarray(maf) / np.asarray(maf).sum()
        return FineMapResult(method="x", pip=pip, status="ok", converged=True)


def test_af_equivalence_accepts_ignored_argument_and_rejects_use():
    z = np.array([1.0, 2.0, 3.0]); R = np.eye(3)
    a, b = np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.2, 0.1])
    assert assert_af_equivalence({"x": _IgnoreMaf}, z, R, 100, a, b)["x"]["exact_non_runtime_match"]
    with pytest.raises(AssertionError, match="MAF"):
        assert_af_equivalence({"x": _UseMaf}, z, R, 100, a, b)


def test_susie_bridge_is_descriptive_without_invented_threshold():
    left = FineMapResult(method="susie_rss", pip=np.array([0.8, 0.2]), status="ok", converged=True)
    right = FineMapResult(method="susie_rss", pip=np.array([0.79, 0.21]), status="ok", converged=True)
    report = compare_susie_versions(left, right)
    assert report["max_abs_pip_delta"] == pytest.approx(0.01)
    assert report["equivalence_claimed"] is False


@pytest.mark.skipif(
    shutil.which("Rscript") is None or importlib.util.find_spec("rsparsepro_ld") is None,
    reason="Rscript or optional external RSparsePro backend unavailable",
)
def test_real_method_panel_is_exactly_af_equivalent():
    R = synthetic_ld(12, np.random.default_rng(41))
    z = np.linspace(-2.0, 2.0, 12)
    a, b = np.linspace(0.02, 0.20, 12), np.linspace(0.49, 0.30, 12)
    report = assert_af_equivalence(METHODS, z, R, 100_000, a, b)
    assert set(report) == set(METHODS)


def test_bridge_fixture_is_development_only_and_comparison_is_descriptive(tmp_path):
    fixture = tmp_path / "fixture.npz"
    np.savez(fixture, z=np.ones(2), R=np.eye(2), maf=np.full(2, 0.2), n=np.array(100.0))
    good = {"schema_version": "concord-susie-bridge-fixture-v1",
            "frozen_split_role": "fit", "fixture_sha256": sha256_file(fixture)}
    validate_fixture_manifest(good, fixture)
    with pytest.raises(PermissionError, match="development-only"):
        validate_fixture_manifest({**good, "frozen_split_role": "final"}, fixture)
    base = {"schema_version": "concord-susie-bridge-snapshot-v1",
            "fixture_sha256": sha256_file(fixture), "exact_within_version_repeat": True}
    left = {**base, "susieR_version": "0.16.3",
            "result": {"status": "ok", "converged": True, "pip": [0.8, 0.2],
                       "credible_sets": [[0]]}}
    right = {**base, "susieR_version": "0.16.5",
             "result": {"status": "ok", "converged": True, "pip": [0.79, 0.21],
                        "credible_sets": [[0]]}}
    report = compare_snapshots(left, right)
    assert report["versions"] == ["0.16.3", "0.16.5"] and not report["equivalence_claimed"]
