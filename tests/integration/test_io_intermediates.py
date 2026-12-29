"""Tests for immutable intermediate I/O."""

import json

import numpy as np
import pytest

from concord.harness.cell import Cell
from concord.harness.io_intermediates import (
    cell_dir,
    read_replicate,
    read_replicate_diag,
    write_manifest,
    write_replicate,
)
from concord.harness.rss_simulate import simulate_rss
from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf


def _cell():
    return Cell(regime="neutral", K=1, beta=0.3, tau2=0.0, n_samples=100_000,
                n_variants=30, base_seed=1, ld_id="synthetic-io")


def _sim(p=30):
    rng = np.random.default_rng(0)
    R = synthetic_ld(p, rng)
    maf = synthetic_maf(p, rng)
    return simulate_rss(R, maf, 100_000, 1, 0.3, 0.0, np.random.default_rng(5))


def test_parquet_roundtrip(tmp_path):
    cell, res = _cell(), _sim()
    write_replicate(tmp_path, cell, 0, res)
    df = read_replicate(tmp_path, cell, 0)
    assert df.height == res.z.shape[0]
    assert np.allclose(df["z"].to_numpy(), res.z)
    assert df["is_causal"].sum() == res.causal_idx.size
    causal_from_disk = df.filter(df["is_causal"])["variant_index"].to_numpy()
    assert np.array_equal(causal_from_disk, res.causal_idx)


def test_manifest_written_and_matches(tmp_path):
    cell = _cell()
    path = write_manifest(tmp_path, cell)
    on_disk = json.loads(path.read_text())
    assert on_disk == cell.manifest()
    assert path.parent == cell_dir(tmp_path, cell)


def test_replicate_is_immutable(tmp_path):
    cell, res = _cell(), _sim()
    write_replicate(tmp_path, cell, 0, res)
    with pytest.raises(FileExistsError):
        write_replicate(tmp_path, cell, 0, res)  # no silent overwrite


def test_manifest_hash_collision_guard(tmp_path):
    """Same hash dir with conflicting manifest content must raise."""
    cell = _cell()
    write_manifest(tmp_path, cell)
    # Corrupt the on-disk manifest, then a re-write attempt must detect the mismatch.
    (cell_dir(tmp_path, cell) / "manifest.json").write_text('{"tampered": true}\n')
    with pytest.raises(ValueError):
        write_manifest(tmp_path, cell)


def test_distinct_reps_coexist(tmp_path):
    cell = _cell()
    write_replicate(tmp_path, cell, 0, _sim())
    write_replicate(tmp_path, cell, 1, _sim())
    assert (cell_dir(tmp_path, cell) / "0.parquet").exists()
    assert (cell_dir(tmp_path, cell) / "1.parquet").exists()


# DGP_V2: stable variant IDs (chr:pos:a1:a2) persisted alongside variant_index #
def test_legacy_write_has_no_variant_id_column(tmp_path):
    cell, res = _cell(), _sim()
    write_replicate(tmp_path, cell, 0, res)
    df = read_replicate(tmp_path, cell, 0)
    assert df.columns == ["variant_index", "z", "beta_true", "is_causal"]
    assert "variant_id" not in df.columns


def test_variant_ids_round_trip_and_preserve_positional_index(tmp_path):
    cell, res = _cell(), _sim()
    p = res.z.shape[0]
    vids = [f"1:{1000 + i}:A:G" for i in range(p)]     # stable chr:pos:a1:a2 identifiers
    write_replicate(tmp_path, cell, 0, res, variant_ids=vids)
    df = read_replicate(tmp_path, cell, 0)
    assert "variant_id" in df.columns
    assert df["variant_id"].to_list() == vids
    assert np.array_equal(df["variant_index"].to_numpy(), np.arange(p))   # positional index preserved
    # stable ID of the causal(s) recoverable via the positional index
    causal_ids = df.filter(df["is_causal"])["variant_id"].to_list()
    assert causal_ids == [vids[i] for i in res.causal_idx]


def test_variant_ids_length_mismatch_rejected(tmp_path):
    cell, res = _cell(), _sim()
    with pytest.raises(ValueError):
        write_replicate(tmp_path, cell, 0, res, variant_ids=["1:1:A:G"])   # wrong length


def _v2_cell_and_sim(p=30):
    from concord.harness.dgp_version import DGP_V2
    from concord.harness.stress import StressSpec, make_stress_cell, run_stress_replicate
    rng = np.random.default_rng(81)
    R, maf = synthetic_ld(p, rng), synthetic_maf(p, rng)
    cell = make_stress_cell(StressSpec("in_sample", 0.0), "chrV2IO", R, K=3, beta=0.0,
                            n_samples=100_000, base_seed=9, r_fit_sha256="fit",
                            dgp_version=DGP_V2, run_type="dev", purpose="transport")
    sim, _ = run_stress_replicate(cell, R, R, maf, maf, 2, methods={})
    return cell, sim


def test_v2_sidecar_reconstructs_after_process_restart(tmp_path):
    cell, sim = _v2_cell_and_sim()
    vids = [f"1:{1000 + i}:A:G" for i in range(sim.z.size)]
    write_replicate(tmp_path, cell, 2, sim, variant_ids=vids)
    diag = read_replicate_diag(tmp_path, cell, 2, validate=True)
    assert diag["causal_indices"] == sim.causal_idx.tolist()
    assert diag["causal_variant_ids"] == [vids[i] for i in sim.causal_idx]
    assert diag["purpose"] == "transport" and diag["run_type"] == "dev"
    assert diag["parquet_sha256"]


def test_v2_missing_stable_ids_or_diag_field_fails(tmp_path):
    cell, sim = _v2_cell_and_sim()
    with pytest.raises(ValueError, match="stable variant_ids"):
        write_replicate(tmp_path, cell, 2, sim)
    # The failed precondition writes neither artifact; a valid retry is safe.
    vids = [f"1:{1000 + i}:A:G" for i in range(sim.z.size)]
    write_replicate(tmp_path, cell, 2, sim, variant_ids=vids)
    path = cell_dir(tmp_path, cell) / "2.diag.json"
    payload = json.loads(path.read_text())
    del payload["logical_seed"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="missing fields"):
        read_replicate_diag(tmp_path, cell, 2, validate=True)
