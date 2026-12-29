"""Tests for cell manifest + content hash."""

from concord.harness.cell import Cell, cell_hash


def _cell(**over):
    base = dict(
        regime="neutral", K=1, beta=0.3, tau2=0.0, n_samples=100_000,
        n_variants=60, base_seed=20260604, ld_id="synthetic-x",
    )
    base.update(over)
    return Cell(**base)


def test_hash_invariant_to_key_order():
    a = cell_hash({"a": 1, "b": 2, "c": 3})
    b = cell_hash({"c": 3, "b": 2, "a": 1})
    assert a == b


def test_hash_changes_when_value_changes():
    assert cell_hash({"a": 1}) != cell_hash({"a": 2})


def test_cell_hash_sensitivity():
    h0 = _cell().hash
    assert _cell(K=2).hash != h0
    assert _cell(tau2=0.5).hash != h0
    assert _cell(beta=0.31).hash != h0
    assert _cell(ld_id="synthetic-y").hash != h0


def test_cell_hash_stable():
    assert _cell().hash == _cell().hash
    # Frozen regression address: adding v2-only identity keys must never move a legacy v1 cell.
    assert _cell().hash == "9ec03c045a7789496a2bbe377d00eca05637b89cd998fe32e7cdb2a3a33e0d96"


def test_manifest_roundtrips_extra_fields():
    c = _cell(extra={"af_mismatch": "none", "ld_tier": "near_in_sample"})
    m = c.manifest()
    assert m["af_mismatch"] == "none"
    assert m["ld_tier"] == "near_in_sample"
    # extra fields participate in the hash (forward-compat manifest growth)
    assert c.hash != _cell().hash
