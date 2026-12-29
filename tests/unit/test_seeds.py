"""Tests for deterministic seed derivation."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from concord.harness.seeds import (
    SUBSTREAMS,
    derive_seed,
    logical_seed_string,
    substream_generators,
)


_FIELDS = dict(base_seed=20260604, dgp_version="v2", run_type="M2_stress",
               locus_id="chr1_1000001_4000001", K=3, placement="neutral",
               ld_tier="1000g_eur", tau2=0.5 / 3000, rep=7, purpose="core")


def test_deterministic():
    assert derive_seed(1, "abc", 0) == derive_seed(1, "abc", 0)


def test_changes_with_each_input():
    base = derive_seed(1, "abc", 0)
    assert derive_seed(2, "abc", 0) != base       # base_seed sensitivity
    assert derive_seed(1, "abd", 0) != base       # cell_hash sensitivity
    assert derive_seed(1, "abc", 1) != base       # rep_id sensitivity


def test_in_uint64_range():
    s = derive_seed(123456789, "deadbeef" * 8, 49)
    assert 0 <= s < (1 << 64)


def test_distinct_across_reps_collision_free():
    seeds = {derive_seed(7, "cellhash", r) for r in range(2000)}
    assert len(seeds) == 2000  # no collisions across a cell's replicates


def test_type_validation():
    with pytest.raises(TypeError):
        derive_seed("x", "abc", 0)
    with pytest.raises(TypeError):
        derive_seed(1, "abc", "0")
    with pytest.raises(ValueError):
        derive_seed(1, "", 0)


def _draws(gens):
    """First 4 normals from each named substream (a fingerprint of the stream)."""
    return {name: gens[name].standard_normal(4).tolist() for name in SUBSTREAMS}


def test_substreams_replay_identically_across_calls():
    """Same logical fields → identical streams (cross-process / resume / reorder reproducibility)."""
    a = _draws(substream_generators(**_FIELDS))
    b = _draws(substream_generators(**_FIELDS))
    assert a == b


def test_substreams_are_mutually_independent():
    """The named streams differ from one another (spawned children are independent)."""
    d = _draws(substream_generators(**_FIELDS))
    seen = [tuple(v) for v in d.values()]
    assert len(set(seen)) == len(seen)               # all 5 substreams distinct


def test_effects_substream_independent_of_draw_order():
    """Consuming placement first must not perturb the effects stream (no shared single stream)."""
    g1 = substream_generators(**_FIELDS)
    ref_effects = g1["effects"].standard_normal(4).tolist()
    g2 = substream_generators(**_FIELDS)
    g2["placement"].standard_normal(100)             # heavily consume a different substream first
    g2["noise"].standard_normal(50)
    assert g2["effects"].standard_normal(4).tolist() == ref_effects


@pytest.mark.parametrize("field,newval", [
    ("base_seed", 20260605), ("dgp_version", "v1"), ("run_type", "pilot"),
    ("locus_id", "chr2_1_3000001"), ("K", 2), ("placement", "annotation_enriched"),
    ("ld_tier", "in_sample"), ("tau2", 0.0), ("rep", 8), ("purpose", "holdout"),
])
def test_any_field_change_changes_the_streams(field, newval):
    base = _draws(substream_generators(**_FIELDS))
    changed = _draws(substream_generators(**{**_FIELDS, field: newval}))
    assert base != changed                           # every logical field is load-bearing


def test_logical_seed_string_has_no_ld_float_bytes():
    """The v1 defect was cell.hash embedding raw LD float64 hashes. The v2 string is purely logical."""
    s = logical_seed_string(**_FIELDS)
    payload = json.loads(s)
    assert payload["placement"] == "neutral" and payload["ld_tier"] == "1000g_eur"
    assert "r_gen" not in payload and "r_fit" not in payload


def test_delimiter_containing_fields_are_unambiguous_json():
    a = json.loads(logical_seed_string(**{**_FIELDS, "locus_id": "a|b", "purpose": "dev|probe"}))
    b = json.loads(logical_seed_string(**{**_FIELDS, "locus_id": "a", "purpose": "b|dev|probe"}))
    assert a["locus_id"] == "a|b" and a["purpose"] == "dev|probe"
    assert a != b


@pytest.mark.parametrize("purpose", ["smoke", "pilot", "prod", "dev", "transport", "final-eval"])
def test_declared_non_core_purposes_are_exercised(purpose):
    assert _draws(substream_generators(**{**_FIELDS, "purpose": purpose}))


def test_frozen_pcg64_fingerprint():
    payload = json.dumps(_draws(substream_generators(**_FIELDS)), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode()).hexdigest() == \
        "742db820684dcfddf1c6a4f37dc39cbec7863193276fff51e3f6de5bac965863"


def test_true_subprocess_reproducibility_across_pythonhashseed():
    code = """
import hashlib, json
from concord.harness.seeds import SUBSTREAMS, substream_generators
f=dict(base_seed=20260604,dgp_version='v2',run_type='M2_stress',
       locus_id='chr1_1000001_4000001',K=3,placement='neutral',ld_tier='1000g_eur',
       tau2=0.5/3000,rep=7,purpose='core')
g=substream_generators(**f)
d={n:g[n].standard_normal(4).tolist() for n in SUBSTREAMS}
print(hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest())
"""
    got = []
    for seed in ("1", "7727", "random"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": "src:."}
        got.append(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip())
    assert got == ["742db820684dcfddf1c6a4f37dc39cbec7863193276fff51e3f6de5bac965863"] * 3


def test_generators_are_numpy_generators():
    gens = substream_generators(**_FIELDS)
    assert set(gens) == set(SUBSTREAMS)
    assert all(isinstance(g, np.random.Generator) for g in gens.values())
