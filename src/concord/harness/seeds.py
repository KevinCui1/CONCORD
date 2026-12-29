"""Derive repeatable random streams from simulation parameters and replicate IDs."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

_MASK64 = (1 << 64) - 1

# Named substreams of the DGP_V2 logical seed contract (order is part of the contract: children are
# spawned in this fixed order, so a name always maps to the same statistically-independent stream).
SUBSTREAMS = ("placement", "effects", "noise", "background", "stress")
SEED_CONTRACT_VERSION = "dgp-v2-logical-seed-v1"
BIT_GENERATOR = "PCG64"
PURPOSES = ("smoke", "pilot", "prod", "dev", "transport", "final-eval", "core")


def _canon_float(x: float) -> str:
    """Platform-stable exact float canonicalization (``float.hex``) for the seed string."""
    return float(x).hex()


def logical_seed_string(
    *,
    base_seed: int,
    dgp_version: str,
    run_type: str,
    locus_id: str,
    K: int,
    placement: str,
    ld_tier: str,
    tau2: float,
    rep: int,
    purpose: str = "core",
) -> str:
    """Canonical string for the v2 logical seed contract.

    Deliberately independent of LD float bytes (the v1 defect was ``cell.hash`` embedding raw float64
    LD hashes, coupling scientific RNG to platform numerics). Every field is a logical descriptor of
    the experimental condition, so the derived stream is reproducible across machines/reorders/resumes.
    """
    integer_fields = {"base_seed": base_seed, "K": K, "rep": rep}
    for name, value in integer_fields.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
    if int(base_seed) < 0 or int(K) < 0 or int(rep) < 0:
        raise ValueError("base_seed, K, and rep must be non-negative")
    text_fields = {
        "dgp_version": dgp_version, "run_type": run_type, "locus_id": locus_id,
        "placement": placement, "ld_tier": ld_tier, "purpose": purpose,
    }
    for name, value in text_fields.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    if not math.isfinite(float(tau2)) or float(tau2) < 0:
        raise ValueError("tau2 must be finite and non-negative")

    # Canonical JSON is delimiter-safe: values containing ``|``, quotes, or backslashes remain
    # unambiguous.  This replaces the vulnerable delimiter-join while keeping a human-readable,
    # platform-independent seed preimage that can be persisted in every v2 diagnostic sidecar.
    payload = {
        "contract": SEED_CONTRACT_VERSION,
        "base_seed": int(base_seed),
        "dgp_version": dgp_version,
        "run_type": run_type,
        "locus_id": locus_id,
        "K": int(K),
        "placement": placement,
        "ld_tier": ld_tier,
        "tau2_hex": _canon_float(tau2),
        "rep": int(rep),
        "purpose": purpose,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def logical_root_seedseq(**fields) -> np.random.SeedSequence:
    """Root ``SeedSequence`` seeded by SHA-256 (128-bit) of the canonical logical seed string."""
    canonical = logical_seed_string(**fields)
    digest = hashlib.sha256(canonical.encode("utf-8")).digest()
    entropy = int.from_bytes(digest[:16], "big")  # 128-bit root entropy
    return np.random.SeedSequence(entropy)


def substream_generators(**fields) -> dict[str, np.random.Generator]:
    """Return one independent ``numpy`` Generator per named substream (see ``SUBSTREAMS``).

    Children are spawned from the logical root in the fixed ``SUBSTREAMS`` order, so
    ``substream_generators(...)["effects"]`` is deterministic and independent of the other streams,
    reproducibly across processes, machines, cell reorderings, and pod-restart resumes.
    """
    root = logical_root_seedseq(**fields)
    children = root.spawn(len(SUBSTREAMS))
    # Bind the reproducibility contract to an explicit NumPy bit generator.  ``default_rng`` is
    # intentionally not used here because its default is not promised to remain fixed forever.
    return {name: np.random.Generator(np.random.PCG64(ss))
            for name, ss in zip(SUBSTREAMS, children)}


def derive_seed(base_seed: int, cell_hash: str, rep_id: int) -> int:
    """Return a reproducible 64-bit seed for ``(base_seed, cell_hash, rep_id)``.

    Parameters
    ----------
    base_seed : int
        Project-level base seed (the single source of global randomness control).
    cell_hash : str
        Stable hash of the simulation cell's hyperparameters (see ``harness.cell``).
    rep_id : int
        Replicate index within the cell.
    """
    if not isinstance(base_seed, int):
        raise TypeError("base_seed must be an int")
    if not isinstance(rep_id, int):
        raise TypeError("rep_id must be an int")
    if not isinstance(cell_hash, str) or not cell_hash:
        raise ValueError("cell_hash must be a non-empty str")

    payload = f"{base_seed}|{cell_hash}|{rep_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & _MASK64
