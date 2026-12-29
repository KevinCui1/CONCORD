"""Simulation-cell manifest and stable content hash.

Each cell contains a full hyperparameter manifest. The cell hash is a SHA-256 of
the canonical (sorted-key) JSON of the full hyperparameter set, so it is invariant
to key ordering and changes if any hyperparameter changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from concord.harness.dgp_version import DGP_V1


def cell_hash(params: Mapping[str, Any]) -> str:
    """Stable SHA-256 hex digest of a hyperparameter mapping.

    Canonical JSON (``sort_keys=True``, no insignificant whitespace) makes the
    digest invariant to insertion order and reproducible across processes.
    """
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Cell:
    """full hyperparameter manifest for one stress-grid cell.

    Only the generative parameters implemented in M1.1 are present. Later steps
    extend the manifest (LD-reference tier, AF-mismatch, ascertainment, etc.);
    because the hash is computed over whatever fields are present, adding fields
    yields a new, distinct content address. Thus, old intermediates remain valid for
    the manifest that produced them.
    """

    regime: str                       # truth regime, e.g. "neutral"
    K: int                            # number of causal variants, K in {1,2,3,5}
    beta: float                       # standardized per-causal effect (enters as R beta sqrt(N))
    tau2: float                       # infinitesimal background variance scale
    n_samples: int                    # GWAS sample size N (scalar; per-SNP N handled at sim time)
    n_variants: int                   # M = number of variants in the locus
    base_seed: int                    # project base seed
    ld_id: str                        # identifier of the LD block used (synthetic id in M1.1)
    extra: dict[str, Any] = field(default_factory=dict)  # forward-compat manifest fields

    def manifest(self) -> dict[str, Any]:
        """Returns each cell with their full hyperparameter manifest as a plain dict."""
        d = asdict(self)
        nested = d.pop("extra")
        d.update(nested)
        return d

    @property
    def hash(self) -> str:
        """Content-address of this cell (see :func:`cell_hash`)."""
        return cell_hash(self.manifest())

    @property
    def dgp_version(self) -> str:
        """Older cells lack this field. Default to v1 without changing their hashes."""
        return str(self.extra.get("dgp_version", DGP_V1))

    @property
    def placement(self) -> str:
        """Expose the regime under the name used by the v2 seed derivation."""
        return str(self.regime)
