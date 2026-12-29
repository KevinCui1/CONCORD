"""Canonical manifests for local and frozen DGP-v2 campaigns."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping

from concord.harness.dgp_version import DEFAULT_NORM_CAP, DGP_V2, EFFECT_MODEL_V2, VG_TARGET

CAMPAIGN_SCHEMA_VERSION = "dgp-v2-campaign-v1"
CAMPAIGN_STATES = ("draft_local", "frozen")
CORE_K_GRID = (2, 3, 5)
CORE_METHODS = ("susie_rss", "susie_inf", "rsparsepro")
CORE_LD_TIERS = ("in_sample", "1000g_eur", "1000g_mixed")
CORE_TAU2_FACTORS = (0.0, 0.5, 2.0, 5.0)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def core_stress_cells() -> tuple[dict[str, Any], ...]:
    return tuple(
        {"ld_tier": tier, "tau2_factor": factor}
        for tier in CORE_LD_TIERS for factor in CORE_TAU2_FACTORS
    )


@dataclass(frozen=True)
class CampaignManifest:
    """Validated immutable campaign document."""

    document: Mapping[str, Any]

    @property
    def campaign_sha256(self) -> str:
        return str(self.document["campaign_sha256"])

    @property
    def run_id(self) -> str:
        return str(self.document["run_id"])

    @property
    def bundle_refs(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.document["bundles"])

    def bundle_ref(self, index: int) -> Mapping[str, Any]:
        matches = [x for x in self.bundle_refs if int(x["index"]) == int(index)]
        if len(matches) != 1:
            raise ValueError(f"campaign must contain exactly one bundle at index {index}")
        return matches[0]


def _unsigned(document: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(document)
    out.pop("campaign_sha256", None)
    return out


def validate_campaign(document: Mapping[str, Any]) -> CampaignManifest:
    required = {
        "schema_version", "state", "run_id", "run_type", "purpose", "run_namespace",
        "dgp_version", "effect_model", "vg_target", "norm_cap", "base_seed", "K_grid",
        "placement", "stress_cells", "n_samples", "n_reps", "methods", "bundles",
        "expected", "code_provenance", "linux_lock_sha256", "image_digest",
        "campaign_sha256",
    }
    missing = required - set(document)
    if missing:
        raise ValueError(f"campaign missing required fields: {sorted(missing)}")
    if document["schema_version"] != CAMPAIGN_SCHEMA_VERSION:
        raise ValueError("unsupported campaign schema")
    if document["state"] not in CAMPAIGN_STATES:
        raise ValueError(f"campaign state must be one of {CAMPAIGN_STATES}")
    if not str(document["run_id"]).strip() or "/" in str(document["run_id"]):
        raise ValueError("run_id must be a non-empty path-safe identifier")
    if not str(document["run_type"]).strip() or not str(document["purpose"]).strip():
        raise ValueError("run_type and purpose must be non-empty")
    if document["run_namespace"] != document["run_type"]:
        raise ValueError("run_namespace must equal run_type")
    if document["dgp_version"] != DGP_V2 or document["effect_model"] != EFFECT_MODEL_V2:
        raise ValueError("campaign must use the locked DGP-v2 effect model")
    if float(document["vg_target"]) != float(VG_TARGET) or float(document["norm_cap"]) != float(DEFAULT_NORM_CAP):
        raise ValueError("campaign must use the locked vg_target and norm_cap")
    if tuple(document["K_grid"]) != CORE_K_GRID or document["placement"] != "neutral":
        raise ValueError("core campaign must use neutral K={2,3,5}")
    if tuple(document["methods"]) != CORE_METHODS:
        raise ValueError(f"methods must be ordered as {CORE_METHODS}")
    if tuple(document["stress_cells"]) != core_stress_cells():
        raise ValueError("stress-cell order/content does not match the locked 12-cell grid")
    if int(document["base_seed"]) < 0 or int(document["n_samples"]) != 100_000 or int(document["n_reps"]) <= 0:
        raise ValueError("base_seed must be non-negative, n_samples=100000, and n_reps positive")
    code = document["code_provenance"]
    if not isinstance(code, Mapping) or "source_release" not in code or "dirty" not in code:
        raise ValueError("code_provenance must bind a source release and dirty state")
    bundles = list(document["bundles"])
    if not bundles:
        raise ValueError("campaign requires at least one locus bundle")
    indices = [int(x["index"]) for x in bundles]
    if indices != list(range(len(bundles))):
        raise ValueError("bundle indices must be unique, contiguous, ordered, and zero-based")
    if len({str(x["locus_id"]) for x in bundles}) != len(bundles):
        raise ValueError("campaign bundle locus IDs must be unique")
    for ref in bundles:
        if not _HEX64.match(str(ref["bundle_sha256"])):
            raise ValueError("every bundle reference requires a SHA-256")
        if Path(str(ref["relative_path"])).is_absolute() or ".." in Path(str(ref["relative_path"])).parts:
            raise ValueError("bundle relative_path must stay beneath the configured bundle root")
        if str(ref.get("role", "")) == "final" and document["state"] == "draft_local":
            raise PermissionError("draft-local campaigns cannot include sealed final loci")
        if "n_variants" in ref and int(ref["n_variants"]) < 5:
            raise ValueError("bundle n_variants, when supplied, must be at least five")
    expected = {
        "n_loci": len(bundles),
        "cells_per_locus": len(CORE_K_GRID) * len(core_stress_cells()),
        "n_cells": len(bundles) * len(CORE_K_GRID) * len(core_stress_cells()),
        "n_replicates": len(bundles) * len(CORE_K_GRID) * len(core_stress_cells()) * int(document["n_reps"]),
        "method_results": len(bundles) * len(CORE_K_GRID) * len(core_stress_cells()) * int(document["n_reps"]) * len(CORE_METHODS),
    }
    if dict(document["expected"]) != expected:
        raise ValueError(f"campaign expected counts are inconsistent; expected {expected}")
    if document["campaign_sha256"] != canonical_sha256(_unsigned(document)):
        raise ValueError("campaign self-checksum failed")
    if document["state"] == "frozen":
        code = document["code_provenance"]
        if bool(code.get("dirty")) or not str(code.get("source_release", "")).strip():
            raise ValueError("frozen campaign requires an identified clean source release")
        if not _HEX64.match(str(document["linux_lock_sha256"])):
            raise ValueError("frozen campaign requires an exact Linux lock SHA-256")
        if not _IMAGE_DIGEST.match(str(document["image_digest"])):
            raise ValueError("frozen campaign requires an immutable image digest")
    else:
        if document["image_digest"] is not None:
            raise ValueError("draft-local campaigns must not claim a launch image digest")
        lock = document["linux_lock_sha256"]
        if lock is not None and not _HEX64.match(str(lock)):
            raise ValueError("a recorded draft Linux lock must be a SHA-256")
    return CampaignManifest(dict(document))


def build_campaign(
    *, run_id: str, purpose: str, run_type: str, base_seed: int, n_reps: int,
    bundles: Iterable[Mapping[str, Any]], code_provenance: Mapping[str, Any],
    state: str = "draft_local", n_samples: int = 100_000,
    linux_lock_sha256: str | None = None, image_digest: str | None = None,
) -> CampaignManifest:
    refs = [dict(x) for x in bundles]
    expected = {
        "n_loci": len(refs), "cells_per_locus": 36, "n_cells": len(refs) * 36,
        "n_replicates": len(refs) * 36 * int(n_reps),
        "method_results": len(refs) * 36 * int(n_reps) * len(CORE_METHODS),
    }
    doc: dict[str, Any] = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION, "state": state, "run_id": run_id,
        "run_type": run_type, "purpose": purpose, "run_namespace": run_type,
        "dgp_version": DGP_V2, "effect_model": EFFECT_MODEL_V2,
        "vg_target": float(VG_TARGET), "norm_cap": float(DEFAULT_NORM_CAP),
        "base_seed": int(base_seed), "K_grid": list(CORE_K_GRID), "placement": "neutral",
        "stress_cells": list(core_stress_cells()), "n_samples": int(n_samples),
        "n_reps": int(n_reps), "methods": list(CORE_METHODS), "bundles": refs,
        "expected": expected, "code_provenance": dict(code_provenance),
        "linux_lock_sha256": linux_lock_sha256, "image_digest": image_digest,
    }
    doc["campaign_sha256"] = canonical_sha256(doc)
    return validate_campaign(doc)


def read_campaign(path: str | Path) -> CampaignManifest:
    return validate_campaign(json.loads(Path(path).read_text(encoding="utf-8")))


def write_campaign(campaign: CampaignManifest, path: str | Path) -> Path:
    """Atomically write an immutable campaign manifest."""
    validate_campaign(campaign.document)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(campaign.document, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite non-identical campaign: {path}")
        return path
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path
