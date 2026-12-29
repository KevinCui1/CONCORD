"""Immutable, checksum-bound locus inputs for DGP-v2 campaigns.

The bundle is the boundary between the large source panels and a per-locus worker.  Every LD tier
uses one identically ordered variant table.  The matched tier is represented as an explicit alias of
``R_gen`` so the bundle cannot accidentally carry two different matrices for the matched anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import numpy as np
import polars as pl

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.harness.rss_simulate import validate_dgp_v2_matrix
from concord.harness.rused import build_R_used, r_used_hash
from concord.harness.ukbb_ld import window_block

BUNDLE_SCHEMA_VERSION = "concord-locus-bundle-v1"
LD_TIERS = ("in_sample", "1000g_eur", "1000g_mixed")
VARIANT_COLUMNS = ("variant_index", "variant_id", "chrom", "position", "a1", "a2", "maf_gen")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _sha256_ids(ids: tuple[str, ...]) -> str:
    return sha256_json(list(ids))


def _canonical_matrix(value: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(value, dtype="<f8")


@dataclass(frozen=True)
class LocusBundle:
    """Validated in-memory representation of one campaign locus."""

    index: int
    locus_id: str
    chrom: np.ndarray
    position: np.ndarray
    a1: tuple[str, ...]
    a2: tuple[str, ...]
    variant_ids: tuple[str, ...]
    maf_gen: np.ndarray
    R_gen: np.ndarray
    R_fit_by_tier: Mapping[str, np.ndarray]
    source_provenance: Mapping[str, Any]
    bundle_sha256: str | None = None

    @property
    def n_variants(self) -> int:
        return len(self.variant_ids)

    def validated(self) -> "LocusBundle":
        validate_locus_bundle(self)
        return self


def validate_locus_bundle(bundle: LocusBundle) -> dict[str, Any]:
    """Validate scientific alignment and return checksum-ready diagnostics."""
    if bundle.index < 0 or not bundle.locus_id:
        raise ValueError("bundle index must be non-negative and locus_id must be non-empty")
    p = bundle.n_variants
    if p < 5:
        raise ValueError("a locus bundle must contain at least five variants")
    if len(set(bundle.variant_ids)) != p or any(not x for x in bundle.variant_ids):
        raise ValueError("variant IDs must be non-empty and unique")
    expected = tuple(
        f"{int(c)}:{int(bp)}:{str(x).upper()}:{str(y).upper()}"
        for c, bp, x, y in zip(bundle.chrom, bundle.position, bundle.a1, bundle.a2)
    )
    if tuple(bundle.variant_ids) != expected:
        raise ValueError("variant IDs must exactly encode the ordered CHR:BP:A1:A2 metadata")
    chrom = np.asarray(bundle.chrom)
    position = np.asarray(bundle.position)
    if not np.all(np.isfinite(chrom)) or not np.all(chrom == chrom.astype(np.int64)) or np.any(chrom < 1):
        raise ValueError("chromosome values must be positive finite integers")
    if not np.all(np.isfinite(position)) or not np.all(position == position.astype(np.int64)) or np.any(position < 1):
        raise ValueError("positions must be positive finite integers")
    if any(not str(x) or ":" in str(x) for x in (*bundle.a1, *bundle.a2)):
        raise ValueError("alleles must be non-empty and cannot contain ':'")
    for name, values in {
        "chrom": bundle.chrom, "position": bundle.position, "maf_gen": bundle.maf_gen,
    }.items():
        if np.asarray(values).shape != (p,):
            raise ValueError(f"{name} must have length {p}")
    if len(bundle.a1) != p or len(bundle.a2) != p:
        raise ValueError("allele vectors must match the variant count")
    maf = np.asarray(bundle.maf_gen, dtype=float)
    if not np.all(np.isfinite(maf)) or np.any((maf <= 0.0) | (maf > 0.5)):
        raise ValueError("maf_gen must be finite and in (0, 0.5]")
    if int(np.count_nonzero(maf >= 0.01)) < 5:
        raise ValueError("bundle must have at least five MAF>=0.01 placement-eligible variants")
    if set(bundle.R_fit_by_tier) != set(LD_TIERS):
        raise ValueError(f"R_fit_by_tier must contain exactly {LD_TIERS}")

    R_gen = _canonical_matrix(bundle.R_gen)
    if R_gen.shape != (p, p):
        raise ValueError(f"R_gen shape {R_gen.shape} does not match p={p}")
    gen_diag = validate_dgp_v2_matrix(R_gen)
    matrix_hashes = {"R_gen": r_used_hash(R_gen)}
    for tier in LD_TIERS:
        R_fit = _canonical_matrix(bundle.R_fit_by_tier[tier])
        if R_fit.shape != (p, p):
            raise ValueError(f"R_fit[{tier}] shape {R_fit.shape} does not match p={p}")
        validate_dgp_v2_matrix(R_fit)
        matrix_hashes[f"R_fit:{tier}"] = r_used_hash(R_fit)
    if not np.array_equal(R_gen, np.asarray(bundle.R_fit_by_tier["in_sample"])):
        raise ValueError("in_sample R_fit must be exactly equal to R_gen")
    return {
        "n_variants": p,
        "n_eligible": int(np.count_nonzero(maf >= 0.01)),
        "variant_ids_sha256": _sha256_ids(bundle.variant_ids),
        "matrix_hashes": matrix_hashes,
        "R_gen_validation": gen_diag,
    }


def _write_npy(path: Path, value: np.ndarray) -> None:
    with path.open("wb") as fh:
        np.save(fh, _canonical_matrix(value), allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def write_locus_bundle(bundle: LocusBundle, destination: str | Path) -> Path:
    """Write a complete bundle atomically; an existing destination must be byte-identical."""
    diagnostics = validate_locus_bundle(bundle)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        variants = pl.DataFrame({
            "variant_index": np.arange(bundle.n_variants, dtype=np.int64),
            "variant_id": list(bundle.variant_ids),
            "chrom": np.asarray(bundle.chrom, dtype=np.int32),
            "position": np.asarray(bundle.position, dtype=np.int64),
            "a1": list(bundle.a1), "a2": list(bundle.a2),
            "maf_gen": np.asarray(bundle.maf_gen, dtype=np.float64),
        })
        variants.write_parquet(tmp / "variants.parquet")
        _write_npy(tmp / "R_gen.npy", bundle.R_gen)
        _write_npy(tmp / "R_fit.1000g_eur.npy", bundle.R_fit_by_tier["1000g_eur"])
        _write_npy(tmp / "R_fit.1000g_mixed.npy", bundle.R_fit_by_tier["1000g_mixed"])

        files = _tree_hashes(tmp)
        content = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "index": int(bundle.index), "locus_id": bundle.locus_id,
            "n_variants": bundle.n_variants,
            "variant_ids_sha256": diagnostics["variant_ids_sha256"],
            "matrix_hashes": diagnostics["matrix_hashes"],
            "maf_fit_policy": "reuse_maf_gen_all_tiers",
            "matrix_files": {
                "R_gen": "R_gen.npy", "in_sample": {"alias": "R_gen"},
                "1000g_eur": "R_fit.1000g_eur.npy",
                "1000g_mixed": "R_fit.1000g_mixed.npy",
            },
            "source_provenance": dict(bundle.source_provenance),
            "files": files,
        }
        content["bundle_sha256"] = sha256_json(content)
        manifest_text = json.dumps(content, sort_keys=True, indent=2) + "\n"
        (tmp / "bundle.json").write_text(manifest_text, encoding="utf-8")
        checksums = _tree_hashes(tmp)
        (tmp / "checksums.sha256").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items())),
            encoding="utf-8",
        )

        if destination.exists():
            if not destination.is_dir() or _tree_hashes(destination) != _tree_hashes(tmp):
                raise FileExistsError(f"refusing to replace non-identical bundle: {destination}")
            return destination
        os.replace(tmp, destination)
        return destination
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def read_locus_bundle(path: str | Path, *, mmap: bool = False) -> LocusBundle:
    """Read and checksum-validate a persisted bundle."""
    path = Path(path)
    manifest = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported locus-bundle schema")
    claimed = manifest.get("bundle_sha256")
    unsigned = dict(manifest)
    unsigned.pop("bundle_sha256", None)
    if claimed != sha256_json(unsigned):
        raise ValueError("bundle manifest self-checksum failed")
    for name, digest in manifest["files"].items():
        target = path / name
        if not target.is_file() or sha256_file(target) != digest:
            raise ValueError(f"bundle artifact checksum failed: {name}")
    expected_checksums = dict(manifest["files"])
    expected_checksums["bundle.json"] = sha256_file(path / "bundle.json")
    expected_text = "".join(
        f"{digest}  {name}\n" for name, digest in sorted(expected_checksums.items())
    )
    if (path / "checksums.sha256").read_text(encoding="utf-8") != expected_text:
        raise ValueError("bundle checksums.sha256 does not match the manifest/artifacts")
    variants = pl.read_parquet(path / "variants.parquet")
    if tuple(variants.columns) != VARIANT_COLUMNS:
        raise ValueError("bundle variant-table schema/order mismatch")
    mmap_mode = "r" if mmap else None
    R_gen = np.load(path / "R_gen.npy", mmap_mode=mmap_mode, allow_pickle=False)
    R_eur = np.load(path / "R_fit.1000g_eur.npy", mmap_mode=mmap_mode, allow_pickle=False)
    R_mixed = np.load(path / "R_fit.1000g_mixed.npy", mmap_mode=mmap_mode, allow_pickle=False)
    bundle = LocusBundle(
        index=int(manifest["index"]), locus_id=str(manifest["locus_id"]),
        chrom=variants["chrom"].to_numpy(), position=variants["position"].to_numpy(),
        a1=tuple(variants["a1"].to_list()), a2=tuple(variants["a2"].to_list()),
        variant_ids=tuple(variants["variant_id"].to_list()),
        maf_gen=variants["maf_gen"].to_numpy(), R_gen=R_gen,
        R_fit_by_tier={"in_sample": R_gen, "1000g_eur": R_eur, "1000g_mixed": R_mixed},
        source_provenance=manifest["source_provenance"], bundle_sha256=str(claimed),
    )
    diagnostics = validate_locus_bundle(bundle)
    if diagnostics["matrix_hashes"] != manifest["matrix_hashes"]:
        raise ValueError("bundle matrix-content hashes do not match the manifest")
    return bundle


def _role_for_locus(locus_id: str, frozen_split_path: str | Path) -> str:
    split = json.loads(Path(frozen_split_path).read_text(encoding="utf-8"))
    roles = {str(row["ld_id"]): str(row["role"]) for row in split["loci"]}
    if locus_id not in roles:
        raise ValueError(f"locus {locus_id} is absent from the frozen split")
    return roles[locus_id]


def load_real_locus(
    row: Mapping[str, Any], *, index: int, ld_dir: str | Path = "data/ukbb_ld",
    oos_dir: str | Path = "data/oos_ld", info_dir: str | Path = "data/ukbb_ld/baselineLF_info",
    frozen_split_path: str | Path = "config/frozen_locus_split.json",
    allow_final: bool = False,
) -> LocusBundle:
    """Load one real locus. ``final`` (sealed) loci are refused unless ``allow_final=True``.

    ``allow_final`` is used only by the DGP-v2 *production simulation* builder, which legitimately
    generates synthetic data on all 200 LD blocks *after* the one-shot exact-artifact evaluation has
    already been run and recorded; it never applies or refits the trust/resolve artifacts.
    """
    locus_id = str(row["prefix"])
    role = _role_for_locus(locus_id, frozen_split_path)
    if role == "final" and not allow_final:
        raise PermissionError(f"sealed final locus cannot be loaded by pilot-readiness code: {locus_id}")
    ld_dir, oos_dir, info_dir = Path(ld_dir), Path(oos_dir), Path(info_dir)
    block = window_block(locus_id, int(row["bp_start"]), int(row["bp_end"]),
                         data_dir=ld_dir, validate=True)
    kept_path = oos_dir / f"{locus_id}.kept.json"
    kept_doc = json.loads(kept_path.read_text(encoding="utf-8"))
    kept = np.asarray(kept_doc["kept"], dtype=int)
    if kept.ndim != 1 or kept.size == 0 or len(np.unique(kept)) != kept.size:
        raise ValueError("kept indices must be a non-empty unique vector")
    if int(kept.min()) < 0 or int(kept.max()) >= block.R.shape[0]:
        raise ValueError("kept indices are outside the windowed UKBB block")

    chrom = int(row["chrom"])
    lookup = load_baselinelf_af_for_windows(
        info_dir, [(chrom, int(row["bp_start"]), int(row["bp_end"]))]
    )
    maf_full, match_rate = pair_window_maf(block.snps, lookup)
    maf_kept = maf_full[kept]
    finite = np.flatnonzero(np.isfinite(maf_kept) & (maf_kept > 0.0) & (maf_kept <= 0.5))
    if finite.size < 5:
        raise ValueError("fewer than five finite-MAF variants remain after OOS alignment")

    R_gen = build_R_used(block.R[np.ix_(kept, kept)][np.ix_(finite, finite)])
    R_fit: dict[str, np.ndarray] = {"in_sample": R_gen}
    source_files = {
        "ukbb_npz": ld_dir / f"{locus_id}.npz", "ukbb_metadata": ld_dir / f"{locus_id}.gz",
        "kept": kept_path, "baseline_maf": info_dir / f"UKBB.{chrom}.info",
    }
    for tier in ("1000g_eur", "1000g_mixed"):
        tier_path = oos_dir / f"{locus_id}.{tier}.npz"
        with np.load(tier_path, allow_pickle=False) as loaded:
            raw = np.asarray(loaded["R"], dtype=np.float64)
        if raw.shape != (kept.size, kept.size):
            raise ValueError(f"{tier} matrix shape {raw.shape} != kept count {kept.size}")
        R_fit[tier] = build_R_used(raw[np.ix_(finite, finite)])
        source_files[tier] = tier_path

    snps = block.snps.iloc[kept[finite]].reset_index(drop=True)
    chrom_vec = snps["CHR"].to_numpy(dtype=np.int32)
    pos = snps["BP"].to_numpy(dtype=np.int64)
    a1 = tuple(str(x).upper() for x in snps["A1"].to_list())
    a2 = tuple(str(x).upper() for x in snps["A2"].to_list())
    variant_ids = tuple(f"{int(c)}:{int(bp)}:{x}:{y}" for c, bp, x, y in zip(chrom_vec, pos, a1, a2))
    provenance = {
        "role": role, "manifest_row": dict(row), "maf_match_rate_before_oos_filter": match_rate,
        "kept_count": int(kept.size), "finite_maf_count": int(finite.size),
        "kept_sha256": sha256_json([int(x) for x in kept]),
        "finite_maf_indices_sha256": sha256_json([int(x) for x in finite]),
        "source_sha256": {name: sha256_file(path) for name, path in source_files.items()},
    }
    return LocusBundle(
        index=index, locus_id=locus_id, chrom=chrom_vec, position=pos, a1=a1, a2=a2,
        variant_ids=variant_ids, maf_gen=np.asarray(maf_kept[finite], dtype=np.float64),
        R_gen=R_gen, R_fit_by_tier=R_fit, source_provenance=provenance,
    ).validated()
