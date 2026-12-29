"""Store replicate inputs and reject attempts to reuse files with different simulation parameters."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from concord.harness.cell import Cell
from concord.harness.rss_simulate import SimResult

V2_DIAG_SCHEMA_VERSION = "dgp-v2-replicate-diag-v1"
V2_REQUIRED_DIAG_FIELDS = frozenset({
    "diag_schema_version", "dgp_version", "effect_model", "K", "vg_target",
    "realized_vg", "signs", "normalized_b", "quad_form_sRs", "magnitude", "norm_cap",
    "scaling_fallback", "fallback_reason", "per_causal_ncp", "causal_indices",
    "causal_variant_ids", "variant_ids_sha256", "causal_pair_ld",
    "causal_pair_ld_summary", "logical_seed", "seed_contract_version", "bit_generator",
    "named_substreams", "base_seed", "run_type", "run_namespace", "purpose", "locus_id",
    "placement", "ld_tier", "tau2", "rep", "cell_hash", "parquet_file", "parquet_sha256",
})


def _atomic_replace(tmp: Path, path: Path) -> None:
    """fsync ``tmp`` and atomically move it onto ``path`` (same filesystem)."""
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_ids_sha256(variant_ids: list[str]) -> str:
    payload = json.dumps(variant_ids, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write_parquet(df: pl.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to ``path`` atomically (temp sibling -> fsync -> os.replace)."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        df.write_parquet(tmp)
        _atomic_replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def atomic_write_text(text: str, path: str | Path, *, encoding: str = "utf-8") -> Path:
    """Write ``text`` to ``path`` atomically (temp sibling -> fsync -> os.replace)."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def cell_dir(results_dir: str | Path, cell: Cell) -> Path:
    """Return the directory for ``cell`` under ``results_dir`` (not created)."""
    return Path(results_dir) / f"cell={cell.hash}"


def write_manifest(results_dir: str | Path, cell: Cell) -> Path:
    """Write the cell manifest once; if present, require an exact match.

    Returns the manifest path.
    """
    d = cell_dir(results_dir, cell)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "manifest.json"
    payload = json.dumps(cell.manifest(), sort_keys=True, indent=2) + "\n"
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != payload:
            raise ValueError(
                f"manifest mismatch for cell hash {cell.hash}: same hash, different hyperparameters"
            )
        return path
    atomic_write_text(payload, path)
    return path


def write_replicate(
    results_dir: str | Path,
    cell: Cell,
    rep_id: int,
    result: SimResult,
    *,
    variant_ids: "np.ndarray | list | None" = None,
) -> Path:
    """Write one replicate's per-variant table as an immutable parquet.

    Raises ``FileExistsError`` if the replicate already exists (immutability).
    Also (idempotently) writes the cell manifest. Returns the parquet path.

    ``variant_ids`` (length p, e.g. ``chr:pos:a1:a2``) are stable identifiers persisted alongside the
    positional ``variant_index`` for the DGP_V2 multi-causal outputs. When ``None`` (the legacy K=1
    path) the parquet schema is UNCHANGED, so the immutable K=1 artifacts reproduce byte-for-byte.
    """
    write_manifest(results_dir, cell)
    d = cell_dir(results_dir, cell)
    path = d / f"{rep_id}.parquet"
    diag_path = d / f"{rep_id}.diag.json"
    if path.exists() or diag_path.exists():
        raise FileExistsError(
            f"refusing to overwrite immutable intermediate: {path} / {diag_path}"
        )

    p = result.z.shape[0]
    is_causal = np.zeros(p, dtype=bool)
    is_causal[result.causal_idx] = True
    cols = {"variant_index": np.arange(p, dtype=np.int64)}
    vids_list: list[str] | None = None
    if variant_ids is not None:
        vids = np.asarray(variant_ids, dtype=object)
        if vids.shape != (p,):
            raise ValueError(f"variant_ids must have length p={p}, got {vids.shape}")
        vids_list = [str(v) for v in vids.tolist()]
        if any(not v for v in vids_list) or len(set(vids_list)) != p:
            raise ValueError("variant_ids must be non-empty and unique within a locus")
        cols["variant_id"] = pl.Series("variant_id", vids_list, dtype=pl.Utf8)
    cols["z"] = result.z.astype(np.float64)
    cols["beta_true"] = result.beta.astype(np.float64)
    cols["is_causal"] = is_causal
    df = pl.DataFrame(cols)

    if cell.dgp_version == "v2":
        if vids_list is None:
            raise ValueError("DGP v2 persistence requires stable variant_ids")
        diag = dict(result.diag)
        diag.update({
            "diag_schema_version": V2_DIAG_SCHEMA_VERSION,
            "causal_indices": [int(i) for i in np.asarray(result.causal_idx, dtype=int)],
            "causal_variant_ids": [vids_list[int(i)] for i in result.causal_idx],
            "variant_ids_sha256": _stable_ids_sha256(vids_list),
            "rep": int(rep_id), "cell_hash": cell.hash, "parquet_file": path.name,
        })
        missing_pre = V2_REQUIRED_DIAG_FIELDS - set(diag) - {"parquet_sha256"}
        if missing_pre:
            raise ValueError(f"DGP v2 diagnostic is missing required fields: {sorted(missing_pre)}")

        # Write the parquet to a private sibling, hash the exact bytes, commit the sidecar, then
        # atomically expose the parquet LAST as the replicate completion marker. A crash can leave a
        # sidecar-only partial, but validation rejects it and the resume cleanup removes it.
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            df.write_parquet(tmp)
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            diag["parquet_sha256"] = _sha256_file(tmp)
            atomic_write_text(json.dumps(diag, sort_keys=True, indent=2) + "\n", diag_path)
            _atomic_replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    else:
        atomic_write_parquet(df, path)
    return path


def read_replicate(results_dir: str | Path, cell: Cell, rep_id: int) -> pl.DataFrame:
    """Read back a replicate parquet as a Polars DataFrame."""
    path = cell_dir(results_dir, cell) / f"{rep_id}.parquet"
    return pl.read_parquet(path)


def replicate_diag_path(results_dir: str | Path, cell: Cell, rep_id: int) -> Path:
    """Return the v2 diagnostic-sidecar path for ``rep_id`` (whether or not it exists)."""
    return cell_dir(results_dir, cell) / f"{rep_id}.diag.json"


def read_replicate_diag(results_dir: str | Path, cell: Cell, rep_id: int,
                        *, validate: bool = True) -> dict:
    """Read and optionally validate a v2 diagnostic sidecar against its parquet and cell."""
    path = replicate_diag_path(results_dir, cell, rep_id)
    diag = json.loads(path.read_text(encoding="utf-8"))
    if validate:
        missing = V2_REQUIRED_DIAG_FIELDS - set(diag)
        if missing:
            raise ValueError(f"v2 diagnostic missing fields: {sorted(missing)}")
        parquet = cell_dir(results_dir, cell) / f"{rep_id}.parquet"
        if diag["diag_schema_version"] != V2_DIAG_SCHEMA_VERSION:
            raise ValueError("unsupported v2 diagnostic schema version")
        if diag["cell_hash"] != cell.hash or int(diag["rep"]) != int(rep_id):
            raise ValueError("v2 diagnostic does not match requested cell/replicate")
        if diag["parquet_file"] != parquet.name or diag["parquet_sha256"] != _sha256_file(parquet):
            raise ValueError("v2 diagnostic/parquet checksum binding failed")
        df = pl.read_parquet(parquet)
        if "variant_id" not in df.columns:
            raise ValueError("v2 parquet is missing stable variant_id")
        vids = df["variant_id"].to_list()
        if diag["variant_ids_sha256"] != _stable_ids_sha256(vids):
            raise ValueError("v2 stable-ID checksum binding failed")
        causal = np.flatnonzero(df["is_causal"].to_numpy()).tolist()
        if causal != [int(i) for i in diag["causal_indices"]]:
            raise ValueError("v2 diagnostic causal indices disagree with parquet truth")
        if [vids[i] for i in causal] != list(diag["causal_variant_ids"]):
            raise ValueError("v2 diagnostic causal stable IDs disagree with parquet truth")
    return diag
