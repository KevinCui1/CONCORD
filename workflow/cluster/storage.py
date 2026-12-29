"""Local and S3-compatible artifact backends.

S3 integrity is bound to explicit SHA-256 object metadata; ETags are never treated as checksums.
Uploads are idempotent and expose ``locus.complete.json`` only after every other object verifies.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any

from concord.harness.locus_bundle import sha256_file


@dataclass(frozen=True)
class LocalArtifactStore:
    root: Path

    def run_dir(self, run_id: str) -> Path:
        path = self.root / "concord" / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def locus_dir(self, run_id: str, index: int) -> Path:
        path = self.run_dir(run_id) / f"locus={int(index):03d}"
        path.mkdir(parents=True, exist_ok=True)
        return path


class S3ArtifactStore:
    """Minimal boto3-backed transport with duplicate-safe SHA-256 semantics."""

    def __init__(self, endpoint_url: str, bucket: str, *, client=None):
        if not endpoint_url or not bucket:
            raise ValueError("S3 endpoint and bucket are required")
        self.endpoint_url, self.bucket = endpoint_url, bucket
        if client is None:
            import boto3
            from botocore.config import Config
            client = boto3.client(
                "s3", endpoint_url=endpoint_url,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
            )
        self.client = client

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("CONCORD_S3_ENDPOINT", ""),
                   os.environ.get("CONCORD_S3_BUCKET", ""))

    def _head(self, key: str) -> dict[str, Any] | None:
        self._validate_key(key)
        try:
            return self.client.head_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            response = getattr(exc, "response", {})
            code = str(response.get("Error", {}).get("Code", ""))
            status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
                return None
            raise

    @staticmethod
    def _validate_key(key: str) -> None:
        path = PurePosixPath(key)
        if not key or path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError(f"unsafe S3 object key: {key!r}")

    def download_file(self, key: str, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        head = self._head(key)
        if head is None:
            raise FileNotFoundError(f"S3 object absent: s3://{self.bucket}/{key}")
        self.client.download_file(self.bucket, key, str(destination))
        expected = head.get("Metadata", {}).get("sha256")
        if not expected or sha256_file(destination) != expected:
            destination.unlink(missing_ok=True)
            raise ValueError(f"S3 SHA-256 metadata verification failed: {key}")
        return destination

    def download_prefix(self, prefix: str, destination: str | Path) -> list[Path]:
        prefix = prefix.rstrip("/") + "/"
        destination = Path(destination)
        paginator = self.client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys.extend(str(obj["Key"]) for obj in page.get("Contents", []))
        if not keys:
            raise FileNotFoundError(f"S3 prefix is empty: s3://{self.bucket}/{prefix}")
        written = []
        for key in sorted(keys):
            rel = PurePosixPath(key.removeprefix(prefix))
            if not rel.parts or rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe S3 key beneath bundle prefix: {key}")
            written.append(self.download_file(key, destination.joinpath(*rel.parts)))
        return written

    def put_file_idempotent(self, path: str | Path, key: str) -> str:
        path = Path(path)
        self._validate_key(key)
        digest = sha256_file(path)
        existing = self._head(key)
        if existing is not None:
            if existing.get("Metadata", {}).get("sha256") != digest:
                raise FileExistsError(f"refusing to clobber non-identical S3 object: {key}")
            # Metadata alone is not proof that the stored body is identical. Download an
            # existing object and hash it before treating a duplicate task as successful.
            with tempfile.TemporaryDirectory(prefix="concord-s3-verify-") as td:
                remote = Path(td) / "object"
                self.client.download_file(self.bucket, key, str(remote))
                if sha256_file(remote) != digest:
                    raise FileExistsError(
                        f"refusing to accept S3 object whose body disagrees with SHA-256 metadata: {key}"
                    )
            return "verified_existing"
        self.client.upload_file(
            str(path), self.bucket, key, ExtraArgs={"Metadata": {"sha256": digest}}
        )
        head = self._head(key)
        if head is None or head.get("Metadata", {}).get("sha256") != digest:
            raise RuntimeError(f"uploaded S3 object failed SHA-256 metadata verification: {key}")
        return "uploaded"

    def upload_locus(self, prefix: str, local_dir: str | Path) -> dict[str, int]:
        local_dir = Path(local_dir)
        completion = local_dir / "locus.complete.json"
        if not completion.is_file():
            raise ValueError("locus results are incomplete: locus.complete.json absent")
        files = [p for p in sorted(local_dir.rglob("*")) if p.is_file() and p != completion]
        counts = {"uploaded": 0, "verified_existing": 0}
        for path in [*files, completion]:
            rel = path.relative_to(local_dir).as_posix()
            status = self.put_file_idempotent(path, f"{prefix.rstrip('/')}/{rel}")
            counts[status] += 1
        return counts


def artifact_store(kind: str, root: str | Path | None = None):
    if kind == "local":
        if root is None:
            raise ValueError("local storage requires an output root")
        return LocalArtifactStore(Path(root))
    if kind == "s3":
        return S3ArtifactStore.from_env()
    raise ValueError("storage kind must be 'local' or 's3'")
