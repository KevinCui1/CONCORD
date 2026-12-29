from __future__ import annotations

from pathlib import Path

import pytest

from concord.harness.locus_bundle import sha256_file
from workflow.cluster.storage import S3ArtifactStore


class _NotFound(Exception):
    response = {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}}


class _Paginator:
    def __init__(self, client): self.client = client
    def paginate(self, *, Bucket, Prefix):
        return [{"Contents": [{"Key": k} for k in sorted(self.client.objects) if k.startswith(Prefix)]}]


class _Client:
    def __init__(self): self.objects = {}; self.upload_order = []
    def head_object(self, *, Bucket, Key):
        if Key not in self.objects: raise _NotFound()
        return {"Metadata": dict(self.objects[Key][1])}
    def upload_file(self, filename, bucket, key, ExtraArgs):
        self.objects[key] = (Path(filename).read_bytes(), dict(ExtraArgs["Metadata"]))
        self.upload_order.append(key)
    def download_file(self, bucket, key, filename): Path(filename).write_bytes(self.objects[key][0])
    def get_paginator(self, name): return _Paginator(self)


def test_s3_upload_is_idempotent_checksum_bound_and_completion_last(tmp_path):
    client = _Client(); store = S3ArtifactStore("https://s3.invalid", "bucket", client=client)
    local = tmp_path / "locus"; (local / "cell=x").mkdir(parents=True)
    (local / "cell=x" / "0.parquet").write_bytes(b"replicate")
    (local / "locus.complete.json").write_text("{}\n")
    first = store.upload_locus("concord/run/locus=000", local)
    assert first["uploaded"] == 2
    assert client.upload_order[-1].endswith("locus.complete.json")
    second = store.upload_locus("concord/run/locus=000", local)
    assert second["verified_existing"] == 2 and len(client.upload_order) == 2
    # A copied metadata value cannot conceal a different remote body.
    key = "concord/run/locus=000/cell=x/0.parquet"
    client.objects[key] = (b"remote corruption", client.objects[key][1])
    with pytest.raises(FileExistsError, match="body disagrees"):
        store.upload_locus("concord/run/locus=000", local)
    client.objects[key] = (b"replicate", client.objects[key][1])
    (local / "cell=x" / "0.parquet").write_bytes(b"changed")
    with pytest.raises(FileExistsError, match="clobber"):
        store.upload_locus("concord/run/locus=000", local)


def test_s3_download_verifies_metadata_and_prefix_layout(tmp_path):
    client = _Client(); store = S3ArtifactStore("https://s3.invalid", "bucket", client=client)
    source = tmp_path / "source"; source.write_bytes(b"bundle")
    store.put_file_idempotent(source, "concord/run/bundles/locus=000/bundle.json")
    written = store.download_prefix("concord/run/bundles/locus=000", tmp_path / "download")
    assert len(written) == 1 and written[0].read_bytes() == b"bundle"
    client.objects["concord/run/bundles/locus=000/bundle.json"] = (b"tampered", {"sha256": sha256_file(source)})
    with pytest.raises(ValueError, match="verification"):
        store.download_prefix("concord/run/bundles/locus=000", tmp_path / "bad")


def test_s3_rejects_unsafe_keys(tmp_path):
    store = S3ArtifactStore("https://s3.invalid", "bucket", client=_Client())
    source = tmp_path / "source"; source.write_bytes(b"x")
    with pytest.raises(ValueError, match="unsafe"):
        store.put_file_idempotent(source, "../other-run/object")
