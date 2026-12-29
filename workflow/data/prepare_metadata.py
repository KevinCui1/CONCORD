"""Fetch SNP tables and the 22 allele-frequency files for the K=1 campaign."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess
import tarfile

from workflow.data.acquire_ukbb_ld import PREFIX, _sha256, s3_object_url

LD = Path("data/ukbb_ld")
ARCHIVE = "baselineLF_v2.2.UKB.tar.gz"


def download(path, size):
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "4",
                "-C",
                "-",
                "-o",
                str(partial),
                s3_object_url(PREFIX + path.name),
            ],
            check=True,
        )
        if partial.stat().st_size != size:
            raise ValueError(f"incomplete download: {partial}")
        partial.replace(path)
    if path.stat().st_size != size:
        raise ValueError(f"unexpected size: {path}")


def prepare():
    with Path("data/reference_files.csv").open() as f:
        records = {
            Path(r["path"]): r
            for r in csv.DictReader(f)
            if r["path"].startswith(LD.as_posix() + "/")
        }
    with (LD / "inventory.csv").open() as f:
        size = next(int(r["size_bytes"]) for r in csv.DictReader(f) if r["key"] == PREFIX + ARCHIVE)
    missing = {p.name: p for p in records if p.suffix == ".info" and not p.exists()}
    if missing:
        archive = LD / ARCHIVE
        download(archive, size)
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if name not in missing or not member.isfile():
                    continue
                path = missing.pop(name)
                if member.size != int(records[path]["size_bytes"]):
                    raise ValueError(f"unexpected archive member size: {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".part")
                with tar.extractfile(member) as src, partial.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                partial.replace(path)
                if not missing:
                    break
        if missing:
            raise ValueError(f"missing baselineLF files: {sorted(missing)}")
    for path, record in records.items():
        if path.suffix == ".gz":
            download(path, int(record["size_bytes"]))
        if _sha256(path) != record["sha256"]:
            raise ValueError(f"metadata checksum mismatch: {path}")
    print(f"Verified {len(records)} metadata files")


if __name__ == "__main__":
    prepare()
