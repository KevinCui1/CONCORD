"""Structural validation for the explicit Linux container lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from concord.harness.locus_bundle import sha256_file

_MD5 = re.compile(r"^[0-9a-f]{32}$")


def validate_explicit_linux_lock(path: str | Path) -> dict[str, object]:
    path = Path(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines or lines[0] != "@EXPLICIT":
        raise ValueError("lock must begin with @EXPLICIT after comments")
    urls = lines[1:]
    if not urls or len(urls) != len(set(urls)):
        raise ValueError("lock package URLs must be non-empty and unique")
    filenames: list[str] = []
    platforms: set[str] = set()
    for raw in urls:
        parsed = urlparse(raw)
        if parsed.scheme != "https" or parsed.netloc != "conda.anaconda.org":
            raise ValueError(f"lock URL is not an HTTPS conda host URL: {raw}")
        if not _MD5.fullmatch(parsed.fragment):
            raise ValueError(f"lock URL lacks an exact MD5 fragment: {raw}")
        parts = Path(parsed.path).parts
        if "conda-forge" not in parts:
            raise ValueError(f"lock URL is not from conda-forge: {raw}")
        platform = next((x for x in ("linux-64", "noarch") if x in parts), None)
        if platform is None:
            raise ValueError(f"lock URL is not linux-64/noarch: {raw}")
        platforms.add(platform); filenames.append(Path(parsed.path).name)
    required = {
        "python_3_11": any(x.startswith("python-3.11.") for x in filenames),
        "r_base_4_5_2": any(x.startswith("r-base-4.5.2-") for x in filenames),
        "boto3": any(x.startswith("boto3-") for x in filenames),
        "numpy": any(x.startswith("numpy-") for x in filenames),
        "scipy": any(x.startswith("scipy-") for x in filenames),
        "pyarrow": any(x.startswith("pyarrow-") for x in filenames),
    }
    if not all(required.values()):
        raise ValueError(f"lock is missing required runtime packages: {required}")
    return {
        "schema_version": "concord-linux-lock-validation-v1",
        "sha256": sha256_file(path), "package_count": len(urls),
        "platforms": sorted(platforms), "all_urls_https": True,
        "all_records_hash_bound": True, "required_packages": required,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("path")
    args = ap.parse_args(argv)
    print(json.dumps(validate_explicit_linux_lock(args.path), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
