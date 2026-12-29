"""Generate or verify the checksum inventory for publication files."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "release" / "FILES.sha256"
EXCLUDED_PARTS = {".git", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publication_files() -> list[Path]:
    if (ROOT / ".git").exists():
        paths = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
        )
        files = {ROOT / os.fsdecode(name) for name in paths.split(b"\0") if name}
    else:
        files = set()
        for directory, dirs, names in os.walk(ROOT):
            parent = Path(directory)
            dirs[:] = [
                d
                for d in dirs
                if d not in EXCLUDED_PARTS | {".venv", "venv", ".mypy_cache"}
                and not d.endswith(".egg-info")
                and parent / d not in {ROOT / "results/work", ROOT / "figures/out"}
            ]
            files.update(parent / name for name in names if name != ".DS_Store")
    files.discard(INVENTORY)
    return sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())


def rendered_inventory() -> str:
    return "".join(
        f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in publication_files()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="replace release/FILES.sha256")
    args = parser.parse_args()
    for path in publication_files():
        if path.is_symlink() or not path.is_file():
            print(f"FAIL  missing file or symlink: {path.relative_to(ROOT)}")
            return 1
    expected = rendered_inventory()
    if args.write:
        INVENTORY.parent.mkdir(parents=True, exist_ok=True)
        INVENTORY.write_text(expected, encoding="utf-8")
        print(f"WROTE {len(expected.splitlines())} publication file hashes")
        return 0
    if not INVENTORY.is_file() or INVENTORY.read_text(encoding="utf-8") != expected:
        print("FAIL  release/FILES.sha256 is missing or stale")
        return 1
    print(f"PASS  {len(expected.splitlines())} publication file hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
