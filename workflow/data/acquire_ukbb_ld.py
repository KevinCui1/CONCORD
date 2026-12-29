"""Download paired PolyFun SNP tables and LD matrices from the public S3 bucket."""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "broad-alkesgroup-ukbb-ld"
BASE_URL = f"https://{BUCKET}.s3.amazonaws.com/"
PREFIX = "UKBB_LD/"
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

# Equivalent unsigned S3 commands.
AWS_CLI_LIST = f"aws s3 ls --no-sign-request s3://{BUCKET}/{PREFIX}"
AWS_CLI_CP = f"aws s3 cp --no-sign-request s3://{BUCKET}/{PREFIX}<key> ."

PROVENANCE_HEADER = [
    "key",
    "s3_url",
    "last_modified",
    "size_bytes",
    "sha256",
    "downloaded_utc",
]


def _curl(url: str, dest: Path | None = None, max_time: int = 600) -> bytes:
    """GET ``url`` anonymously via curl. If ``dest`` given, stream to file and return b''."""
    cmd = ["curl", "-sS", "--fail", "--max-time", str(max_time),
           "--retry", "4", "--retry-delay", "3", "--retry-connrefused"]
    if dest is not None:
        cmd += ["-o", str(dest), url]
        subprocess.run(cmd, check=True)
        return b""
    out = subprocess.run(cmd + [url], check=True, capture_output=True)
    return out.stdout


def s3_object_url(key: str) -> str:
    return BASE_URL + urllib.parse.quote(key)


def list_inventory(prefix: str = PREFIX, max_pages: int | None = None) -> list[dict]:
    """Return all objects under ``prefix`` as dicts (key, size_bytes, last_modified, etag).

    Paginates the anonymous ListBucketV2 API. ``max_pages`` caps pages (None = all).
    """
    items: list[dict] = []
    token: str | None = None
    page = 0
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        xml = _curl(BASE_URL + "?" + urllib.parse.urlencode(q), max_time=60)
        root = ET.fromstring(xml)
        for c in root.findall(_S3_NS + "Contents"):
            items.append(
                {
                    "key": c.find(_S3_NS + "Key").text,
                    "size_bytes": int(c.find(_S3_NS + "Size").text),
                    "last_modified": c.find(_S3_NS + "LastModified").text,
                    "etag": c.find(_S3_NS + "ETag").text.strip('"'),
                }
            )
        page += 1
        tok = root.find(_S3_NS + "NextContinuationToken")
        token = tok.text if tok is not None else None
        if token is None or (max_pages is not None and page >= max_pages):
            break
    return items


def write_inventory_csv(items: list[dict], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "size_bytes", "last_modified", "etag"])
        w.writeheader()
        for it in sorted(items, key=lambda d: d["key"]):
            w.writerow(it)
    return out_path


def region_blocks(items: list[dict]) -> dict[str, dict]:
    """Map region prefix -> {'.npz': item, '.gz': item} for LD region files (chr*_*_*)."""
    regions: dict[str, dict] = {}
    for it in items:
        key = it["key"]
        base = key[len(PREFIX):] if key.startswith(PREFIX) else key
        for ext in (".npz", ".gz"):
            if base.endswith(ext) and base.startswith("chr"):
                prefix = base[: -len(ext)]
                regions.setdefault(prefix, {})[ext] = it
    return regions


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def download_file(key: str, dest_dir: str | Path, expected_size: int | None = None,
                  overwrite: bool = False) -> dict:
    """Download one object ``PREFIX``-relative ``key`` into ``dest_dir``; return a provenance row.

    Refuses to silently overwrite an existing file (immutability) unless ``overwrite``.
    Verifies size against ``expected_size`` (from the inventory) when provided.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    full_key = key if key.startswith(PREFIX) else PREFIX + key
    rel_name = full_key[len(PREFIX):]
    dest = dest_dir / rel_name

    if dest.exists() and not overwrite:
        # Already cached: re-record provenance from the existing bytes, do not refetch.
        size = dest.stat().st_size
    else:
        _curl(s3_object_url(full_key), dest=dest)
        size = dest.stat().st_size

    if expected_size is not None and size != expected_size:
        raise ValueError(
            f"size mismatch for {full_key}: got {size}, expected {expected_size}"
        )
    return {
        "key": full_key,
        "s3_url": s3_object_url(full_key),
        "last_modified": "",  # filled by caller from inventory if available
        "size_bytes": size,
        "sha256": _sha256(dest),
        "downloaded_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def write_provenance_csv(rows: list[dict], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PROVENANCE_HEADER)
        w.writeheader()
        for r in sorted(rows, key=lambda d: d["key"]):
            w.writerow({k: r.get(k, "") for k in PROVENANCE_HEADER})
    return out_path


def acquire_regions(prefixes: list[str], dest_dir: str | Path, inventory: list[dict],
                    provenance_path: str | Path) -> list[dict]:
    """Download both files for each region prefix, verifying size & writing provenance."""
    by_key = {it["key"]: it for it in inventory}
    rows: list[dict] = []
    for pre in prefixes:
        for ext in (".gz", ".npz"):  # metadata first (cheap), then the LD matrix
            key = PREFIX + pre + ext
            inv = by_key.get(key)
            row = download_file(key, dest_dir, expected_size=inv["size_bytes"] if inv else None)
            if inv:
                row["last_modified"] = inv["last_modified"]
            rows.append(row)
    write_provenance_csv(rows, provenance_path)
    return rows


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inventory", help="list the bucket and write inventory.csv")
    pi.add_argument("--out", default="data/ukbb_ld/inventory.csv")
    pi.add_argument("--max-pages", type=int, default=None)

    pd_ = sub.add_parser("download", help="download region(s) and write provenance.csv")
    pd_.add_argument("--keys", nargs="+", required=True,
                     help="region prefixes, e.g. chr19_59000001_62000001")
    pd_.add_argument("--dest", default="data/ukbb_ld")
    pd_.add_argument("--provenance", default="data/ukbb_ld/provenance.csv")
    pd_.add_argument("--inventory", default="data/ukbb_ld/inventory.csv")

    args = p.parse_args(argv)
    if args.cmd == "inventory":
        items = list_inventory(max_pages=args.max_pages)
        path = write_inventory_csv(items, args.out)
        npz = [i for i in items if i["key"].endswith(".npz")]
        print(f"inventory: {len(items)} objects ({len(npz)} .npz regions) -> {path}")
    elif args.cmd == "download":
        inv: list[dict] = []
        inv_path = Path(args.inventory)
        if inv_path.exists():
            with inv_path.open(encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    inv.append({"key": r["key"], "size_bytes": int(r["size_bytes"]),
                                "last_modified": r["last_modified"]})
        rows = acquire_regions(args.keys, args.dest, inv, args.provenance)
        for r in rows:
            print(f"{r['size_bytes']:>13} B  {r['sha256'][:12]}  {r['key']}")
        print(f"provenance -> {args.provenance}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
