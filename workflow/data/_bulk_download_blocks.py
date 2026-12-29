"""Download distinct UKBB-LD matrices concurrently and resume partial transfers."""

from __future__ import annotations

import argparse
import csv
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from workflow.data.acquire_ukbb_ld import PREFIX, _sha256, s3_object_url, write_provenance_csv

# stall guard: abort a transfer only if it falls below 8 KB/s for 180 s (a true stall, not just slow)
SPEED_LIMIT = "8000"
SPEED_TIME = "180"
MAX_ATTEMPTS = 40          # per file; each attempt resumes from the partial
DEFAULT_WORKERS = 4        # concurrent DISTINCT files; the host cap is aggregate, not per-stream


def _resumable_get(url: str, dest: Path) -> None:
    """curl with resume + stall-abort + retry; raises CalledProcessError only on a hard failure."""
    cmd = ["curl", "-sS", "--fail", "-C", "-",
           "--retry", "8", "--retry-delay", "5", "--retry-all-errors",
           "--speed-limit", SPEED_LIMIT, "--speed-time", SPEED_TIME,
           "-o", str(dest), url]
    subprocess.run(cmd, check=True)


def _is_valid_npz(path: Path) -> bool:
    """A real .npz opens as a zip with a non-empty member list (catches truncation / torn writes)."""
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def _fetch_to_size(url: str, dest: Path, expected: int | None) -> int:
    """Download (resuming) until the file reaches ``expected`` bytes AND validates as a real npz.

    A size-right-but-corrupt file is deleted so the next attempt re-fetches it from scratch.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if dest.exists() and expected is not None and dest.stat().st_size == expected:
            if _is_valid_npz(dest):
                return dest.stat().st_size
            dest.unlink()  # right size but not a valid zip -> torn write; re-fetch clean
        try:
            _resumable_get(url, dest)
        except subprocess.CalledProcessError:
            time.sleep(min(60, 5 * attempt))   # backoff, then resume
            continue
        if expected is None or dest.stat().st_size == expected:
            if _is_valid_npz(dest):
                return dest.stat().st_size
            if dest.exists():
                dest.unlink()
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"failed to fully fetch/validate {url}: have "
                       f"{dest.stat().st_size if dest.exists() else 0} / {expected} after "
                       f"{MAX_ATTEMPTS} attempts")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--dest", default="data/ukbb_ld")
    ap.add_argument("--inventory", default="data/ukbb_ld/inventory.csv")
    ap.add_argument("--provenance", default="results/work/blocks.csv")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--verify-against", type=Path, help="recorded block checksums")
    args = ap.parse_args()
    recorded = {}
    if args.verify_against:
        with args.verify_against.open() as f:
            recorded = {r["key"]: r["sha256"] for r in csv.DictReader(f)}

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    sizes = {}
    with open(args.inventory) as fh:
        for r in csv.DictReader(fh):
            sizes[r["key"]] = int(r["size_bytes"])
    prefixes = [l.strip() for l in Path(args.prefixes).read_text().splitlines() if l.strip()]
    print(f"bulk download: {len(prefixes)} regions -> {dest_dir} ({args.workers} workers; "
          f"resumable; validated; stall-abort {SPEED_LIMIT}B/s/{SPEED_TIME}s)", flush=True)

    t0 = time.time()
    lock = threading.Lock()
    counter = {"done": 0, "skip": 0, "new_bytes": 0}

    def _process(pre: str) -> dict:
        key = PREFIX + pre + ".npz"
        dest = dest_dir / f"{pre}.npz"
        expected = sizes.get(key)
        skipped = (dest.exists() and expected is not None
                   and dest.stat().st_size == expected and _is_valid_npz(dest))
        if not skipped:
            size = _fetch_to_size(s3_object_url(key), dest, expected)
        else:
            size = dest.stat().st_size
        row = {"key": key, "s3_url": s3_object_url(key), "last_modified": "",
               "size_bytes": dest.stat().st_size, "sha256": _sha256(dest),
               "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if args.verify_against and recorded.get(key) != row["sha256"]:
            raise ValueError(f"matrix checksum mismatch: {key}")
        with lock:
            counter["done"] += 1
            if skipped:
                counter["skip"] += 1
            else:
                counter["new_bytes"] += size
            el = time.time() - t0
            rate = counter["new_bytes"] / 1e6 / max(el, 1)
            remaining = (len(prefixes) - counter["done"])
            eta_h = remaining * (sum(sizes.values()) / max(len(sizes), 1)) / 1e6 / max(rate, 0.01) / 3600
            print(f"[{counter['done']}/{len(prefixes)}] {pre}  "
                  f"new={counter['new_bytes']/1e9:.1f}GB skip={counter['skip']} "
                  f"{el/60:.0f}min {rate:.2f}MB/s(agg) ETA~{eta_h:.1f}h", flush=True)
        return row

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process, pre): pre for pre in prefixes}
        for fut in as_completed(futs):
            rows.append(fut.result())   # a hard failure re-raises here and aborts the run

    write_provenance_csv(rows, args.provenance)
    print(f"DONE: {len(prefixes)} regions ({counter['skip']} pre-existing valid), "
          f"{counter['new_bytes']/1e9:.1f}GB new in {(time.time()-t0)/60:.0f}min -> {args.provenance}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
