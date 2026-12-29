"""Retrieve indexed windows of Pan-UKBB summary statistics for selected traits."""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import subprocess
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
BUCKET = "https://pan-ukb-us-east-1.s3.amazonaws.com/sumstats_flat_files"
OOS_ENV = "oos-tools"                       # conda env providing htslib `tabix`
OUT_DIR = ROOT / "data" / "panukbb"
# tabix downloads each remote `.tbi` index into its working directory; point that at a dedicated
# (git-ignored) cache under the data tree so the indices never litter the repo root. Mirrors the
# existing `data/1000g/tbi/` layout.
TBI_CACHE = OUT_DIR / "tbi"
MANIFEST = ROOT / "results" / "studies" / "M2.0_stress_benchmark" / "manifest.json"

# Column positions vary by trait, so resolve the EUR fields by name.
NEEDED = ["chr", "pos", "ref", "alt", "af_EUR", "beta_EUR", "se_EUR",
          "neglog10_pval_EUR", "low_confidence_EUR"]

# Pan-UKBB file stems for the ten study traits.
TRAITS: dict[str, str] = {
    "height": "continuous-50-both_sexes-irnt",
    "bmi": "continuous-21001-both_sexes-irnt",
    "creatinine_egfr": "biomarkers-30700-both_sexes-irnt",
    "rbc": "continuous-30010-both_sexes-irnt",
    "ldl": "biomarkers-30780-both_sexes-irnt",
    "mcv": "continuous-30040-both_sexes-irnt",
    "platelet": "continuous-30080-both_sexes-irnt",
    "sbp": "continuous-4080-both_sexes-irnt",
    "dbp": "continuous-4079-both_sexes-irnt",
    "urate": "biomarkers-30880-both_sexes-irnt",
}


def _url(stem: str) -> str:
    return f"{BUCKET}/{stem}.tsv.bgz"


def _exists(url: str) -> bool:
    r = subprocess.run(["curl", "-s", "-m", "20", "-o", "/dev/null", "-w", "%{http_code}",
                        "-r", "0-0", url], capture_output=True, text=True)
    return r.stdout.strip() in {"200", "206"}


def _http_meta(url: str) -> dict:
    r = subprocess.run(["curl", "-sI", "-m", "20", url], capture_output=True, text=True)
    meta = {}
    for line in r.stdout.splitlines():
        k, _, v = line.partition(":")
        if k.strip().lower() in {"last-modified", "etag", "content-length"}:
            meta[k.strip().lower()] = v.strip()
    return meta


def _regions(manifest: Path) -> list[str]:
    """One `chr:start-end` region per M2-manifest locus (deduplicated, sorted)."""
    loci = json.loads(manifest.read_text())["loci"]
    regs = {f"{d['chrom']}:{int(d['bp_start'])}-{int(d['bp_end'])}" for d in loci}
    return sorted(regs, key=lambda s: (int(s.split(":")[0]), int(s.split(":")[1].split("-")[0])))


def _header_index(url: str, *, env: str) -> dict[str, int]:
    """Resolve 0-based column indices for the NEEDED fields from this file's own header line.

    bgzip is gzip-compatible, so a small byte-range of the file decompresses to (at least) the header
    line; we split it on tabs and map each NEEDED name to its position. Raises if any field is absent
    (guards against a phenotype that lacks an EUR analysis).
    """
    proc = subprocess.run(
        ["conda", "run", "-n", env, "bash", "-c",
         f"curl -s -m 30 -r 0-200000 '{url}' | gzip -dc 2>/dev/null | head -1"],
        capture_output=True, text=True)
    header = proc.stdout.rstrip("\n").split("\t")
    pos = {name: i for i, name in enumerate(header)}
    missing = [n for n in NEEDED if n not in pos]
    if missing:
        raise RuntimeError(f"{url}: header missing columns {missing} (have {header[:6]}...)")
    return {n: pos[n] for n in NEEDED}


def _tabix(url: str, regions: list[str], *, env: str, retries: int = 4) -> str:
    """Run `tabix url <regions...>` with retries (remote S3 drops long multi-seek connections)."""
    import time
    TBI_CACHE.mkdir(parents=True, exist_ok=True)             # tabix caches the remote .tbi here, not CWD
    last = ""
    for attempt in range(retries):
        proc = subprocess.run(["conda", "run", "-n", env, "tabix", url, *regions],
                              capture_output=True, text=True, cwd=str(TBI_CACHE))
        if proc.returncode == 0:
            return proc.stdout
        last = proc.stderr[:300]
        time.sleep(2.0 * (attempt + 1))                     # back off before retrying this batch
    raise RuntimeError(f"tabix failed after {retries} tries for {url}\nregions={regions[:3]}...\n{last}")


def fetch_trait(stem: str, regions: list[str], *, env: str = OOS_ENV) -> pl.DataFrame:
    """Tabix-fetch all locus windows for one trait, batched per chromosome with retries.

    A single tabix call spanning all 200 genome-wide regions makes one long-lived connection with
    many seeks across the ~1.4 GB file; S3 aborts it mid-stream. Batching per chromosome bounds each
    connection's seek span and lets a dropped connection retry just that chromosome.
    """
    url = _url(stem)
    ci = _header_index(url, env=env)                        # 0-based, resolved per-file by name
    by_chr: dict[int, list[str]] = {}
    for r in regions:
        by_chr.setdefault(int(r.split(":")[0]), []).append(r)
    out_lines: list[str] = []
    for chrom in sorted(by_chr):
        out_lines.append(_tabix(url, by_chr[chrom], env=env))
    text = "".join(out_lines)
    rows: list[dict] = []
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) <= ci["low_confidence_EUR"]:
            continue
        beta, se = f[ci["beta_EUR"]], f[ci["se_EUR"]]
        if beta == "NA" or se == "NA" or f[ci["af_EUR"]] == "NA":
            continue                                        # no EUR association at this variant
        if f[ci["low_confidence_EUR"]].lower() == "true":
            continue                                        # Pan-UKBB low-confidence flag
        try:
            b, s, af = float(beta), float(se), float(f[ci["af_EUR"]])
        except ValueError:
            continue
        if s <= 0 or not (0.0 < af < 1.0):
            continue
        rows.append({"chr": int(f[ci["chr"]]), "pos": int(f[ci["pos"]]),
                     "ref": f[ci["ref"]], "alt": f[ci["alt"]],
                     "beta": b, "se": s, "af_alt": af, "z": b / s})
    df = pl.DataFrame(rows) if rows else pl.DataFrame(
        schema={"chr": pl.Int64, "pos": pl.Int64, "ref": pl.Utf8, "alt": pl.Utf8,
                "beta": pl.Float64, "se": pl.Float64, "af_alt": pl.Float64, "z": pl.Float64})
    # A variant can fall in two overlapping 3-Mb windows; dedup on the variant key.
    return df.unique(subset=["chr", "pos", "ref", "alt"], keep="first").sort(["chr", "pos"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traits", nargs="*", default=None,
                    help="subset of trait names (default: all in TRAITS)")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    regions = _regions(Path(args.manifest))
    trait_names = args.traits or list(TRAITS)
    prov_path = out_dir / "provenance.run.csv"
    prov_rows: list[dict] = []

    for name in trait_names:
        stem = TRAITS[name]
        url = _url(stem)
        if not _exists(url):
            print(f"[skip] {name}: {url} not found (404)")
            prov_rows.append({"trait": name, "stem": stem, "url": url, "status": "not_found",
                              "n_rows": 0, "fetched_utc": _dt.datetime.now(_dt.timezone.utc).isoformat()})
            continue
        df = fetch_trait(stem, regions)
        out = out_dir / f"{name}.parquet"
        df.write_parquet(out)
        meta = _http_meta(url)
        prov_rows.append({"trait": name, "stem": stem, "url": url, "status": "ok",
                          "n_rows": df.height, "etag": meta.get("etag", ""),
                          "last_modified": meta.get("last-modified", ""),
                          "fetched_utc": _dt.datetime.now(_dt.timezone.utc).isoformat()})
        print(f"[ok]   {name}: {df.height} variants -> {out}")

    # Merge provenance (keep rows for traits not fetched this run; refresh the ones we did).
    fields = ["trait", "stem", "url", "status", "n_rows", "etag", "last_modified", "fetched_utc"]
    merged: dict[str, dict] = {}
    if prov_path.exists():
        with prov_path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                merged[row["trait"]] = row
    for r in prov_rows:
        merged[r["trait"]] = {k: r.get(k, "") for k in fields}
    with prov_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for trait in sorted(merged):
            w.writerow({k: merged[trait].get(k, "") for k in fields})
    print(f"provenance -> {prov_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
