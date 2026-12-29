"""Build the European and mixed European/South Asian sample lists from Phase 3."""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
from pathlib import Path

from workflow.data.acquire_ukbb_ld import _curl  # reuse the checksummed anonymous curl helper

BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/"
PANEL_FILE = "integrated_call_samples_v3.20130502.ALL.panel"
PANEL_URL = BASE + PANEL_FILE

# Per-chromosome genotype VCF URL (streamed by region in build_oos_ld.py via the remote .tbi).
VCF_TEMPLATE = (BASE + "ALL.chr{chrom}.phase3_shapeit2_mvncall_integrated_v5b."
                "20130502.genotypes.vcf.gz")

EUR_POPS = {"CEU", "TSI", "FIN", "GBR", "IBS"}
SAS_POPS = {"GIH", "PJL", "BEB", "STU", "ITU"}

PROVENANCE_HEADER = ["artifact", "url", "size_bytes", "sha256", "n_samples", "downloaded_utc"]


def vcf_url(chrom: int | str) -> str:
    return VCF_TEMPLATE.format(chrom=chrom)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_panel(text: str) -> list[dict]:
    """Parse the .panel TSV into rows {sample, pop, super_pop, gender}."""
    rows = []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0].split("\t")
    hi = {name: i for i, name in enumerate(header)}
    for ln in lines[1:]:
        f = ln.split("\t")
        rows.append({"sample": f[hi["sample"]], "pop": f[hi["pop"]],
                     "super_pop": f[hi["super_pop"]]})
    return rows


def sample_lists(rows: list[dict]) -> dict[str, list[str]]:
    """Return {'eur': [...], 'sas': [...], 'mixed': [...]} sample-ID lists (sorted, deterministic)."""
    eur = sorted(r["sample"] for r in rows if r["super_pop"] == "EUR")
    sas = sorted(r["sample"] for r in rows if r["super_pop"] == "SAS")
    return {"eur": eur, "sas": sas, "mixed": sorted(eur + sas)}


def acquire(dest_dir: str | Path) -> dict:
    """Download the panel, write eur/mixed sample lists, and a provenance row per artifact."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    panel_path = dest / PANEL_FILE
    if not panel_path.exists():
        _curl(PANEL_URL, dest=panel_path)
    text = panel_path.read_text()
    rows = parse_panel(text)
    lists = sample_lists(rows)

    # Sanity: phase3 canonical counts (EUR 503, SAS 489). Assert to catch a corrupt/changed panel.
    if len(lists["eur"]) != 503 or len(lists["sas"]) != 489:
        raise SystemExit(
            f"STOP: unexpected 1000G panel counts EUR={len(lists['eur'])} (exp 503) "
            f"SAS={len(lists['sas'])} (exp 489). Check for changes in the reference panel.")

    prov = [{"artifact": PANEL_FILE, "url": PANEL_URL,
             "size_bytes": panel_path.stat().st_size,
             "sha256": _sha256_bytes(panel_path.read_bytes()),
             "n_samples": len(rows),
             "downloaded_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}]

    for tier in ("eur", "mixed"):
        lp = dest / f"samples.{tier}.txt"
        body = "\n".join(lists[tier]) + "\n"
        lp.write_text(body)
        prov.append({"artifact": lp.name, "url": "(derived from panel)",
                     "size_bytes": lp.stat().st_size, "sha256": _sha256_bytes(body.encode()),
                     "n_samples": len(lists[tier]),
                     "downloaded_utc": prov[0]["downloaded_utc"]})

    prov_path = dest / "provenance.run.csv"
    with prov_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PROVENANCE_HEADER)
        w.writeheader()
        for r in prov:
            w.writerow(r)
    return {"eur": len(lists["eur"]), "sas": len(lists["sas"]), "mixed": len(lists["mixed"]),
            "provenance": str(prov_path)}


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("panel", help="download panel + write eur/mixed sample lists")
    pp.add_argument("--dest", default="data/1000g")
    args = p.parse_args(argv)
    if args.cmd == "panel":
        info = acquire(args.dest)
        print(f"1000G panel: EUR={info['eur']} SAS={info['sas']} mixed={info['mixed']} "
              f"-> {info['provenance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
