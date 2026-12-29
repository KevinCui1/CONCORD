"""Build aligned EUR and mixed-ancestry LD matrices from 1000 Genomes Phase 3."""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from workflow.data.acquire_1000g import vcf_url
from concord.harness.rused import build_R_used
from concord.harness.ukbb_ld import window_block

OOS_TOOLS_ENV = "oos-tools"
_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
PROV_HEADER = ["prefix", "tier", "vcf_url", "samples_sha256", "n_block", "n_kept",
               "kept_frac", "max_abs_mismatch", "bcftools_version", "built_utc"]


def is_strand_ambiguous(a1: str, a2: str) -> bool:
    """True for A/T or C/G SNPs (orientation unresolvable from alleles alone)."""
    return _COMPLEMENT.get(a1.upper()) == a2.upper()


def parse_gt_dosage(gt_fields: list[str]) -> np.ndarray:
    """Map a list of VCF GT strings to additive ALT dosage in {0,1,2} or NaN (missing).

    Counts '1' alleles in the genotype; biallelic only. Handles phased '|' and unphased '/'.
    """
    out = np.empty(len(gt_fields), dtype=np.float64)
    for i, gt in enumerate(gt_fields):
        g = gt.split(":", 1)[0]
        if "." in g:
            out[i] = np.nan
        else:
            out[i] = g.count("1")
    return out


def orient_dosage(dosage_alt: np.ndarray, ref: str, alt: str, a1: str, a2: str):
    """Return (dosage_counting_A1, ok). ALT dosage -> count UKBB A1, with allele/flip matching.

    ok=False if {ref,alt} != {a1,a2} (SNP does not match this UKBB variant's alleles).
    If ALT==A1 the ALT dosage already counts A1; if REF==A1 flip to 2-dosage.
    """
    ref, alt, a1, a2 = ref.upper(), alt.upper(), a1.upper(), a2.upper()
    if {ref, alt} != {a1, a2}:
        return None, False
    if alt == a1:
        return dosage_alt, True
    # ref == a1 -> flip so we count A1
    return 2.0 - dosage_alt, True


def mean_impute(D: np.ndarray) -> np.ndarray:
    """Replace missing dosages with each variant’s mean across samples."""
    D = np.array(D, dtype=np.float64)
    for i in range(D.shape[0]):
        row = D[i]
        m = np.isnan(row)
        if m.any():
            mu = np.nanmean(row) if not np.all(m) else 0.0
            row[m] = mu
    return D


def polymorphic_mask(D: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-variant (row) mask: True where the dosage has non-zero variance (polymorphic)."""
    return D.std(axis=1) > eps


def correlation_from_dosage(D: np.ndarray) -> np.ndarray:
    """Pearson correlation between variants (rows of D); assumes all rows polymorphic."""
    return np.corrcoef(D)


def _bcftools_version() -> str:
    out = subprocess.run(["mamba", "run", "-n", OOS_TOOLS_ENV, "bcftools", "--version"],
                         capture_output=True, text=True)
    return out.stdout.splitlines()[0].strip() if out.returncode == 0 else "unknown"


def extract_region(chrom: int, start: int, end: int, samples_file: str | Path, vcf: str,
                   *, timeout: int = 1800):
    """Stream biallelic SNPs in chrom:start-end for the given samples; return parsed records.

    Returns (sample_ids, records) where records is a list of dicts
    {pos, ref, alt, dosage_alt(np.ndarray over sample_ids)}.
    """
    samples_file = str(samples_file)
    sample_ids = [s for s in Path(samples_file).read_text().split() if s]
    region = f"{chrom}:{start}-{end}"
    # subset samples + biallelic SNPs, then emit POS REF ALT and one GT per sample
    cmd = ["mamba", "run", "-n", OOS_TOOLS_ENV, "bash", "-lc",
           f"bcftools view -r {region} -v snps -m2 -M2 -S {samples_file} --force-samples "
           f"'{vcf}' | bcftools query -f '%POS\\t%REF\\t%ALT[\\t%GT]\\n'"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"bcftools failed for {region} on {vcf}:\n{proc.stderr[-2000:]}")
    records = []
    for line in proc.stdout.splitlines():
        f = line.split("\t")
        if len(f) < 4:
            continue
        pos, ref, alt = int(f[0]), f[1], f[2]
        if len(ref) != 1 or len(alt) != 1:   # SNP only (defensive; -v snps already filters)
            continue
        records.append({"pos": pos, "ref": ref, "alt": alt,
                        "dosage_alt": parse_gt_dosage(f[3:])})
    return sample_ids, records


def build_locus(locus: dict, samples_dir: Path, vcf: str, *, min_kept_frac: float = 0.5):
    """Construct (kept_idx, R_eur, R_mixed, diag) for one locus. Pure given extracted genotypes.

    Returns a dict with kept indices (into the windowed block order), the two raw correlation
    matrices, and diagnostics. Raises on a validation breach.
    """
    pre = locus["prefix"]
    blk = window_block(pre, locus["bp_start"], locus["bp_end"], validate=True)
    snps = blk.snps                          # columns SNP, CHR, BP, A1, A2 (window order)
    chrom = int(snps["CHR"].iloc[0])
    bp_start, bp_end = int(snps["BP"].min()), int(snps["BP"].max())

    mixed_samples = samples_dir / "samples.mixed.txt"
    eur_samples = set((samples_dir / "samples.eur.txt").read_text().split())
    sample_ids, records = extract_region(chrom, bp_start, bp_end, mixed_samples, vcf)
    eur_col = np.array([s in eur_samples for s in sample_ids], dtype=bool)

    # index 1000G records by position (keep first biallelic SNP per position)
    by_pos: dict[int, dict] = {}
    for r in records:
        by_pos.setdefault(r["pos"], r)

    kept_idx, rows_a1 = [], []
    for bi in range(snps.shape[0]):
        bp = int(snps["BP"].iloc[bi])
        a1, a2 = str(snps["A1"].iloc[bi]), str(snps["A2"].iloc[bi])
        if len(a1) != 1 or len(a2) != 1 or is_strand_ambiguous(a1, a2):
            continue
        rec = by_pos.get(bp)
        if rec is None:
            continue
        d_a1, ok = orient_dosage(rec["dosage_alt"], rec["ref"], rec["alt"], a1, a2)
        if not ok:
            continue
        kept_idx.append(bi)
        rows_a1.append(d_a1)

    if not kept_idx:
        raise RuntimeError(f"{pre}: zero variants matched 1000G. Cannot build OOS reference")

    D_all = mean_impute(np.vstack(rows_a1))               # (k, 992) counting A1
    D_eur = D_all[:, eur_col]
    poly = polymorphic_mask(D_all) & polymorphic_mask(D_eur)
    kept_idx = [k for k, keep in zip(kept_idx, poly) if keep]
    D_all, D_eur = D_all[poly], D_eur[poly]
    k = len(kept_idx)
    n_block = int(snps.shape[0])
    kept_frac = k / n_block if n_block else 0.0
    if k < 2:
        raise RuntimeError(f"{pre}: <2 polymorphic matched variants. Cannot build OOS reference")

    R_mixed = correlation_from_dosage(D_all)
    R_eur = correlation_from_dosage(D_eur)

    # validation (b): real mismatch vs in-sample R_gen over the kept variants
    R_gen_kept = build_R_used(blk.R[np.ix_(kept_idx, kept_idx)])
    diag = {"n_block": n_block, "n_kept": k, "kept_frac": kept_frac}
    for tier, R in (("1000g_eur", R_eur), ("1000g_mixed", R_mixed)):
        Ru = build_R_used(R)                              # validation (a): PSD, unit-diagonal
        if not np.allclose(np.diag(Ru), 1.0, atol=1e-6):
            raise RuntimeError(f"{pre}/{tier}: built R is not a unit-diagonal correlation matrix")
        max_mis = float(np.abs(Ru - R_gen_kept).max())
        diag[f"max_abs_mismatch_{tier}"] = max_mis
        if max_mis <= 1e-2:
            raise RuntimeError(f"{pre}/{tier}: NOT a real mismatch vs in-sample "
                               f"(max|R_fit-R_gen|={max_mis:.2e} <= 1e-2)")
    if kept_frac < min_kept_frac:
        diag["flag_low_kept"] = True
    return {"prefix": pre, "kept_idx": kept_idx, "R_eur": R_eur, "R_mixed": R_mixed, "diag": diag}


def write_locus(result: dict, out_dir: Path) -> None:
    """Write the two .npz references + kept.json (atomic, immutable: refuse silent overwrite)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = result["prefix"]
    for tier, key in (("1000g_eur", "R_eur"), ("1000g_mixed", "R_mixed")):
        path = out_dir / f"{pre}.{tier}.npz"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite immutable OOS reference {path}")
        tmp = out_dir / f"{pre}.{tier}.tmp.npz"   # ends in .npz so np.savez won't append again
        np.savez(tmp, R=np.ascontiguousarray(result[key], dtype=np.float64))
        tmp.rename(path)
    kp = out_dir / f"{pre}.kept.json"
    kp.write_text(json.dumps({"prefix": pre, "kept": result["kept_idx"], **result["diag"]}) + "\n")


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build", help="build OOS LD references for manifest loci")
    pb.add_argument("--manifest", required=True)
    pb.add_argument("--out-dir", default="data/oos_ld")
    pb.add_argument("--samples-dir", default="data/1000g")
    pb.add_argument("--local-vcf-dir", default=None,
                    help="dir of local ALL.chr{N}...vcf.gz (else stream from EBI mirror)")
    pb.add_argument("--shard", default=None, help="round-robin 'I/N'")
    pb.add_argument("--min-kept-frac", type=float, default=0.5)
    pb.add_argument("--max-loci", type=int, default=None)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    samples_dir = Path(args.samples_dir)
    loci = json.loads(Path(args.manifest).read_text())["loci"]
    if args.max_loci:
        loci = loci[: args.max_loci]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        loci = loci[i::n]

    bver = _bcftools_version()
    prov_path = out_dir / (f"provenance.shard{args.shard.replace('/', 'of')}.csv"
                           if args.shard else "provenance.run.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_sha = hashlib.sha256((samples_dir / "samples.mixed.txt").read_bytes()).hexdigest()
    rows, n_done, n_skip, n_flag = [], 0, 0, 0
    for li, loc in enumerate(loci):
        pre = loc["prefix"]
        if (out_dir / f"{pre}.kept.json").exists():
            n_skip += 1
            continue
        chrom = int(pre.split("_")[0][3:])
        vcf = (str(Path(args.local_vcf_dir) / Path(vcf_url(chrom)).name)
               if args.local_vcf_dir else vcf_url(chrom))
        res = build_locus(loc, samples_dir, vcf, min_kept_frac=args.min_kept_frac)
        write_locus(res, out_dir)
        d = res["diag"]
        n_flag += int(d.get("flag_low_kept", False))
        for tier in ("1000g_eur", "1000g_mixed"):
            rows.append({"prefix": pre, "tier": tier, "vcf_url": vcf, "samples_sha256": samples_sha,
                         "n_block": d["n_block"], "n_kept": d["n_kept"],
                         "kept_frac": round(d["kept_frac"], 4),
                         "max_abs_mismatch": round(d[f"max_abs_mismatch_{tier}"], 4),
                         "bcftools_version": bver,
                         "built_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")})
        n_done += 1
        print(f"[{li+1}/{len(loci)}] {pre}: kept {d['n_kept']}/{d['n_block']} "
              f"({d['kept_frac']*100:.0f}%)" + ("  LOW-KEPT-FLAG" if d.get("flag_low_kept") else ""))

    # append provenance (don't clobber prior shard rows on resume)
    write_header = not prov_path.exists()
    with prov_path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PROV_HEADER)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"OOS build: built={n_done} skipped(existing)={n_skip} low_kept_flag={n_flag} "
          f"-> {out_dir} (provenance {prov_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
