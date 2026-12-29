"""Run the three fine-mappers on aligned Pan-UKBB summary statistics and LD panels."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
UKBB_LD_DIR = ROOT / "data" / "ukbb_ld"
MANIFEST = ROOT / "results" / "studies" / "M2.0_stress_benchmark" / "manifest.json"
OOS_DIR = ROOT / "data" / "oos_ld"
PANUKBB_DIR = ROOT / "data" / "panukbb"
RESULTS_DIR = ROOT / "results/work/realdata"
OUT = RESULTS_DIR / "realdata_method_rows.parquet"
SHARD_DIR = RESULTS_DIR / "shards"

LD_TIERS = ("ukbb_highoverlap", "1000g_eur")
RFR_N_TARGET = 100_000.0
MIN_MATCH = 50               # minimum aligned SNPs to fine-map a locus
FLUSH_EVERY = 8              # flush the chunk shard every N processed loci (crash-safety)
_EPS = 1e-12


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def _chunk_loci(loci: list, i: int, k: int) -> list:
    """Disjoint, exhaustive strided slice: chunk i of k. Striding balances signal across genome."""
    if not (0 <= i < k):
        raise ValueError(f"chunk index {i} out of range for k={k}")
    return loci[i::k]


# Heavy imports (numpy methods + R bridge) are deferred to worker bodies so the orchestrator process
# does not pull the methods stack just to fork children.
def _worker_imports():
    from concord.features.allowlist import ALLOWLIST_VERSION, model_features
    from concord.features.diagnostics import GW_SIG_Z, r_only_features, rep_features
    from concord.harness.rused import build_R_used
    from concord.harness.ukbb_ld import window_block
    from concord.methods import rsparsepro, susie_inf, susie_rss
    from analysis.realdata.align import align_trait_to_block
    methods = {"susie_rss": susie_rss, "susie_inf": susie_inf, "rsparsepro": rsparsepro}
    return {
        "ALLOWLIST_VERSION": ALLOWLIST_VERSION, "model_features": model_features,
        "GW_SIG_Z": GW_SIG_Z, "r_only_features": r_only_features, "rep_features": rep_features,
        "build_R_used": build_R_used, "window_block": window_block,
        "align_trait_to_block": align_trait_to_block, "METHODS": methods,
    }


# Module-level handle so tests can still see the method registry/contract without the heavy import.
METHODS = ("susie_rss", "susie_inf", "rsparsepro")


def _read_window_snps(prefix: str, bp_start: int, bp_end: int) -> pd.DataFrame:
    """Read SNPs in the selected window without loading the LD matrix."""
    gz = UKBB_LD_DIR / f"{prefix}.gz"
    snps = pd.read_table(gz, sep=r"\s+")
    snps.rename(columns={"allele1": "A1", "allele2": "A2", "position": "BP",
                         "chromosome": "CHR", "rsid": "SNP"}, inplace=True, errors="ignore")
    bp = snps["BP"].to_numpy()
    return snps.iloc[np.flatnonzero((bp >= bp_start) & (bp <= bp_end))].reset_index(drop=True)


def _run_methods(env, z, R, n, maf):
    out = {}
    for name, mod in env["METHODS"].items():
        try:
            res = mod.run(z, R, n, maf=maf)
            pip = np.asarray(res.pip, float)
            top = int(np.argmax(pip))
            n_cs = len(res.credible_sets)
            cs_sz = int(sum(int(cs.indices.size) for cs in res.credible_sets))
            out[name] = {"ok": True, "top_pip": float(pip[top]), "top_idx": top,
                         "n_cs": n_cs, "cs_size_sum": cs_sz, "converged": bool(res.converged)}
        except Exception as exc:                       # a method failing on one real locus is recorded
            out[name] = {"ok": False, "error": str(exc)[:200]}
    return out


def _cs_summary(res) -> tuple[int, int]:
    """(#credible sets, total #variants across CS) for a FineMapResult (kept for the test contract)."""
    return len(res.credible_sets), int(sum(int(cs.indices.size) for cs in res.credible_sets))


def _trait_rows(env, trait, aligned, blk_R_kept, oos_full, prefix, chrom, locus_meta, feat_names):
    """Rows for one (trait, locus): both LD tiers + the RFR probe. Identical computation to the
    original per-trait path, just with the per-locus LD densify hoisted to the caller."""
    ix = aligned.kept_pos
    z = aligned.z
    maf_sub = aligned.maf
    n_est = aligned.n_est
    lead_z = float(np.max(np.abs(z)))

    R_ukbb_raw = blk_R_kept[np.ix_(ix, ix)]
    oos_raw = oos_full[np.ix_(ix, ix)]
    tier_R = {"ukbb_highoverlap": env["build_R_used"](R_ukbb_raw),
              "1000g_eur": env["build_R_used"](oos_raw)}

    rows = []
    rfr_top = {}                                       # full-N ukbb top-PIP per method for the probe
    for tier, R in tier_R.items():
        rf = env["r_only_features"](R, locus_meta, maf_sub)
        feats = env["rep_features"](z, R, maf_sub, n_est, rf, maf_sumstats=None)
        runs = _run_methods(env, z, R, n_est, maf_sub)
        for m, r in runs.items():
            row = {name: float(feats[name]) for name in feat_names}
            row.update({"trait": trait, "prefix": prefix, "chrom": chrom, "ld_tier": tier,
                        "method": m, "n_matched": int(aligned.n_matched),
                        "n_flipped": int(aligned.n_flipped), "n_est": float(n_est),
                        "lead_z": lead_z, "ok": r["ok"],
                        "top_pip": float(r.get("top_pip", float("nan"))),
                        "top_idx": int(r.get("top_idx", -1)),
                        "n_cs": int(r.get("n_cs", 0)), "cs_size_sum": int(r.get("cs_size_sum", 0)),
                        "converged": bool(r.get("converged", False)),
                        "allowlist_version": env["ALLOWLIST_VERSION"]})
            rows.append(row)
            if tier == "ukbb_highoverlap" and r["ok"]:
                rfr_top[m] = (r["top_pip"], r["top_idx"])

    # RFR probe: down-sample to N=100K by z-rescaling on the UKBB tier (LD fixed).
    if n_est and n_est > RFR_N_TARGET:
        scale = math.sqrt(RFR_N_TARGET / n_est)
        runs_down = _run_methods(env, z * scale, tier_R["ukbb_highoverlap"], RFR_N_TARGET, maf_sub)
        for m, r in runs_down.items():
            full = rfr_top.get(m)
            for row in rows:
                if row["ld_tier"] == "ukbb_highoverlap" and row["method"] == m:
                    row["rfr_top_pip_down"] = float(r.get("top_pip", float("nan")))
                    row["rfr_top_idx_down"] = int(r.get("top_idx", -1))
                    row["rfr_top_pip_full"] = float(full[0]) if full else float("nan")
                    row["rfr_retained_p90"] = bool(
                        full is not None and r.get("ok") and full[0] >= 0.9
                        and r.get("top_pip", 0) >= 0.9 and full[1] == r.get("top_idx"))
    return rows


def _process_locus(env, d, traits, feat_names):
    """Locus-outer: align ALL traits from the light SNP table; densify the two LD matrices ONCE and
    only if ≥1 trait has signal. Returns (rows, log_entries)."""
    prefix = d["prefix"]
    chrom = _chrom_of(prefix)
    win_snps = _read_window_snps(prefix, d["bp_start"], d["bp_end"])
    kept = np.asarray(json.loads((OOS_DIR / f"{prefix}.kept.json").read_text())["kept"], dtype=int)
    kept_snps = win_snps.iloc[kept].reset_index(drop=True)

    # Filter on metadata before loading dense LD.
    passing, log = [], []
    for trait, df_trait in traits.items():
        aligned = env["align_trait_to_block"](kept_snps, df_trait, chrom)
        if aligned.n_matched < MIN_MATCH:
            log.append({"prefix": prefix, "trait": trait, "reason": "too_few_matched",
                        "n_matched": aligned.n_matched, "lead_z": float("nan")})
            continue
        lead_z = float(np.max(np.abs(aligned.z)))
        if lead_z < env["GW_SIG_Z"]:
            log.append({"prefix": prefix, "trait": trait, "reason": "no_gw_signal",
                        "n_matched": aligned.n_matched, "lead_z": lead_z})
            continue
        passing.append((trait, aligned, lead_z))

    if not passing:
        return [], log

    # ≥1 trait has signal → densify both LD references once for this locus
    blk = env["window_block"](prefix, d["bp_start"], d["bp_end"], validate=True)
    blk_R_kept = blk.R[np.ix_(kept, kept)]
    oos_full = np.load(OOS_DIR / f"{prefix}.1000g_eur.npz")["R"]
    locus_meta = {"bp_start": d["bp_start"], "bp_end": d["bp_end"], "chrom": chrom}

    rows = []
    for trait, aligned, lead_z in passing:
        rows.extend(_trait_rows(env, trait, aligned, blk_R_kept, oos_full,
                                prefix, chrom, locus_meta, feat_names))
        log.append({"prefix": prefix, "trait": trait, "reason": "ok",
                    "n_matched": aligned.n_matched, "lead_z": lead_z})
    return rows, log


def _load_traits(trait_names: list[str] | None) -> dict[str, pl.DataFrame]:
    files = ([PANUKBB_DIR / f"{t}.parquet" for t in trait_names]
             if trait_names else sorted(PANUKBB_DIR.glob("*.parquet")))
    traits = {}
    for tf in files:
        if not tf.exists():
            print(f"[skip] {tf.name} (not acquired)", flush=True); continue
        traits[tf.stem] = pl.read_parquet(tf)
    return traits


def _write(rows: list[dict], log: list[dict], shard: Path, logpath: Path) -> None:
    if rows:
        pl.DataFrame(rows).write_parquet(shard)
    if log:
        pl.DataFrame(log).write_parquet(logpath)


def run_chunk(i: int, k: int, traits: dict, loci: list, feat_names: list[str],
              shard_dir: Path, max_loci: int | None = None) -> int:
    """Worker: process the strided locus chunk i/k, flushing the shard incrementally."""
    env = _worker_imports()
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard = shard_dir / f"chunk_{i}.parquet"
    logpath = shard_dir / f"chunk_{i}.locuslog.parquet"
    my_loci = _chunk_loci(loci, i, k)
    if max_loci:
        my_loci = my_loci[:max_loci]

    rows, log, signal_loci = [], [], 0
    for n, d in enumerate(my_loci, 1):
        try:
            r, lg = _process_locus(env, d, traits, feat_names)
        except Exception as exc:
            log.append({"prefix": d["prefix"], "trait": "*", "reason": f"error:{exc}"[:200],
                        "n_matched": -1, "lead_z": float("nan")})
            continue
        log.extend(lg)
        if r:
            rows.extend(r); signal_loci += 1
            print(f"[chunk {i}] {d['prefix']}: {len({x['trait'] for x in r})} traits, {len(r)} rows",
                  flush=True)
        if n % FLUSH_EVERY == 0:
            _write(rows, log, shard, logpath)            # checkpoint
    _write(rows, log, shard, logpath)
    print(f"[chunk {i}] done: {signal_loci}/{len(my_loci)} signal loci, {len(rows)} rows", flush=True)
    return 0


def orchestrate(workers: int, traits_arg, max_loci, manifest: Path, out: Path,
                shard_dir: Path) -> int:
    """Spawn `workers` chunk processes (BLAS threads capped so workers×threads≈cores), then merge."""
    import multiprocessing as mp
    n_cpu = mp.cpu_count()
    threads = max(1, n_cpu // workers)
    shard_dir.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ)
    base_env.update({"PYTHONUNBUFFERED": "1",
                     "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
                     "MKL_NUM_THREADS": str(threads), "VECLIB_MAXIMUM_THREADS": str(threads),
                     "NUMEXPR_NUM_THREADS": str(threads)})
    common = ["--manifest", str(manifest), "--shard-dir", str(shard_dir)]
    if traits_arg:
        common += ["--traits", *traits_arg]
    if max_loci:
        common += ["--max-loci", str(max_loci)]

    print(f"[orchestrate] {workers} workers × {threads} BLAS threads (of {n_cpu} cpu)", flush=True)
    procs = []
    for i in range(workers):
        logf = open(shard_dir / f"chunk_{i}.log", "w")
        p = subprocess.Popen([sys.executable, "-m", "realdata.run_realdata",
                              "--loci-chunk", f"{i}/{workers}", *common],
                             cwd=str(ROOT), env=base_env, stdout=logf, stderr=subprocess.STDOUT)
        procs.append((p, logf))
    rc = 0
    for p, logf in procs:
        rc |= p.wait(); logf.close()
    if rc != 0:
        print(f"[orchestrate] a worker failed (rc={rc}); NOT merging. Inspect shards/chunk_*.log",
              flush=True)
        return rc

    # The chunk glob also matches locus logs. Exclude those before merging results.
    part_files = [p for p in sorted(shard_dir.glob("chunk_*.parquet")) if "locuslog" not in p.name]
    parts = [pl.read_parquet(p) for p in part_files]
    logs = [pl.read_parquet(p) for p in sorted(shard_dir.glob("chunk_*.locuslog.parquet"))]
    out.parent.mkdir(parents=True, exist_ok=True)
    if parts:
        merged = pl.concat(parts, how="diagonal")
        merged.write_parquet(out)
        print(f"\nreal-data method rows: {merged.height} -> {out}", flush=True)
    else:
        print("\nNO rows produced (no aligned gw-signal loci for the requested traits).", flush=True)
    if logs:
        pl.concat(logs, how="diagonal").write_parquet(out.with_name("realdata_locus_log.parquet"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traits", nargs="*", default=None, help="subset of trait names")
    ap.add_argument("--max-loci", type=int, default=None, help="cap loci per chunk (pilot)")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--shard-dir", default=str(SHARD_DIR))
    ap.add_argument("--loci-chunk", default=None, help="worker mode: 'i/K' strided locus chunk")
    ap.add_argument("--workers", type=int, default=None, help="orchestrator mode: spawn K chunk workers")
    args = ap.parse_args()

    loci = json.loads(Path(args.manifest).read_text())["loci"]
    shard_dir = Path(args.shard_dir)

    if args.workers:                                    # orchestrator
        return orchestrate(args.workers, args.traits, args.max_loci,
                           Path(args.manifest), Path(args.out), shard_dir)

    from concord.features.allowlist import model_features
    feat_names = model_features()
    traits = _load_traits(args.traits)
    if not traits:
        print("no traits loaded", flush=True); return 1

    if args.loci_chunk:                                 # single worker
        i, _, k = args.loci_chunk.partition("/")
        return run_chunk(int(i), int(k), traits, loci, feat_names, shard_dir, args.max_loci)

    # single-process fallback (back-compat): whole manifest, one shard written to --out
    env = _worker_imports()
    all_rows, all_log = [], []
    for n, d in enumerate(loci, 1):
        if args.max_loci and n > args.max_loci:
            break
        try:
            r, lg = _process_locus(env, d, traits, feat_names)
        except Exception as exc:
            all_log.append({"prefix": d["prefix"], "trait": "*", "reason": f"error:{exc}"[:200],
                            "n_matched": -1, "lead_z": float("nan")}); continue
        all_log.extend(lg); all_rows.extend(r)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        pl.DataFrame(all_rows).write_parquet(out)
        print(f"\nreal-data method rows: {len(all_rows)} -> {out}", flush=True)
    else:
        print("\nNO rows produced.", flush=True)
    pl.DataFrame(all_log).write_parquet(out.with_name("realdata_locus_log.parquet"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
