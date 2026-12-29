"""Join each completed run to its diagnostics, maximum PIP and planted-variant recovery label."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from workflow.data.ukb_af import load_baselinelf_af_for_windows, pair_window_maf
from concord.features.allowlist import ALLOWLIST_VERSION, model_features
from concord.features.diagnostics import RFeatures, r_only_features, rep_features
from concord.harness.g1_cells import reconstruct_results
from concord.harness.io_intermediates import read_replicate
from concord.harness.rused import build_R_used
from concord.harness.stress import METHODS
from concord.harness.ukbb_ld import window_block

ROOT = Path(__file__).resolve().parents[3]
INFO_DIR = "data/ukbb_ld/baselineLF_info"
METHOD_NAMES = tuple(sorted(METHODS))             # {rsparsepro, susie_inf, susie_rss} (Stage-1 core)
# Non-feature columns carried for grouping/CV/labelling and the per-method calibration inputs.
TRUST_META = ("ld_id", "chrom", "ld_tier", "tau2_factor", "cell_hash", "rep", "method",
              "top_pip", "y", "top_in_good_cs", "n_samples", "allowlist_version")


@dataclass(frozen=True)
class _CellRef:
    """Minimal cell handle (``read_replicate`` / ``reconstruct_results`` key only off ``.hash``)."""
    hash: str


def _load_by_path(modname: str, relpath: str):
    import sys
    spec = importlib.util.spec_from_file_location(modname, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def _chrom_of(prefix: str) -> int:
    return int(prefix.split("_")[0][3:])


def _top_pip_outcome(result, causal_idx: set[int]) -> tuple[float, int, bool]:
    """Return the maximum PIP, first maximizing index, recovery and credible-set indicator."""
    pip = np.asarray(result.pip, dtype=float)
    top = int(np.argmax(pip))                      # np.argmax returns the FIRST max → deterministic
    top_pip = float(pip[top])
    y = int(top in causal_idx)
    good = any(top in set(int(i) for i in cs.indices) and cs.passes_native_threshold
               for cs in result.credible_sets)
    return top_pip, y, good


def build(results_dir: Path, manifest_path: Path, oos_dir: Path, *,
          max_loci: int | None = None, reps: int = 50) -> pl.DataFrame:
    runner = _load_by_path("m2_run_stress_grid", "analysis/milestones/M2.0_stress_benchmark/run_stress_grid.py")
    g2 = _load_by_path("m2_evaluate_g2", "analysis/milestones/M2.0_stress_benchmark/evaluate_g2.py")

    cells = g2.discover_stress_cells(results_dir)                # {(tier, tau2): {spec, loci:{id:hash}}}
    loci_meta = {d["prefix"]: d for d in json.loads(manifest_path.read_text())["loci"]}

    per_locus: dict[str, dict] = {}
    for (tier, tau2f), cell in cells.items():
        for ld_id, h in cell["loci"].items():
            per_locus.setdefault(ld_id, {})[(tier, tau2f)] = h
    locus_ids = sorted(per_locus)
    if max_loci:
        locus_ids = locus_ids[:max_loci]
    feat_names = model_features()

    rows: list[dict] = []
    for li, pre in enumerate(locus_ids):
        d = loci_meta[pre]
        blk = window_block(pre, d["bp_start"], d["bp_end"], validate=True)
        kept = runner._load_kept(oos_dir, pre, int(blk.R.shape[0]), synthetic=False)
        R_gen = build_R_used(blk.R[np.ix_(kept, kept)])
        n_var = int(R_gen.shape[0])
        windows = [(_chrom_of(pre), d["bp_start"], d["bp_end"])]
        maf_gen_full, _rate = pair_window_maf(blk.snps, load_baselinelf_af_for_windows(INFO_DIR, windows))
        maf_gen = maf_gen_full[kept]
        oos_rng = np.random.default_rng(int.from_bytes(hashlib.sha256(pre.encode()).digest()[:8], "big"))
        locus_meta = {"bp_start": d["bp_start"], "bp_end": d["bp_end"], "chrom": _chrom_of(pre)}

        # cache R_fit + R-only features per tier (shared across τ² cells and reps of this locus)
        tier_ref: dict[str, tuple[np.ndarray, np.ndarray, RFeatures]] = {}
        for tier in {t for (t, _f) in per_locus[pre]}:
            if tier == "in_sample":
                R_fit, maf_fit = R_gen, maf_gen
            else:
                R_fit, oos_maf = runner._load_oos(oos_dir, pre, tier, n_var, R_gen, synthetic=False, rng=oos_rng)
                maf_fit = oos_maf if oos_maf is not None else maf_gen
            tier_ref[tier] = (R_fit, maf_fit, r_only_features(R_fit, locus_meta, maf_fit))

        n_rows_locus = 0
        for (tier, tau2f), h in sorted(per_locus[pre].items()):
            man = json.loads((Path(results_dir) / f"cell={h}" / "manifest.json").read_text())
            if int(man["n_variants"]) != n_var:
                raise SystemExit(f"STOP: n_variants mismatch {pre}/{tier}|tau2x{tau2f:g}: "
                                 f"manifest {man['n_variants']} != rebuilt {n_var}")
            R_fit, maf_fit, rf = tier_ref[tier]
            ref = _CellRef(hash=h)
            n_samples = float(man["n_samples"])
            for rep in range(reps):
                try:
                    sim_df = read_replicate(results_dir, ref, rep)
                except FileNotFoundError:
                    continue
                z = sim_df["z"].to_numpy()
                causal = set(int(i) for i in np.flatnonzero(sim_df["is_causal"].to_numpy()))
                feats = rep_features(z, R_fit, maf_fit, n_samples, rf)   # per-rep diagnostic features
                res = reconstruct_results(results_dir, ref, rep)
                for m in METHOD_NAMES:
                    r = res[m]
                    if r.status != "ok":
                        continue                       # non-ok runs are excluded (mirrors G2/labels)
                    top_pip, y, good = _top_pip_outcome(r, causal)
                    row = {name: float(feats[name]) for name in feat_names}
                    row.update({"ld_id": pre, "chrom": _chrom_of(pre), "ld_tier": tier,
                                "tau2_factor": float(tau2f), "cell_hash": h, "rep": rep,
                                "method": m, "top_pip": top_pip, "y": y,
                                "top_in_good_cs": good, "n_samples": n_samples,
                                "allowlist_version": ALLOWLIST_VERSION})
                    rows.append(row)
                    n_rows_locus += 1
        print(f"[{li+1}/{len(locus_ids)}] {pre}: {n_rows_locus} method-rep rows")

    df = pl.DataFrame(rows)
    emitted = set(df.columns) - set(TRUST_META)
    extra = emitted - set(feat_names)
    if extra:                                          # leakage guard: only allowlist features + meta
        raise SystemExit(f"STOP: emitted non-allowlisted feature columns: {sorted(extra)}")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/studies/M2.0_stress_benchmark/results")
    ap.add_argument("--manifest", default="results/studies/M2.0_stress_benchmark/manifest.json")
    ap.add_argument("--oos-dir", default="data/oos_ld")
    ap.add_argument("--out", default="data/derived/trust_table.parquet")
    ap.add_argument("--max-loci", type=int, default=None)
    ap.add_argument("--reps", type=int, default=50)
    args = ap.parse_args()

    df = build(Path(args.results_dir), Path(args.manifest), Path(args.oos_dir),
               max_loci=args.max_loci, reps=args.reps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    print(f"trust table: {df.height} rows x {df.width} cols -> {out}")
    print("per-method counts / base rate (mean y):")
    print(df.group_by("method").agg(pl.len().alias("n"), pl.col("y").mean().alias("base_rate"),
                                     pl.col("top_pip").mean().alias("mean_top_pip")).sort("method"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
