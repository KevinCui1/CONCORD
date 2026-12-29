"""Command-line interface for scoring, artifact training, and release verification.

``run`` scores one locus (sumstats parquet + an LD matrix ``.npz``) with both heads and writes a results
parquet (+ optional report PNG). ``train`` regenerates the shipped model artifacts from the versioned trust
table (reproducibility). The Python API (:func:`concord.run`) is the primary interface; this CLI is a
thin wrapper over it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _load_ld(path: str) -> np.ndarray:
    """Load an LD matrix from a .npz (key 'R' or first array) or .npy."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p) as z:
            key = "R" if "R" in z.files else z.files[0]
            return np.asarray(z[key], dtype=float)
    return np.asarray(np.load(p), dtype=float)


def _cmd_run(args) -> int:
    import polars as pl

    from concord.locus import Locus
    from concord.pipeline import run

    from concord.pipeline import CORE_METHODS

    sumstats = pl.read_parquet(args.sumstats)
    R = _load_ld(args.ld)
    locus = Locus.from_sumstats(sumstats, R, n=args.n, chrom=args.chrom,
                                bp_start=args.bp_start, bp_end=args.bp_end)
    result = run(locus, methods=args.methods or list(CORE_METHODS), alpha=args.alpha)

    res = result.resolvability
    print(f"resolvability: {res.value:.3f}  [{int(res.level * 100)}% set: {res.band}]")
    rows = []
    for m, mr in sorted(result.methods.items()):
        if mr.trust is not None:
            t = mr.trust
            print(f"  {m:<12} trust {t.value:.3f}  [{int(t.level * 100)}% set: {t.band}]  "
                  f"top_pip={mr.top_pip!r}  two_cell={mr.two_cell:.4f}")
            rows.append({"method": m, "ok": True, "two_cell": mr.two_cell, "top_pip": mr.top_pip, "trust": t.value,
                         "trust_band": t.band, "n_credible_sets": mr.n_credible_sets,
                         "cs_size_sum": mr.cs_size_sum, "converged": mr.converged})
        else:
            print(f"  {m:<12} FAILED: {mr.error}")
            rows.append({"method": m, "ok": False, "two_cell": None, "top_pip": float("nan"), "trust": float("nan"),
                         "trust_band": "", "n_credible_sets": 0, "cs_size_sum": 0, "converged": False})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows).with_columns(pl.lit(res.value).alias("resolvability"),
                                         pl.lit(res.band).alias("resolvability_band"))
    df.write_parquet(out.with_suffix(".parquet"))
    print(f"wrote {out.with_suffix('.parquet')}")
    if args.plot:
        try:
            png = result.plot(str(out.with_suffix(".png")))
            print(f"wrote {png}")
        except ImportError as exc:                         # matplotlib is an optional [plot] extra
            print(f"[skip plot] {exc}")
    return 0


def _cmd_train(args) -> int:
    from concord.train_artifacts import main as train_main
    forwarded = ["--training-table", args.training_table]
    if args.split:
        forwarded += ["--split", args.split]
    if args.out_dir:
        forwarded += ["--out-dir", args.out_dir]
    return train_main(forwarded)


def _cmd_verify(args) -> int:
    from concord.verification import verify_installation

    report = verify_installation(check_backends=args.backends)
    for check in report["checks"]:
        print(f"{'PASS' if check['ok'] else 'FAIL'}  {check['name']}: {check['detail']}")
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="concord", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="score one locus (sumstats + LD) with both heads")
    r.add_argument("--sumstats", required=True, help="parquet with z|beta/se + maf, row-aligned to LD")
    r.add_argument("--ld", required=True, help="LD matrix .npz (key 'R') or .npy")
    r.add_argument("--out", required=True, help="output prefix (writes <out>.parquet [+ .png])")
    r.add_argument("--methods", nargs="+", default=None,
                   help="subset of {susie_rss,susie_inf,rsparsepro} (default: all core)")
    r.add_argument("--n", type=float, default=None, help="effective N (else estimated from se+maf)")
    r.add_argument("--chrom", type=int, default=0)
    r.add_argument("--bp-start", type=int, default=0)
    r.add_argument("--bp-end", type=int, default=0)
    r.add_argument("--alpha", type=float, default=0.20,
                   help="conformal miscoverage (default 0.20 gives an 80 percent set)")
    r.add_argument("--plot", action="store_true", help="also write a report PNG")
    r.set_defaults(func=_cmd_run)

    t = sub.add_parser("train", help="(re)fit + serialize the shipped model artifacts")
    t.add_argument("--training-table", required=True,
                   help="tracked derived table or immutable archive restoration")
    t.add_argument("--split", default=None, help="frozen split manifest")
    t.add_argument("--out-dir", default=None, help="artifact output directory")
    t.set_defaults(func=_cmd_train)

    v = sub.add_parser("verify", help="verify shipped artifacts and optional backends")
    v.add_argument("--backends", action="store_true", help="also import all fine-mapper backends")
    v.set_defaults(func=_cmd_verify)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
