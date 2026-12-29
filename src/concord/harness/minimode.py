"""Run a small simulation on synthetic LD without external reference panels."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from concord.harness.cell import Cell
from concord.harness.io_intermediates import write_replicate
from concord.harness.placement import NEUTRAL
from concord.harness.rss_simulate import precompute_sqrt, simulate_rss
from concord.harness.seeds import derive_seed
from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf

N_LOCI = 10
P = 60                 # variants per synthetic locus (small, for CI speed)
REPS_PER_LOCUS = 3
DEFAULT_BASE_SEED = 20260604


def run_minimode(out_dir: str | Path, base_seed: int = DEFAULT_BASE_SEED) -> list[str]:
    """Run the 10-locus synthetic mini benchmark; return the list of cell hashes written.

    Deterministic given ``base_seed``: same seed -> identical parquet bytes.
    """
    out = Path(out_dir)
    cell_hashes: list[str] = []

    for locus in range(N_LOCI):
        # The synthetic LD/MAF for a locus are derived deterministically from base_seed
        # and the locus index, so the fixture itself is reproducible.
        ld_rng = np.random.default_rng(derive_seed(base_seed, f"ld:{locus}", 0))
        R = synthetic_ld(P, ld_rng)
        maf = synthetic_maf(P, ld_rng)
        sqrt_cov = precompute_sqrt(R)

        cell = Cell(
            regime=NEUTRAL,
            K=1,
            beta=0.30,            # illustrative, test-only effect size (not a scientific setting)
            tau2=0.0,
            n_samples=100_000,
            n_variants=P,
            base_seed=base_seed,
            ld_id=f"synthetic-mini-locus-{locus}",
        )
        cell_hashes.append(cell.hash)

        for rep_id in range(REPS_PER_LOCUS):
            rng = np.random.default_rng(derive_seed(base_seed, cell.hash, rep_id))
            result = simulate_rss(
                R=R,
                maf=maf,
                N=cell.n_samples,
                K=cell.K,
                beta=cell.beta,
                tau2=cell.tau2,
                rng=rng,
                regime=cell.regime,
                _sqrt_cov=sqrt_cov,
            )
            write_replicate(out, cell, rep_id, result)

    return cell_hashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CONCORD 10-locus mini-mode (CI smoke test).")
    parser.add_argument("--out", default="results/minimode", help="output directory")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument(
        "--fresh", action="store_true",
        help="delete the output directory first (mini-mode intermediates are disposable)",
    )
    args = parser.parse_args(argv)

    if args.fresh and Path(args.out).exists():
        shutil.rmtree(args.out)

    hashes = run_minimode(args.out, base_seed=args.base_seed)
    print(f"mini-mode: wrote {len(hashes)} cells x {REPS_PER_LOCUS} reps -> {args.out}")
    for h in hashes:
        print(f"  cell={h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
