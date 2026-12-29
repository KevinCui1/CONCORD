"""Run the null (G1a) and single-causal (G1b) checks on matched LD.

The generator and each fine-mapper use the same LD matrix for a locus.
G1b places one causal variant uniformly among variants with matched baselineLF
MAF of at least 0.01. Each replicate records the simulation, method PIPs and
credible sets so that the metrics can be evaluated from saved outputs.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from concord.harness.cell import Cell
from concord.harness.gates import CS_COVERAGE_LEVEL, cs_union_indices
from concord.harness.io_intermediates import (
    atomic_write_parquet, atomic_write_text, cell_dir, read_replicate_diag,
    replicate_diag_path, write_replicate,
)
from concord.harness.placement import NEUTRAL
from concord.harness.rss_simulate import SimResult, simulate_rss
from concord.harness.rused import r_used_hash
from concord.harness.seeds import derive_seed
from concord.methods import rsparsepro, susie_inf, susie_rss
from concord.methods.base import CredibleSet, FineMapResult

# Initial G1b operating point: expected causal z≈5.0, β = 5.0/√N, N=100,000.
G1B_N = 100_000
G1B_BETA = 5.0 / np.sqrt(G1B_N)     # ≈ 0.015811
GATE_KINDS = ("G1a", "G1b")
METHODS = {"susie_rss": susie_rss, "susie_inf": susie_inf, "rsparsepro": rsparsepro}


def make_cell(kind: str, locus_prefix: str, R_used: np.ndarray, base_seed: int,
              *, regime: str = NEUTRAL, beta: float | None = None) -> Cell:
    """Build the :class:`Cell` for ``kind`` ∈ {G1a, G1b} on ``locus_prefix`` with ``R_used``.

    ``beta`` overrides the G1b effect size; when ``None``
    the default ``G1B_BETA`` (z=5.0) is used. The final reported G1b analysis supplied the
    post-diagnostic z=8 override. G1a is always K=0, β=0 regardless.
    """
    if kind not in GATE_KINDS:
        raise ValueError(f"kind must be one of {GATE_KINDS}")
    p = int(np.asarray(R_used).shape[0])
    K = 0 if kind == "G1a" else 1
    if kind == "G1a":
        beta = 0.0
    else:
        beta = float(G1B_BETA) if beta is None else float(beta)
    return Cell(
        regime=regime, K=K, beta=beta, tau2=0.0, n_samples=G1B_N, n_variants=p,
        base_seed=base_seed, ld_id=locus_prefix,
        extra={"gate": kind, "r_used_sha256": r_used_hash(R_used)},
    )


def run_replicate(cell: Cell, R_used: np.ndarray, maf: np.ndarray, rep_id: int,
                  *, sqrt_cov=None, methods=METHODS):
    """Simulate one replicate on ``R_used`` and run the Stage-1 methods on the SAME ``R_used``.

    Returns ``(SimResult, {method_name: FineMapResult})``. Seeds via
    ``derive_seed(base_seed, cell.hash, rep_id)``. MAF is consumed only for placement
    (K=0 ignores it); unmatched variants carry NaN MAF and are thus placement-ineligible.
    """
    seed = derive_seed(cell.base_seed, cell.hash, rep_id)
    rng = np.random.default_rng(seed)
    sim = simulate_rss(R_used, maf, cell.n_samples, cell.K, cell.beta, cell.tau2, rng,
                       regime=cell.regime, _sqrt_cov=sqrt_cov)
    results: dict[str, FineMapResult] = {}
    for name, mod in methods.items():
        results[name] = mod.run(sim.z, R_used, n=float(cell.n_samples), maf=maf)
    return sim, results


def _methods_paths(results_dir, cell, rep_id):
    d = cell_dir(results_dir, cell)
    return d / f"{rep_id}.methods.parquet", d / f"{rep_id}.methods_meta.json"


def replicate_artifact_paths(results_dir, cell: Cell, rep_id: int):
    """Return the 3 immutable artifacts of one replicate: (sim, methods, meta)."""
    mpath, jpath = _methods_paths(results_dir, cell, rep_id)
    sim_path = cell_dir(results_dir, cell) / f"{rep_id}.parquet"
    return sim_path, mpath, jpath


def validate_replicate(results_dir, cell: Cell, rep_id: int, n_variants: int,
                       *, expected_methods=None) -> bool:
    """True iff ``rep_id`` is a COMPLETE, readable replicate (crash-safe resume, I1).

    Cheap path first (all 3 artifacts present); only then the deep read-back:
      - sim parquet reads, has ``n_variants`` rows and the (z, beta_true, is_causal) columns;
      - methods parquet reads, has every method x ``n_variants`` rows;
      - meta json parses and carries all methods with a status + credible_sets list.
    A truncated/partial/missing artifact (an interrupted write) returns False so the caller
    cleans + recomputes it rather than trusting it. Never raises (corruption => False).
    """
    sim_path, mpath, jpath = replicate_artifact_paths(results_dir, cell, rep_id)
    if not (sim_path.exists() and mpath.exists() and jpath.exists()):
        return False
    try:
        sim_df = pl.read_parquet(sim_path)
        if sim_df.height != n_variants:
            return False
        if not {"z", "beta_true", "is_causal"}.issubset(sim_df.columns):
            return False
        if cell.dgp_version == "v2":
            if "variant_id" not in sim_df.columns or not replicate_diag_path(
                    results_dir, cell, rep_id).exists():
                return False
            read_replicate_diag(results_dir, cell, rep_id, validate=True)
        mdf = pl.read_parquet(mpath)
        meta = json.loads(jpath.read_text(encoding="utf-8"))
        expected = set(METHODS if expected_methods is None else expected_methods)
        if set(meta) != expected:
            return False
        for name in expected:
            sub = mdf.filter(pl.col("method") == name)
            if sub.height != n_variants:
                return False
            m = meta[name]
            if "status" not in m or "credible_sets" not in m:
                return False
    except Exception:
        return False
    return True


def cleanup_partial_replicate(results_dir, cell: Cell, rep_id: int) -> list[str]:
    """Delete any artifacts of an INCOMPLETE/invalid replicate so it can be recomputed.

    Only ever called on a replicate that ``validate_replicate`` rejected (i.e. never a
    complete one), so  immutability of *valid* replicates is preserved. Returns the
    list of paths actually removed (for logging).
    """
    removed = []
    for p in replicate_artifact_paths(results_dir, cell, rep_id):
        if p.exists():
            p.unlink()
            removed.append(str(p))
    dp = replicate_diag_path(results_dir, cell, rep_id)
    if dp.exists():
        dp.unlink()
        removed.append(str(dp))
    return removed


def persist_replicate(results_dir, cell: Cell, rep_id: int, sim: SimResult,
                      results: dict[str, FineMapResult], *, variant_ids=None) -> None:
    """Write the simulation and per-method outputs without overwriting existing files."""
    write_replicate(results_dir, cell, rep_id, sim, variant_ids=variant_ids)
    mpath, jpath = _methods_paths(results_dir, cell, rep_id)
    if mpath.exists() or jpath.exists():
        raise FileExistsError(f"refusing to overwrite immutable method outputs: {mpath}")

    p = sim.z.shape[0]
    frames, meta = [], {}
    for name, res in results.items():
        union = cs_union_indices(res, CS_COVERAGE_LEVEL)
        in_cs = np.zeros(p, dtype=bool)
        if union:
            in_cs[list(union)] = True
        columns = {
            "method": [name] * p,
            "variant_index": np.arange(p, dtype=np.int64),
            "pip": np.asarray(res.pip, dtype=np.float64),
            "in_cs95": in_cs,
        }
        if variant_ids is not None:
            columns["variant_id"] = [str(v) for v in variant_ids]
        frames.append(pl.DataFrame(columns))
        meta[name] = {
            "converged": bool(res.converged), "status": res.status,
            "runtime_s": float(res.runtime_s),
            "credible_sets": [
                {"indices": [int(i) for i in cs.indices],
                 "coverage_level": float(cs.coverage_level),
                 "purity_min_abs_corr": float(cs.purity_min_abs_corr),
                 "passes_native_threshold": bool(cs.passes_native_threshold)}
                for cs in res.credible_sets
            ],
        }
    atomic_write_parquet(pl.concat(frames), mpath)
    atomic_write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", jpath)


def reconstruct_results(results_dir, cell: Cell, rep_id: int) -> dict[str, FineMapResult]:
    """Rebuild ``{method: FineMapResult}`` from the persisted parquet + meta (for the gates)."""
    mpath, jpath = _methods_paths(results_dir, cell, rep_id)
    df = pl.read_parquet(mpath)
    meta = json.loads(jpath.read_text(encoding="utf-8"))
    out: dict[str, FineMapResult] = {}
    for name, m in meta.items():
        sub = df.filter(pl.col("method") == name).sort("variant_index")
        css = [CredibleSet(indices=np.asarray(cs["indices"], dtype=int),
                           coverage_level=cs["coverage_level"],
                           purity_min_abs_corr=cs["purity_min_abs_corr"],
                           passes_native_threshold=cs["passes_native_threshold"])
               for cs in m["credible_sets"]]
        out[name] = FineMapResult(
            method=name, pip=sub["pip"].to_numpy(), credible_sets=css,
            converged=m["converged"], status=m["status"], runtime_s=m["runtime_s"],
        )
    return out
