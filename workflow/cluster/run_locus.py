"""Checksum-bound per-locus DGP-v2 worker.

A locus is complete only after every replicate artifact is validated and an atomic checksum
inventory is written as ``locus.complete.json``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
from typing import Mapping

import numpy as np

from concord.harness.dgp_version import DGP_V2
from concord.harness.g1_cells import cleanup_partial_replicate, persist_replicate, validate_replicate
from concord.harness.io_intermediates import atomic_write_text
from concord.harness.locus_bundle import LocusBundle, read_locus_bundle, sha256_file, write_locus_bundle
from concord.harness.rss_simulate import precompute_sqrt
from concord.harness.rused import r_used_hash
from concord.harness.stress import METHODS, StressSpec, make_stress_cell, run_stress_replicate
from workflow.cluster.campaign import CampaignManifest, build_campaign, read_campaign
from workflow.cluster.storage import S3ArtifactStore, artifact_store

EXIT_OK, EXIT_FATAL_CONFIG = 0, 3
COMPLETION_SCHEMA_VERSION = "concord-locus-completion-v1"
K_GRID = (2, 3, 5)
STRESS_CELLS = tuple(
    StressSpec(tier, tau2f)
    for tier in ("in_sample", "1000g_eur", "1000g_mixed")
    for tau2f in (0.0, 0.5, 2.0, 5.0)
)


def locus_index(n_loci: int | None = None, explicit: int | None = None) -> int:
    raw = str(explicit) if explicit is not None else os.environ.get("JOB_COMPLETION_INDEX", "0")
    try:
        index = int(raw)
    except ValueError as exc:
        raise ValueError(f"JOB_COMPLETION_INDEX must be an integer, got {raw!r}") from exc
    if index < 0 or (n_loci is not None and index >= n_loci):
        raise ValueError(f"JOB_COMPLETION_INDEX {index} outside [0,{n_loci})")
    return index


def _artifact_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "locus.complete.json"
    }


def validate_completion(
    output_dir: str | Path, campaign: CampaignManifest, bundle: LocusBundle,
) -> dict:
    output_dir = Path(output_dir)
    path = output_dir / "locus.complete.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != COMPLETION_SCHEMA_VERSION:
        raise ValueError("unsupported locus-completion schema")
    if doc.get("status") != "complete" or doc.get("run_id") != campaign.run_id:
        raise ValueError("completion status/run ID mismatch")
    if doc.get("campaign_sha256") != campaign.campaign_sha256:
        raise ValueError("completion campaign checksum mismatch")
    if doc.get("bundle_sha256") != bundle.bundle_sha256 or int(doc.get("index", -1)) != bundle.index:
        raise ValueError("completion bundle/index mismatch")
    if doc.get("locus_id") != bundle.locus_id or int(doc.get("n_cells", -1)) != 36:
        raise ValueError("completion locus/cell count mismatch")
    if tuple(doc.get("methods", ())) != tuple(campaign.document["methods"]):
        raise ValueError("completion method contract mismatch")
    cell_hashes = list(doc.get("cell_hashes", ()))
    if len(cell_hashes) != 36 or len(set(cell_hashes)) != 36:
        raise ValueError("completion must contain 36 unique cell hashes")
    actual = _artifact_hashes(output_dir)
    if actual != doc.get("artifacts"):
        raise ValueError("completion artifact inventory/checksums do not match disk")
    if int(doc.get("n_replicates", -1)) != 36 * int(campaign.document["n_reps"]):
        raise ValueError("completion replicate count mismatch")
    return doc


def _validate_bundle_campaign(bundle: LocusBundle, campaign: CampaignManifest,
                              *, allow_frozen: bool = False) -> Mapping:
    allowed = {"draft_local", "frozen"} if allow_frozen else {"draft_local"}
    if campaign.document["state"] not in allowed:
        raise PermissionError("local execution accepts draft_local campaigns only")
    ref = campaign.bundle_ref(bundle.index)
    if str(ref["locus_id"]) != bundle.locus_id:
        raise ValueError("campaign locus ID does not match bundle")
    if str(ref["bundle_sha256"]) != str(bundle.bundle_sha256):
        raise ValueError("campaign bundle checksum does not match loaded bundle")
    if str(ref.get("role")) == "final" and campaign.document["state"] != "frozen":
        raise PermissionError("sealed final loci run only in a frozen production campaign")
    return ref


# Use separate processes because SuSiE-inf draws from NumPy’s global random state.
_WORKER_CTX: dict = {}


def _init_worker(bundle_dir: str, output_dir_str: str, expected_methods: tuple) -> None:
    """Initialize a forkserver worker: reload the bundle + precompute sqrt once, in an isolated process."""
    global _WORKER_CTX
    bundle = read_locus_bundle(bundle_dir, mmap=True)
    R_gen = np.ascontiguousarray(bundle.R_gen, dtype=np.float64)
    _WORKER_CTX = {
        "R_gen": R_gen, "sqrt": precompute_sqrt(R_gen),
        "R_fit": {t: np.ascontiguousarray(m, dtype=np.float64) for t, m in bundle.R_fit_by_tier.items()},
        "maf": np.asarray(bundle.maf_gen, dtype=np.float64),
        "variant_ids": bundle.variant_ids, "n_variants": bundle.n_variants,
        "output_dir": Path(output_dir_str), "expected_methods": tuple(expected_methods),
    }


def _replicate_task(task: tuple) -> int:
    """Run + persist + validate one replicate in a worker process. Returns cleaned-count (0/1).

    Determinism is unchanged from the serial path: each replicate's DGP seeds derive from (cell, rep)
    via explicit PCG64 substreams, and SuSiE-inf's global-RNG use is isolated per process, so the
    result is a pure function of (cell, rep) regardless of order, worker count, or scheduling.
    Workers write disjoint per-(cell, rep) paths, so no shared mutable state is contended.
    """
    from concord.harness.stress import METHODS
    cell, ld_tier, rep = task
    ctx = _WORKER_CTX
    output_dir = ctx["output_dir"]
    cleaned = 1 if cleanup_partial_replicate(output_dir, cell, rep) else 0
    sim, results = run_stress_replicate(
        cell, ctx["R_gen"], ctx["R_fit"][ld_tier], ctx["maf"], ctx["maf"], rep,
        sqrt_cov_gen=ctx["sqrt"], methods=METHODS, v2_r_validated=True,
    )
    persist_replicate(output_dir, cell, rep, sim, results, variant_ids=ctx["variant_ids"])
    if not validate_replicate(output_dir, cell, rep, ctx["n_variants"],
                              expected_methods=ctx["expected_methods"]):
        raise RuntimeError(f"replicate failed post-write validation: {cell.hash}/{rep}")
    return cleaned


def run_locus_grid(
    output_dir: str | Path, bundle: LocusBundle, campaign: CampaignManifest,
    *, methods=None, allow_frozen: bool = False, bundle_dir: str | Path | None = None,
) -> dict:
    """Run/resume the full 3 K × 12 stress-cell grid for a validated bundle.

    ``bundle_dir`` is the on-disk bundle directory; it is required only when
    ``CONCORD_WORKER_CONCURRENCY>1`` so forkserver workers can reload the bundle in isolation.
    """
    bundle.validated()
    methods = METHODS if methods is None else methods
    _validate_bundle_campaign(bundle, campaign, allow_frozen=allow_frozen)
    expected_methods = tuple(campaign.document["methods"])
    if tuple(methods) != expected_methods:
        raise ValueError(f"worker methods must be ordered exactly as {expected_methods}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "locus.complete.json"
    if complete_path.exists():
        doc = validate_completion(output_dir, campaign, bundle)
        return {"written": 0, "skipped": int(doc["n_replicates"]), "completion": doc}

    R_gen = np.ascontiguousarray(bundle.R_gen, dtype=np.float64)
    sqrt_cov_gen = precompute_sqrt(R_gen)
    R_fit_by_tier = {t: np.ascontiguousarray(m, dtype=np.float64)
                     for t, m in bundle.R_fit_by_tier.items()}
    maf = np.asarray(bundle.maf_gen, dtype=np.float64)
    written = skipped = cleaned = 0
    cell_hashes: list[str] = []
    n_reps = int(campaign.document["n_reps"])
    tasks: list[tuple] = []                          # (cell, ld_tier, rep) for reps still needing a run
    for spec_doc in campaign.document["stress_cells"]:
        spec = StressSpec(str(spec_doc["ld_tier"]), float(spec_doc["tau2_factor"]))
        R_fit = R_fit_by_tier[spec.ld_tier]
        for K in campaign.document["K_grid"]:
            cell = make_stress_cell(
                spec, bundle.locus_id, R_gen, K=int(K), beta=0.0,
                n_samples=int(campaign.document["n_samples"]),
                base_seed=int(campaign.document["base_seed"]),
                r_fit_sha256=r_used_hash(R_fit), dgp_version=DGP_V2,
                vg_target=float(campaign.document["vg_target"]),
                norm_cap=float(campaign.document["norm_cap"]),
                effect_model=str(campaign.document["effect_model"]),
                run_type=str(campaign.document["run_type"]),
                purpose=str(campaign.document["purpose"]),
                campaign_sha256=campaign.campaign_sha256,
                bundle_sha256=bundle.bundle_sha256,
            )
            cell_hashes.append(cell.hash)
            for rep in range(n_reps):
                if validate_replicate(output_dir, cell, rep, bundle.n_variants,
                                      expected_methods=expected_methods):
                    skipped += 1
                else:
                    tasks.append((cell, spec.ld_tier, rep))

    # Per-replicate seeds keep results independent of worker scheduling.
    concurrency = max(1, int(os.environ.get("CONCORD_WORKER_CONCURRENCY", "1")))
    if concurrency > 1 and tasks and bundle_dir is not None and methods is METHODS:
        with ProcessPoolExecutor(
            max_workers=min(concurrency, len(tasks)),
            mp_context=mp.get_context("forkserver"),
            initializer=_init_worker,
            initargs=(str(bundle_dir), str(output_dir), expected_methods),
        ) as pool:
            for c in pool.map(_replicate_task, tasks):
                cleaned += c
                written += 1
    else:
        for cell, ld_tier, rep in tasks:
            if cleanup_partial_replicate(output_dir, cell, rep):
                cleaned += 1
            sim, results = run_stress_replicate(
                cell, R_gen, R_fit_by_tier[ld_tier], maf, maf, rep,
                sqrt_cov_gen=sqrt_cov_gen, methods=methods, v2_r_validated=True,
            )
            persist_replicate(output_dir, cell, rep, sim, results, variant_ids=bundle.variant_ids)
            if not validate_replicate(output_dir, cell, rep, bundle.n_variants,
                                      expected_methods=expected_methods):
                raise RuntimeError(f"replicate failed post-write validation: {cell.hash}/{rep}")
            written += 1

    expected_reps = len(campaign.document["K_grid"]) * len(campaign.document["stress_cells"]) * n_reps
    if written + skipped != expected_reps or len(set(cell_hashes)) != 36:
        raise RuntimeError("worker did not produce the expected unique cell/replicate grid")
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION, "status": "complete",
        "run_id": campaign.run_id, "campaign_sha256": campaign.campaign_sha256,
        "bundle_sha256": bundle.bundle_sha256, "index": bundle.index,
        "locus_id": bundle.locus_id, "n_cells": len(set(cell_hashes)),
        "n_replicates": expected_reps, "methods": list(expected_methods),
        "cell_hashes": sorted(set(cell_hashes)), "artifacts": _artifact_hashes(output_dir),
    }
    atomic_write_text(json.dumps(completion, sort_keys=True, indent=2) + "\n", complete_path)
    validate_completion(output_dir, campaign, bundle)
    return {"written": written, "skipped": skipped, "cleaned": cleaned,
            "completion": completion}


def _self_test() -> int:
    from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf
    from concord.methods.base import FineMapResult

    class _FakeMethod:
        @staticmethod
        def run(z, R, n, maf=None):
            p = len(z)
            return FineMapResult(method="fake", pip=np.full(p, 1.0 / p), status="ok", converged=True)

    rng = np.random.default_rng(20260718)
    p = 12
    R_gen = synthetic_ld(p, rng)
    R_eur = synthetic_ld(p, np.random.default_rng(2))
    R_mixed = synthetic_ld(p, np.random.default_rng(3))
    maf = synthetic_maf(p, rng)
    ids = tuple(f"1:{1_000_000+i}:A:G" for i in range(p))
    bundle0 = LocusBundle(
        index=0, locus_id="chrSELFTEST", chrom=np.ones(p, dtype=int),
        position=np.arange(1_000_000, 1_000_000 + p), a1=("A",) * p, a2=("G",) * p,
        variant_ids=ids, maf_gen=maf, R_gen=R_gen,
        R_fit_by_tier={"in_sample": R_gen, "1000g_eur": R_eur, "1000g_mixed": R_mixed},
        source_provenance={"kind": "synthetic_self_test"},
    )
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bundle_path = write_locus_bundle(bundle0, root / "bundles" / "locus=000")
        bundle = read_locus_bundle(bundle_path)
        ref = {"index": 0, "locus_id": bundle.locus_id, "bundle_sha256": bundle.bundle_sha256,
               "relative_path": "locus=000", "role": "synthetic"}
        campaign = build_campaign(
            run_id="self-test", purpose="smoke", run_type="self_test", base_seed=20260718,
            n_reps=1, bundles=[ref], code_provenance={"source_release": "working-tree", "dirty": True},
        )
        fake_methods = {name: _FakeMethod for name in campaign.document["methods"]}
        result = run_locus_grid(root / "results", bundle, campaign, methods=fake_methods)
        assert result["written"] == 36
    print("self-test OK: 36 replicates, tier-specific bundle matrices, completion-last")
    return EXIT_OK


def _run_local(args) -> int:
    if args.storage != "local":
        raise PermissionError("campaign CLI execution is local-only; S3 is reserved for frozen cluster campaigns")
    campaign = read_campaign(args.campaign)
    index = locus_index(len(campaign.bundle_refs), args.index)
    ref = campaign.bundle_ref(index)
    bundle_path = Path(args.bundle_root) / str(ref["relative_path"])
    bundle = read_locus_bundle(bundle_path, mmap=True)
    store = artifact_store(args.storage, args.output_root)
    # A frozen production campaign may be executed over a shared cluster filesystem instead of S3;
    # bundles + campaign remain checksum-bound either way. --allow-frozen opts into that explicitly.
    if args.allow_frozen and campaign.document["state"] == "frozen":
        _validate_cluster_campaign_env(campaign)
    run_locus_grid(store.locus_dir(campaign.run_id, index), bundle, campaign,
                   bundle_dir=bundle_path, allow_frozen=bool(args.allow_frozen))
    return EXIT_OK


def _validate_cluster_campaign_env(campaign: CampaignManifest) -> None:
    expected = {
        "CONCORD_DGP_VERSION": str(campaign.document["dgp_version"]),
        "CONCORD_BASE_SEED": str(campaign.document["base_seed"]),
        "CONCORD_K_GRID": ",".join(str(x) for x in campaign.document["K_grid"]),
        "CONCORD_PLACEMENT": str(campaign.document["placement"]),
        "CONCORD_RUN_TYPE": str(campaign.document["run_type"]),
        "CONCORD_PURPOSE": str(campaign.document["purpose"]),
        "CONCORD_N_LOCI": str(len(campaign.bundle_refs)),
    }
    mismatches = {
        name: {"declared": os.environ.get(name), "campaign": value}
        for name, value in expected.items() if os.environ.get(name) != value
    }
    if mismatches:
        raise ValueError(f"worker environment disagrees with frozen campaign: {mismatches}")


def _run_s3_cluster(index: int, run_id: str) -> int:
    if not run_id or "/" in run_id or run_id in {".", ".."}:
        raise ValueError("CONCORD_RUN_ID must be a non-empty path-safe identifier")
    store = S3ArtifactStore.from_env()
    prefix = os.environ.get("CONCORD_S3_PREFIX", "concord").strip("/")
    if not prefix or ".." in Path(prefix).parts:
        raise ValueError("CONCORD_S3_PREFIX must be a non-empty safe relative prefix")
    with tempfile.TemporaryDirectory(prefix=f"concord-s3-{index:03d}-") as td:
        root = Path(td)
        campaign_path = store.download_file(
            f"{prefix}/{run_id}/campaign.json", root / "campaign.json"
        )
        campaign = read_campaign(campaign_path)
        if campaign.run_id != run_id or campaign.document["state"] != "frozen":
            raise ValueError("cluster worker requires the matching frozen campaign")
        _validate_cluster_campaign_env(campaign)
        ref = campaign.bundle_ref(index)
        bundle_dir = root / "bundle"
        store.download_prefix(
            f"{prefix}/{run_id}/bundles/{str(ref['relative_path']).strip('/')}", bundle_dir
        )
        bundle = read_locus_bundle(bundle_dir, mmap=True)
        results = root / "results"
        run_locus_grid(results, bundle, campaign, allow_frozen=True, bundle_dir=bundle_dir)
        store.upload_locus(f"{prefix}/{run_id}/locus={index:03d}", results)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CONCORD DGP-v2 per-locus worker")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--campaign")
    ap.add_argument("--bundle-root")
    ap.add_argument("--output-root")
    ap.add_argument("--storage", choices=("local", "s3"), default="local")
    ap.add_argument("--index", type=int)
    ap.add_argument("--allow-frozen", action="store_true",
                    help="permit executing a frozen production campaign over a shared filesystem")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.campaign:
        if not args.bundle_root or not args.output_root:
            print("FATAL: --campaign requires --bundle-root and --output-root", file=sys.stderr)
            return EXIT_FATAL_CONFIG
        try:
            return _run_local(args)
        except (ValueError, PermissionError, FileNotFoundError, NotImplementedError) as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return EXIT_FATAL_CONFIG

    required = (
        "CONCORD_RUN_ID", "CONCORD_DGP_VERSION", "CONCORD_BASE_SEED", "CONCORD_K_GRID",
        "CONCORD_PLACEMENT", "CONCORD_RUN_TYPE", "CONCORD_PURPOSE", "CONCORD_N_LOCI",
        "CONCORD_S3_ENDPOINT", "CONCORD_S3_BUCKET",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        print(f"FATAL: required worker environment unset: {missing}. Use --self-test locally.",
              file=sys.stderr)
        return EXIT_FATAL_CONFIG
    try:
        if os.environ["CONCORD_DGP_VERSION"] != DGP_V2:
            raise ValueError("CONCORD_DGP_VERSION must be v2")
        if tuple(int(x) for x in os.environ["CONCORD_K_GRID"].split(",")) != K_GRID:
            raise ValueError(f"CONCORD_K_GRID must be {K_GRID}")
        if int(os.environ["CONCORD_BASE_SEED"]) < 0:
            raise ValueError("CONCORD_BASE_SEED must be non-negative")
        if os.environ["CONCORD_PLACEMENT"] != "neutral":
            raise ValueError("CONCORD_PLACEMENT must be neutral")
        idx = locus_index(int(os.environ["CONCORD_N_LOCI"]))
    except ValueError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return EXIT_FATAL_CONFIG
    try:
        return _run_s3_cluster(idx, os.environ["CONCORD_RUN_ID"])
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return EXIT_FATAL_CONFIG


if __name__ == "__main__":
    raise SystemExit(main())
