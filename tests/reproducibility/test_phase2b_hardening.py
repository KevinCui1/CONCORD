"""Reject incomplete, duplicate or inconsistent pilot inputs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from concord.harness.g1_cells import (
    G1B_BETA, METHODS, cleanup_partial_replicate, make_cell, persist_replicate,
    replicate_artifact_paths, validate_replicate,
)
from concord.harness import gates
from concord.harness.io_intermediates import write_manifest, write_replicate
from concord.harness.rss_simulate import SimResult
from concord.harness.rused import build_R_used
from concord.harness.synthetic_ld import synthetic_ld
from concord.methods.base import CredibleSet, FineMapResult

PHASE2B = Path(__file__).resolve().parents[2] / "analysis" / "milestones" / "M1.4_gate_eval" / "phase2b"


def _load_eval_module():
    import sys
    spec = importlib.util.spec_from_file_location("concord_evaluate_gates", PHASE2B / "evaluate_gates.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # so the module's @dataclass resolves cls.__module__
    spec.loader.exec_module(mod)
    return mod


def _fmr(p, *, pip=None, css=()):
    return FineMapResult(method="m", pip=(np.zeros(p) if pip is None else np.asarray(pip, float)),
                         credible_sets=list(css), status="ok")


def _results(p, *, css_by_method=None):
    css_by_method = css_by_method or {}
    return {name: _fmr(p, css=css_by_method.get(name, ())) for name in METHODS}


def test_validate_replicate_complete_then_partial_then_cleanup(tmp_path):
    p = 8
    R = build_R_used(synthetic_ld(p, np.random.default_rng(1)))
    cell = make_cell("G1a", "chr1_1_2", R, 20260604)
    sim = SimResult(z=np.zeros(p), beta=np.zeros(p), causal_idx=np.empty(0, dtype=int))
    persist_replicate(tmp_path, cell, 0, sim, _results(p))

    assert validate_replicate(tmp_path, cell, 0, p) is True

    sim_path, mpath, jpath = replicate_artifact_paths(tmp_path, cell, 0)
    # wrong n_variants -> invalid (shape guard)
    assert validate_replicate(tmp_path, cell, 0, p + 1) is False
    # truncated methods parquet -> invalid (unreadable), never trusted as complete
    mpath.write_bytes(b"not a parquet")
    assert validate_replicate(tmp_path, cell, 0, p) is False
    # missing meta json -> invalid
    jpath.unlink()
    assert validate_replicate(tmp_path, cell, 0, p) is False

    removed = cleanup_partial_replicate(tmp_path, cell, 0)
    assert removed and all(not Path(x).exists() for x in replicate_artifact_paths(tmp_path, cell, 0))


def test_validate_rejects_missing_method(tmp_path):
    """A meta json missing a method (incomplete write) is not a complete replicate."""
    p = 6
    R = build_R_used(synthetic_ld(p, np.random.default_rng(2)))
    cell = make_cell("G1a", "chr2_1_2", R, 20260604)
    sim = SimResult(z=np.zeros(p), beta=np.zeros(p), causal_idx=np.empty(0, dtype=int))
    persist_replicate(tmp_path, cell, 0, sim, _results(p))
    _, _, jpath = replicate_artifact_paths(tmp_path, cell, 0)
    meta = json.loads(jpath.read_text())
    meta.pop(next(iter(METHODS)))           # drop one method
    jpath.write_text(json.dumps(meta))
    assert validate_replicate(tmp_path, cell, 0, p) is False


def test_g1b_emission_and_conditional_coverage():
    p = 20
    causal = [np.array([3])]
    # rep1: emits a 95% CS containing the causal (covered)
    cs_cov = CredibleSet(indices=np.array([2, 3, 4]), coverage_level=0.95,
                         purity_min_abs_corr=0.9, passes_native_threshold=True)
    r_cov = _fmr(p, css=[cs_cov])
    # rep2: emits a 95% CS NOT containing the causal (emitted but not covered)
    cs_miss = CredibleSet(indices=np.array([10, 11]), coverage_level=0.95,
                          purity_min_abs_corr=0.9, passes_native_threshold=True)
    r_miss = _fmr(p, css=[cs_miss])
    # rep3: abstains (no 95% CS) -> unconditional miss, excluded from conditional
    r_abstain = _fmr(p, css=[])

    ls = gates.g1b_locus_stats([r_cov, r_miss, r_abstain], [causal[0]] * 3, n_variants=p)
    assert ls["coverage"] == pytest.approx(1 / 3)          # unconditional: 1 of 3 covered
    assert ls["emission_rate"] == pytest.approx(2 / 3)     # 2 of 3 emitted
    assert ls["conditional_coverage"] == pytest.approx(1 / 2)  # 1 covered of 2 emitting

    # all-abstain locus -> conditional coverage is NaN (no emitting reps), not 0/0 crash
    ls0 = gates.g1b_locus_stats([r_abstain, r_abstain], [causal[0]] * 2, n_variants=p)
    assert ls0["emission_rate"] == 0.0 and np.isnan(ls0["conditional_coverage"])


def _g1a_data(pip_vectors):
    """Build a minimal aggregate() input: one G1a locus with the given per-rep PIP vectors
    (same for all methods), plus one trivial all-abstain G1b locus so the G1b loop is clean."""
    p = len(pip_vectors[0])
    g1a_reps = [{m: _fmr(p, pip=v) for m in METHODS} for v in pip_vectors]
    g1b_reps = [{m: _fmr(p) for m in METHODS}]
    return {
        "G1a": {"chrA": {"p": p, "reps": g1a_reps, "causal": [np.empty(0, int)] * len(pip_vectors)}},
        "G1b": {"chrB": {"p": p, "reps": g1b_reps, "causal": [np.array([0])]}},
    }


def test_g1a_pass_requires_frac_pip_criterion():
    ev = _load_eval_module()
    p = 2000
    # Clean null: all PIP tiny -> all three criteria pass -> PASS True.
    clean = ev.aggregate(_g1a_data([np.full(p, 1e-4)]))
    for m in METHODS:
        a = clean["G1a"][m]
        assert a["pass_confident_fp"] and a["pass_mean_pip"] and a["pass_frac_pip_ge_0_5"]
        assert a["PASS"] is True

    # Inflated frac: set 5 of 2000 variants to PIP=0.6 -> frac = 5/2000 = 2.5e-3 > 1e-3 bar.
    pip = np.full(p, 1e-4); pip[:5] = 0.6
    infl = ev.aggregate(_g1a_data([pip]))
    for m in METHODS:
        a = infl["G1a"][m]
        assert a["pass_frac_pip_ge_0_5"] is False
        assert a["PASS"] is False                          # the frac criterion now gates PASS


def _build_run(results_dir, prefixes, reps, frozen_beta, *, n_var=8):
    """Create a complete on-disk run: G1a + G1b cells for each prefix, each with ``reps`` sim parquets."""
    loci = [{"prefix": pre} for pre in prefixes]
    for pre in prefixes:
        import hashlib
        stable = int.from_bytes(hashlib.sha256(pre.encode()).digest()[:8], "big")
        R = build_R_used(synthetic_ld(n_var, np.random.default_rng(stable)))
        for kind in ("G1a", "G1b"):
            beta = frozen_beta if kind == "G1b" else None
            cell = make_cell(kind, pre, R, 20260604, beta=beta)
            write_manifest(results_dir, cell)
            for rep in range(reps):
                sim = SimResult(z=np.zeros(n_var), beta=np.zeros(n_var),
                                causal_idx=(np.array([0]) if kind == "G1b" else np.empty(0, int)))
                write_replicate(results_dir, cell, rep, sim)
    return loci


def test_run_integrity_full_ok_and_refusals(tmp_path, monkeypatch):
    ev = _load_eval_module()
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    reps, beta = 3, float(G1B_BETA)
    loci = _build_run(tmp_path, ["chr1_1_2", "chr2_1_2"], reps, beta)

    found, extras = ev._discover_cells()
    # complete run -> OK (no raise)
    ev.check_run_integrity(found, extras, loci, reps, beta, smoke=False)

    # missing a locus -> refuse in full mode, allow in smoke
    loci3 = loci + [{"prefix": "chr3_1_2"}]
    with pytest.raises(SystemExit):
        ev.check_run_integrity(found, extras, loci3, reps, beta, smoke=False)
    ev.check_run_integrity(found, extras, loci3, reps, beta, smoke=True)

    # wrong frozen beta -> refuse even in smoke (manifest<->config mismatch)
    with pytest.raises(SystemExit):
        ev.check_run_integrity(found, extras, loci, reps, beta + 1e-3, smoke=True)

    # missing one replicate -> refuse
    a_cell_dir = next(iter((tmp_path).glob("cell=*")))
    next(a_cell_dir.glob("*.parquet")).unlink()
    found2, extras2 = ev._discover_cells()
    with pytest.raises(SystemExit):
        ev.check_run_integrity(found2, extras2, loci, reps, beta, smoke=True)


def test_run_integrity_duplicate_cell_refused(tmp_path, monkeypatch):
    ev = _load_eval_module()
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    reps, beta = 2, float(G1B_BETA)
    _build_run(tmp_path, ["chr1_1_2"], reps, beta)
    # forge a SECOND G1b cell dir for the same ld_id but a different hash + different beta
    R = build_R_used(synthetic_ld(8, np.random.default_rng(9)))
    dup = make_cell("G1b", "chr1_1_2", R, 20260604, beta=beta + 5e-3)
    write_manifest(tmp_path, dup)
    with pytest.raises(SystemExit):
        ev._discover_cells()                                # duplicate (gate, ld_id) -> STOP


def test_o1_cached_rtxt_byte_identical(tmp_path):
    from concord.methods import susie_rss
    R = build_R_used(synthetic_ld(25, np.random.default_rng(4)))
    cached = susie_rss._cached_r_txt(R)
    fresh = tmp_path / "R.txt"
    np.savetxt(fresh, R)
    assert cached.read_bytes() == fresh.read_bytes()        # bit-identical to a fresh np.savetxt
    # a second request for the same R reuses the same cached file (no rewrite)
    assert susie_rss._cached_r_txt(R) == cached
