"""Unit tests for the M2 stress-factor components (harness/stress.py, stress_grid.py)."""

from __future__ import annotations

import importlib.util
import numpy as np
import pytest

from concord.harness import stress


@pytest.fixture
def R():
    rng = np.random.default_rng(0)
    p = 12
    A = rng.standard_normal((p, p))
    M = A @ A.T
    d = np.sqrt(np.diag(M))
    return M / np.outer(d, d)


def test_af_shifted_maf_range_and_shape():
    rng = np.random.default_rng(1)
    maf = np.full(50, 0.25)
    out = stress.af_shifted_maf(maf, rng, shift=0.05)
    assert out.shape == maf.shape
    assert np.all(out >= 1e-4) and np.all(out <= 0.5)
    # roughly a 0.05 shift in magnitude
    assert np.allclose(np.abs(out - 0.25), 0.05)


def test_apply_missingness_drops_fraction_and_remaps():
    rng = np.random.default_rng(2)
    p = 100
    z = rng.standard_normal(p)
    R = np.eye(p)
    maf = np.full(p, 0.2)
    causal = np.array([10, 50])
    keep, z2, R2, maf2, causal2 = stress.apply_missingness(
        z, R, maf, causal, rng, drop_frac=0.05, p_drop_causal=0.0)
    # with p_drop_causal=0, both causals survive and are remapped into the kept ordering
    assert keep.size == p - 5
    assert R2.shape == (keep.size, keep.size)
    assert causal2.size == 2
    for c in causal2:
        assert keep[c] in (10, 50)


def test_ascertain_winners_curse_keeps_significant():
    rng = np.random.default_rng(3)

    def sim_fn(r):
        z = r.standard_normal(20)
        z[0] = 7.0  # force a clear lead
        return stress.SimResult(z=z, beta=np.zeros(20), causal_idx=np.array([0]))

    res, tries = stress.ascertain_winners_curse(sim_fn, rng, z_thresh=stress.GW_SIG_Z)
    assert np.max(np.abs(res.z)) >= stress.GW_SIG_Z
    assert tries == 1


def test_n_heterogeneity_vector_values():
    rng = np.random.default_rng(4)
    v = stress.n_heterogeneity_vector(1000, 100_000, rng, mix=(0.5, 1.0, 2.0))
    assert v.shape == (1000,)
    assert set(np.unique(v / 100_000).round(3).tolist()) <= {0.5, 1.0, 2.0}


def test_synthetic_oos_is_valid_correlation(R):
    rng = np.random.default_rng(5)
    Rf = stress.synthetic_oos_reference(R, rng, strength=0.2)
    assert Rf.shape == R.shape
    assert np.allclose(np.diag(Rf), 1.0, atol=1e-6)
    assert np.linalg.eigvalsh(0.5 * (Rf + Rf.T)).min() >= -1e-8
    # it actually differs from R (a real mismatch)
    assert np.abs(Rf - R).max() > 1e-3


def test_coverage_and_high_pip():
    from concord.methods.base import CredibleSet, FineMapResult
    p = 10
    pip = np.zeros(p)
    pip[3] = 0.95   # true causal, high-pip
    pip[7] = 0.92   # false high-pip call
    cs = CredibleSet(indices=np.array([3]), coverage_level=0.95,
                     purity_min_abs_corr=1.0, passes_native_threshold=True)
    res = FineMapResult(method="m", pip=pip, credible_sets=[cs])
    covered, ncall, nfalse = stress.coverage_and_high_pip(res, [3], pip_level=0.9)
    assert covered is True
    assert ncall == 2
    assert nfalse == 1


def test_make_stress_cell_distinct_hashes(R):
    from concord.harness.stress import StressSpec, make_stress_cell
    c1 = make_stress_cell(StressSpec("in_sample", 0.0), "chrX", R, K=1, beta=0.02,
                          n_samples=100_000, base_seed=1, r_fit_sha256="aaa")
    c2 = make_stress_cell(StressSpec("1000g_eur", 0.0), "chrX", R, K=1, beta=0.02,
                          n_samples=100_000, base_seed=1, r_fit_sha256="bbb")
    c3 = make_stress_cell(StressSpec("in_sample", 5.0), "chrX", R, K=1, beta=0.02,
                          n_samples=100_000, base_seed=1, r_fit_sha256="aaa")
    assert len({c1.hash, c2.hash, c3.hash}) == 3
    # tau2 scaled by M
    assert c3.tau2 == pytest.approx(5.0 / R.shape[0])


def test_run_stress_replicate_gen_fit_split(R, monkeypatch):
    """gen!=fit: methods receive R_fit, generator uses R_gen; uses stubbed methods (no R subprocess)."""
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.methods.base import FineMapResult

    seen = {}

    class FakeMod:
        def __init__(self, name):
            self.name = name

        def run(self, z, Rmat, n, maf):
            seen[self.name] = Rmat
            return FineMapResult(method=self.name, pip=np.zeros(z.shape[0]))

    methods = {"a": FakeMod("a"), "b": FakeMod("b")}
    R_fit = R + 0.0
    R_fit[0, 1] = R_fit[1, 0] = 0.0   # make it clearly different
    cell = make_stress_cell(StressSpec("1000g_eur", 0.0), "chrX", R, K=1, beta=0.02,
                            n_samples=1000, base_seed=1, r_fit_sha256="bbb")
    maf = np.full(R.shape[0], 0.2)
    sim, results = stress.run_stress_replicate(cell, R, R_fit, maf, maf, 0, methods=methods)
    assert set(results) == {"a", "b"}
    # the fitted reference is R_fit, not R_gen
    assert np.array_equal(seen["a"], R_fit)


def test_run_stress_replicate_records_numerical_failure_as_error(R):
    """A method numerically breaking under a stress reference -> STATUS_ERROR, NOT a propagated crash.

    a method that fails under a stress cell is a finding, recorded, never an
    abort. Structural bugs (KeyError etc.) must still propagate.
    """
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.methods.base import STATUS_ERROR

    class Boom:
        def run(self, z, Rmat, n, maf):
            raise ValueError("array must not contain infs or NaNs")  # the real OOS failure mode

    class StructuralBug:
        def run(self, z, Rmat, n, maf):
            raise KeyError("plumbing")  # NOT a numerical failure -> must propagate

    cell = make_stress_cell(StressSpec("1000g_eur", 0.0), "chrX", R, K=1, beta=0.02,
                            n_samples=1000, base_seed=1, r_fit_sha256="bbb")
    maf = np.full(R.shape[0], 0.2)
    sim, results = stress.run_stress_replicate(cell, R, R, maf, maf, 0, methods={"boom": Boom()})
    assert results["boom"].status == STATUS_ERROR
    assert results["boom"].pip.shape == (R.shape[0],)
    assert "ValueError" in results["boom"].extra["error"]

    with pytest.raises(KeyError):
        stress.run_stress_replicate(cell, R, R, maf, maf, 0, methods={"bug": StructuralBug()})


def test_v1_v2_cells_have_distinct_hashes(R):
    """A v2 cell must never collide with the legacy v1 cell of the same params (versioned stratum)."""
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.harness.dgp_version import DGP_V2
    kw = dict(K=3, beta=0.02, n_samples=100_000, base_seed=1, r_fit_sha256="aaa")
    c1 = make_stress_cell(StressSpec("in_sample", 0.0), "chrX", R, **kw)                 # v1 default
    c2 = make_stress_cell(StressSpec("in_sample", 0.0), "chrX", R, dgp_version=DGP_V2, **kw)
    assert c1.hash != c2.hash
    assert c1.dgp_version == "v1" and c2.dgp_version == "v2"
    assert "dgp_version" not in c1.manifest()            # legacy manifest carries no version key


@pytest.mark.parametrize("field,value", [
    ("vg_target", 0.002), ("norm_cap", 8.0), ("effect_model", "sensitivity"),
    ("run_type", "pilot"), ("purpose", "transport"), ("regime", "other-placement"),
])
def test_v2_cell_identity_binds_every_scientific_knob(R, field, value):
    from concord.harness.dgp_version import DGP_V2
    from concord.harness.stress import StressSpec, make_stress_cell
    kw = dict(K=3, beta=0.0, n_samples=100_000, base_seed=1, r_fit_sha256="fit",
              dgp_version=DGP_V2)
    base = make_stress_cell(StressSpec("in_sample", 0.0), "chrX", R, **kw)
    changed = make_stress_cell(StressSpec("in_sample", 0.0), "chrX", R,
                               **{**kw, field: value})
    assert changed.hash != base.hash


def test_run_stress_replicate_v2_deterministic_and_signed(R):
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.harness.dgp_version import DGP_V2, VG_TARGET
    from concord.methods.base import FineMapResult

    class FakeMod:
        def run(self, z, Rmat, n, maf):
            return FineMapResult(method="f", pip=np.zeros(z.shape[0]))

    methods = {"f": FakeMod()}
    maf = np.full(R.shape[0], 0.2)
    cell = make_stress_cell(StressSpec("in_sample", 0.0), "chrV2", R, K=3, beta=0.0,
                            n_samples=100_000, base_seed=20260718, r_fit_sha256="in_sample",
                            dgp_version=DGP_V2)
    sim1, _ = stress.run_stress_replicate(cell, R, R, maf, maf, 0, methods=methods)
    sim2, _ = stress.run_stress_replicate(cell, R, R, maf, maf, 0, methods=methods)
    assert np.array_equal(sim1.z, sim2.z)                # replay identical
    assert np.array_equal(sim1.beta, sim2.beta)
    assert sim1.diag["dgp_version"] == "v2"
    mags = np.abs(sim1.beta[sim1.causal_idx])
    assert np.allclose(mags, mags[0])                    # equal magnitude (v2), not v1 constant-positive
    assert set(int(s) for s in np.sign(sim1.beta[sim1.causal_idx])) <= {-1, 1}
    assert sim1.diag["realized_vg"] <= VG_TARGET * 1.001
    # a different replicate draws a different stream
    sim_r1, _ = stress.run_stress_replicate(cell, R, R, maf, maf, 1, methods=methods)
    assert not np.array_equal(sim1.z, sim_r1.z)


@pytest.mark.skipif(
    __import__("shutil").which("Rscript") is None
    or importlib.util.find_spec("rsparsepro_ld") is None,
    reason="Rscript/susieR or optional external RSparsePro backend unavailable",
)
def test_v2_real_fine_mappers_end_to_end():
    """The full production worker path on a DGP_V2 sim: all three real fine-mappers fit and return
    valid results (guards that signed/normalized v2 effects don't break the Stage-1 methods)."""
    from concord.harness.stress import StressSpec, make_stress_cell
    from concord.harness.dgp_version import DGP_V2
    from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf

    rng = np.random.default_rng(7)
    p = 40
    Rm = synthetic_ld(p, rng)
    maf = synthetic_maf(p, rng)
    cell = make_stress_cell(StressSpec("in_sample", 0.0), "chrE2E", Rm, K=3, beta=0.0,
                            n_samples=100_000, base_seed=20260718, r_fit_sha256="in_sample",
                            dgp_version=DGP_V2)
    sim, res = stress.run_stress_replicate(cell, Rm, Rm, maf, maf, 0)
    assert set(res) == set(stress.METHODS)
    for r in res.values():
        assert r.status == "ok"
        assert r.pip.shape == (p,)
        assert np.all((r.pip >= 0) & (r.pip <= 1))


def test_stress_grid_twelve_cells():
    from concord.harness import stress_grid
    specs = stress_grid.headline_specs()
    assert len(specs) == 12
    tiers = {s.ld_tier for s in specs}
    factors = {s.tau2_factor for s in specs}
    assert tiers == set(stress_grid.LD_TIERS)
    assert factors == set(stress_grid.TAU2_FACTORS)
    assert stress_grid.headline_beta() > 0
