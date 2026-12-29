import numpy as np
import pytest

from concord.harness.dgp_version import BETA_ANCHOR_K1, DGP_V2, VG_TARGET
from concord.harness.placement import ANNOTATION_ENRICHED, CFP, NEUTRAL
from concord.harness.rss_simulate import draw_effects_v2, precompute_sqrt, simulate_rss
from concord.harness.synthetic_ld import synthetic_ld, synthetic_maf


@pytest.fixture
def ld_fixture():
    rng = np.random.default_rng(12345)
    p = 40
    R = synthetic_ld(p, rng)
    maf = synthetic_maf(p, rng)
    return R, maf, p


def test_mean_matches_R_beta_sqrtN():
    """E[z] = R beta sqrt(N), exercising simulate_rss with a forced causal set."""
    rng = np.random.default_rng(2024)
    p = 30
    R = synthetic_ld(p, rng)
    sqrt_cov = precompute_sqrt(R)

    # Force exactly K=2 eligible variants so placement is deterministic.
    causal = np.array([5, 19])
    maf = np.full(p, 0.001)        # ineligible everywhere ...
    maf[causal] = 0.25            # ... except the two intended causals
    beta, N = 0.05, 50_000

    beta_vec = np.zeros(p)
    beta_vec[causal] = beta
    mean_target = R @ (beta_vec * np.sqrt(N))

    n_draws = 8000
    Z = np.empty((n_draws, p))
    for i in range(n_draws):
        res = simulate_rss(R, maf, N, 2, beta, 0.0, np.random.default_rng(i),
                           regime=NEUTRAL, _sqrt_cov=sqrt_cov)
        assert np.array_equal(res.causal_idx, causal)  # placement forced as intended
        Z[i] = res.z

    emp_mean = Z.mean(axis=0)
    se = np.sqrt(1.0 / n_draws)            # diag(R) = 1
    assert np.max(np.abs(emp_mean - mean_target)) < 6 * se


def test_cov_matches_R_when_tau2_zero(ld_fixture):
    """Cov[z] = R for the null (K=0) cell with tau2=0, via simulate_rss."""
    R, maf, p = ld_fixture
    sqrt_cov = precompute_sqrt(R)
    n_draws = 12000
    Z = np.empty((n_draws, p))
    for i in range(n_draws):
        Z[i] = simulate_rss(R, maf, 10_000, 0, 0.0, 0.0, np.random.default_rng(i),
                            _sqrt_cov=sqrt_cov).z
    emp_cov = np.cov(Z, rowvar=False)
    assert np.max(np.abs(emp_cov - R)) < 0.08


def test_cov_scales_with_one_plus_tau2(ld_fixture):
    """Cov[z] = (1+tau2) R for the null cell with tau2>0, via simulate_rss."""
    R, maf, p = ld_fixture
    sqrt_cov = precompute_sqrt(R)
    tau2 = 1.5
    n_draws = 12000
    Z = np.empty((n_draws, p))
    for i in range(n_draws):
        Z[i] = simulate_rss(R, maf, 10_000, 0, 0.0, tau2, np.random.default_rng(i),
                            _sqrt_cov=sqrt_cov).z
    emp_cov = np.cov(Z, rowvar=False)
    target = (1.0 + tau2) * R
    assert np.max(np.abs(emp_cov - target)) < 0.16


def test_precomputed_sqrt_matches_internal(ld_fixture):
    """Passing _sqrt_cov must give identical draws to letting simulate_rss compute it."""
    R, maf, p = ld_fixture
    a = simulate_rss(R, maf, 100_000, 2, 0.15, 0.5, np.random.default_rng(42))
    b = simulate_rss(R, maf, 100_000, 2, 0.15, 0.5, np.random.default_rng(42),
                     _sqrt_cov=precompute_sqrt(R))
    assert np.array_equal(a.z, b.z)


def test_causal_count_and_beta_vector(ld_fixture):
    R, maf, p = ld_fixture
    rng = np.random.default_rng(99)
    res = simulate_rss(R, maf, N=100_000, K=3, beta=0.2, tau2=0.0, rng=rng, regime=NEUTRAL)
    assert res.causal_idx.shape == (3,)
    assert np.all(np.diff(res.causal_idx) > 0)  # sorted, distinct
    assert np.count_nonzero(res.beta) == 3
    assert np.allclose(res.beta[res.causal_idx], 0.2)
    assert np.all(maf[res.causal_idx] >= 0.01)


def test_null_cell_has_no_causals(ld_fixture):
    R, maf, p = ld_fixture
    rng = np.random.default_rng(3)
    res = simulate_rss(R, maf, N=100_000, K=0, beta=0.2, tau2=0.0, rng=rng)
    assert res.causal_idx.size == 0
    assert np.count_nonzero(res.beta) == 0
    assert res.z.shape == (p,)


def test_determinism_same_seed(ld_fixture):
    R, maf, p = ld_fixture
    a = simulate_rss(R, maf, 100_000, 2, 0.15, 0.5, np.random.default_rng(42))
    b = simulate_rss(R, maf, 100_000, 2, 0.15, 0.5, np.random.default_rng(42))
    assert np.array_equal(a.z, b.z)
    assert np.array_equal(a.causal_idx, b.causal_idx)


def test_per_snp_N_vector_accepted(ld_fixture):
    R, maf, p = ld_fixture
    N = np.linspace(20_000, 80_000, p)  # N-heterogeneity factor input
    res = simulate_rss(R, maf, N, K=1, beta=0.1, tau2=0.0, rng=np.random.default_rng(1))
    assert res.z.shape == (p,)


def test_deferred_regimes_raise(ld_fixture):
    R, maf, p = ld_fixture
    for regime in (ANNOTATION_ENRICHED, CFP):
        with pytest.raises(NotImplementedError):
            simulate_rss(R, maf, 100_000, 1, 0.1, 0.0, np.random.default_rng(0), regime=regime)


def test_negative_tau2_rejected(ld_fixture):
    R, maf, p = ld_fixture
    with pytest.raises(ValueError):
        simulate_rss(R, maf, 100_000, 1, 0.1, -0.1, np.random.default_rng(0))


def test_v2_effects_hit_vg_target_uncorrelated():
    """With uncorrelated causals (R_CC = I), bᵀ R_CC b == VG_TARGET exactly for K∈{2,3,5},
    and magnitude = sqrt(VG_TARGET/K) (total signal held constant, per-causal shrinks like 1/√K)."""
    R = np.eye(20)
    for K in (2, 3, 5):
        causal = np.arange(K)
        beta_vec, diag = draw_effects_v2(R, causal, np.random.default_rng(K), vg_target=VG_TARGET)
        assert diag["scaling_fallback"] is False
        assert diag["realized_vg"] == pytest.approx(VG_TARGET)
        mags = np.abs(beta_vec[causal])
        assert np.allclose(mags, np.sqrt(VG_TARGET / K))          # equal magnitude
        assert set(int(s) for s in np.sign(beta_vec[causal])) <= {-1, 1}
        assert len(diag["signs"]) == K
        assert np.count_nonzero(beta_vec) == K                    # only causals nonzero


def test_v2_k1_reduces_to_anchor():
    """K=1: R_CC=[[1]] ⇒ |b| = sqrt(VG_TARGET) = |beta_anchor| (sign randomized)."""
    beta_vec, diag = draw_effects_v2(np.eye(5), np.array([2]),
                                     np.random.default_rng(7), vg_target=VG_TARGET)
    assert abs(beta_vec[2]) == pytest.approx(BETA_ANCHOR_K1)
    assert diag["realized_vg"] == pytest.approx(VG_TARGET)
    assert diag["scaling_fallback"] is False


def test_v2_correlated_no_fallback_still_hits_target():
    """Mildly-correlated causals never trip the cap, and any non-fallback draw hits VG_TARGET exactly."""
    R = np.eye(6)
    R[0, 1] = R[1, 0] = 0.3
    R[0, 2] = R[2, 0] = 0.2
    R[1, 2] = R[2, 1] = 0.1
    for seed in range(12):
        _, diag = draw_effects_v2(R, np.array([0, 1, 2]), np.random.default_rng(seed))
        assert diag["scaling_fallback"] is False
        assert diag["realized_vg"] == pytest.approx(VG_TARGET)


def test_v2_stability_fallback_on_opposite_sign_highly_correlated():
    """Opposite-sign, r=0.99 causals blow up ‖b‖ → fallback to per-causal-variance scaling.

    The fallback path uses m = sqrt(VG_TARGET/K) and the realized bᵀ R_CC b UNDER-shoots the target
    (the numerically safe direction); same-sign draws stay on the exact-target path."""
    R = np.eye(4)
    R[0, 1] = R[1, 0] = 0.99
    causal = np.array([0, 1])
    saw_fallback = saw_exact = False
    for seed in range(60):
        _, diag = draw_effects_v2(R, causal, np.random.default_rng(seed))
        if diag["scaling_fallback"]:
            saw_fallback = True
            assert diag["signs"][0] != diag["signs"][1]           # opposite signs trip the cap
            assert diag["magnitude"] == pytest.approx(np.sqrt(VG_TARGET / 2))
            assert 0.0 < diag["realized_vg"] < VG_TARGET          # undershoots, never explodes
        else:
            saw_exact = True
            assert diag["realized_vg"] == pytest.approx(VG_TARGET)
    assert saw_fallback and saw_exact                             # both branches exercised


def test_simulate_rss_v2_populates_diag_and_ncp(ld_fixture):
    R, maf, p = ld_fixture
    res = simulate_rss(R, maf, 100_000, K=3, beta=0.02, tau2=0.0,
                       rng=np.random.default_rng(5), dgp_version=DGP_V2)
    assert res.diag["dgp_version"] == "v2"
    assert res.diag["K"] == 3
    assert len(res.diag["per_causal_ncp"]) == 3
    assert all(np.isfinite(res.diag["per_causal_ncp"]))
    mags = np.abs(res.beta[res.causal_idx])
    assert np.allclose(mags, mags[0])                             # equal magnitude, beta ignored


def test_simulate_rss_v1_default_leaves_diag_empty(ld_fixture):
    """The legacy path is unchanged: constant scalar beta, empty diag."""
    R, maf, p = ld_fixture
    res = simulate_rss(R, maf, 100_000, 2, 0.15, 0.5, np.random.default_rng(42))
    assert res.diag == {}
    assert np.allclose(res.beta[res.causal_idx], 0.15)           # constant positive scalar (v1)


@pytest.mark.parametrize("bad", [
    np.array([[1.0, np.nan], [np.nan, 1.0]]),
    np.array([[1.0, 0.2], [0.1, 1.0]]),
    np.array([[2.0, 0.0], [0.0, 1.0]]),
    np.array([[1.0, 1.2], [1.2, 1.0]]),
])
def test_v2_rejects_invalid_r_matrices(bad):
    with pytest.raises(ValueError):
        draw_effects_v2(bad, np.array([0]), np.random.default_rng(1))


@pytest.mark.parametrize("causal", [np.array([0, 0]), np.array([-1]), np.array([3])])
def test_v2_rejects_invalid_causal_indices(causal):
    with pytest.raises(ValueError):
        draw_effects_v2(np.eye(3), causal, np.random.default_rng(1))


@pytest.mark.parametrize("kwargs", [{"vg_target": 0.0}, {"vg_target": np.inf},
                                     {"norm_cap": 0.0}, {"norm_cap": np.nan}])
def test_v2_rejects_invalid_scalars(kwargs):
    with pytest.raises(ValueError):
        draw_effects_v2(np.eye(3), np.array([0]), np.random.default_rng(1), **kwargs)
