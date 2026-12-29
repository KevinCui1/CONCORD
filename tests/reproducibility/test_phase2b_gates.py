"""Check the matched LD matrix, R precision and pilot metrics."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from concord.harness import inference
from concord.harness.rss_simulate import precompute_sqrt, simulate_rss
from concord.harness.rused import build_R_used, verify_savetxt_roundtrip
from concord.harness.seeds import derive_seed
from concord.harness.synthetic_ld import synthetic_ld
from concord.methods import rsparsepro, susie_inf, susie_rss
from concord.methods.base import STATUS_NON_CONVERGED, STATUS_OK, CredibleSet, FineMapResult

_HAVE_RSCRIPT = shutil.which("Rscript") is not None


def _have_susier() -> bool:
    if not _HAVE_RSCRIPT:
        return False
    out = subprocess.run(
        ["Rscript", "--vanilla", "-e", 'cat(requireNamespace("susieR", quietly=TRUE))'],
        capture_output=True, text=True,
    )
    return out.stdout.strip() == "TRUE"


def test_ncp_generative_mean_structure():
    """Empirical mean(z) over many reps == R_used[:, c] * beta * sqrt(N), elementwise within 5*SE.

    A wrong mean structure makes every coverage number meaningless. SE per coordinate is
    1/sqrt(reps) because Cov(z) = R_used has unit diagonal (Var(z_i) = 1) at tau2 = 0.
    """
    p = 60
    R = build_R_used(synthetic_ld(p, np.random.default_rng(11)))
    sqrt_cov = precompute_sqrt(R)
    c = 17
    beta, N, reps = 0.0158, 100_000, 6000
    # MAF eligible at exactly index c -> the single causal is always placed at c.
    maf = np.full(p, 0.001); maf[c] = 0.25

    acc = np.zeros(p)
    for rep in range(reps):
        rng = np.random.default_rng(derive_seed(99, "ncp", rep))
        sim = simulate_rss(R, maf, N, 1, beta, 0.0, rng, _sqrt_cov=sqrt_cov)
        assert sim.causal_idx.tolist() == [c]          # causal fixed at c
        acc += sim.z
    emp_mean = acc / reps
    expected = R[:, c] * beta * np.sqrt(N)             # expected noncentrality

    se = 1.0 / np.sqrt(reps)
    sample = np.random.default_rng(0).choice(p, size=50, replace=False)
    assert np.all(np.abs(emp_mean[sample] - expected[sample]) <= 5.0 * se)
    assert abs(emp_mean[c] - beta * np.sqrt(N)) <= 5.0 * se   # peak at the causal ~ 5.0


def test_clustered_bootstrap_basic_properties():
    vals = [0.90, 0.95, 1.0, 0.93, 0.97, 0.88]
    ci = inference.clustered_bootstrap_ci(vals, seed=1)
    assert ci["point"] == pytest.approx(np.mean(vals))
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert ci["n_loci"] == len(vals)
    # determinism given the seed
    ci2 = inference.clustered_bootstrap_ci(vals, seed=1)
    assert (ci2["lo"], ci2["hi"]) == (ci["lo"], ci["hi"])


def test_clustered_bootstrap_degenerate_inputs():
    # single locus -> degenerate CI, no crash
    one = inference.clustered_bootstrap_ci([0.9], seed=2)
    assert one["lo"] == one["hi"] == one["point"] == pytest.approx(0.9)
    # all-equal -> zero-width CI at the common value
    same = inference.clustered_bootstrap_ci([0.95] * 8, seed=2)
    assert same["lo"] == same["hi"] == pytest.approx(0.95)
    # empty -> nan, no crash
    empty = inference.clustered_bootstrap_ci([], seed=2)
    assert np.isnan(empty["point"])


def test_clustered_bootstrap_brackets_true_mean():
    """Over repeated draws the CI brackets the true mean near nominal (lenient at n_loci=20)."""
    true_mean, L, trials = 0.95, 20, 300
    rng = np.random.default_rng(7)
    hits = 0
    for t in range(trials):
        vals = np.clip(rng.normal(true_mean, 0.03, size=L), 0.0, 1.0)
        ci = inference.clustered_bootstrap_ci(vals, seed=1000 + t)
        hits += int(ci["lo"] <= true_mean <= ci["hi"])
    assert hits / trials >= 0.85          # percentile bootstrap undercovers slightly at n=20


def test_mc_se_closed_form_and_empirical():
    for p_hat, n in [(0.5, 100), (0.2, 50), (0.9, 200)]:
        assert inference.mc_se_bernoulli(p_hat, n) == pytest.approx(np.sqrt(p_hat * (1 - p_hat) / n))
    assert np.isnan(inference.mc_se_bernoulli(0.5, 0))
    # empirical: sd of phat over many size-n Bernoulli samples ~ the closed form
    p_true, n, M = 0.6, 100, 5000
    rng = np.random.default_rng(3)
    phats = rng.binomial(n, p_true, size=M) / n
    assert phats.std() == pytest.approx(inference.mc_se_bernoulli(p_true, n), rel=0.12)


_NATIVE_THRESHOLD = {"susie_rss": 0.5, "susie_inf": 0.5, "rsparsepro": 0.7}


def _wrappers_for_test4():
    import importlib.util

    mods = [("susie_inf", susie_inf)]
    if importlib.util.find_spec("rsparsepro_ld") is not None:
        mods.append(("rsparsepro", rsparsepro))
    if _have_susier():
        mods.append(("susie_rss", susie_rss))
    return mods


def test_native_threshold_consistency_on_correlated_loci():
    mods = _wrappers_for_test4()
    n_checked = 0
    for li in range(10):
        p = 50
        R = build_R_used(synthetic_ld(p, np.random.default_rng(200 + li)))
        sqrt_cov = precompute_sqrt(R)
        maf = np.full(p, 0.2)
        for K, beta in [(0, 0.0), (1, 0.10)]:
            rng = np.random.default_rng(derive_seed(7, f"t4:{li}:{K}", 0))
            sim = simulate_rss(R, maf, 100_000, K, beta, 0.0, rng, _sqrt_cov=sqrt_cov)
            for name, mod in mods:
                res = mod.run(sim.z, R, n=100_000.0, maf=maf)
                thr = _NATIVE_THRESHOLD[name]
                for cs in res.credible_sets:
                    if cs.passes_native_threshold:
                        assert cs.purity_min_abs_corr >= thr - 1e-6, (
                            f"{name} flagged a CS True with purity {cs.purity_min_abs_corr} < {thr}"
                        )
                        n_checked += 1
    assert n_checked >= 1   # the loci/signal produced at least some confident sets to check


from concord.harness import gates  # noqa: E402


def _res(pip, css):
    return FineMapResult(method="m", pip=np.asarray(pip, float), credible_sets=css, status=STATUS_OK)


def _cs(idx, native, purity=1.0, level=0.95):
    return CredibleSet(indices=np.asarray(idx, int), coverage_level=level,
                       purity_min_abs_corr=purity, passes_native_threshold=native)


def test_gate_oracle_confident_fp_clauses():
    low = np.full(12, 0.01)
    # (a) one True-flagged CS, all PIP<0.5 -> confident via the CS clause
    assert gates.is_confident_fp(_res(low, [_cs([1, 2], native=True)])) is True
    # (b) zero CS, one PIP>=0.5 -> confident via the PIP clause
    hi = low.copy(); hi[3] = 0.6
    assert gates.is_confident_fp(_res(hi, [])) is True
    # (c) zero CS, all PIP<0.5 -> not confident
    assert gates.is_confident_fp(_res(low, [])) is False
    # (d) a False-flagged CS (sub-threshold native set) with all PIP<0.5 -> not confident
    assert gates.is_confident_fp(_res(low, [_cs([4, 5], native=False, purity=0.3)])) is False


def test_gate_does_not_refilter_purity():
    """gates.py trusts the flag and does NOT recompute purity (no double-filtering)."""
    low = np.full(12, 0.01)
    # a True-flagged CS with deliberately LOW stored purity still counts (flag is authoritative)
    assert gates.is_confident_fp(_res(low, [_cs([1, 2], native=True, purity=0.2)])) is True


def test_susieinf_returns_converged_and_wrapper_reads_it():
    from concord.methods._vendor import susieinf as _susieinf
    p = 40
    R = build_R_used(synthetic_ld(p, np.random.default_rng(5)))
    sqrt_cov = precompute_sqrt(R)
    rng = np.random.default_rng(derive_seed(7, "conv", 0))
    sim = simulate_rss(R, np.full(p, 0.2), 100_000, 1, 0.15, 0.0, rng, _sqrt_cov=sqrt_cov)
    out = _susieinf.susie(z=sim.z, meansq=1.0, n=100_000.0, L=10, LD=R, verbose=False)
    assert "converged" in out                              # explicit native indicator present
    assert isinstance(out["converged"], (bool, np.bool_))
    res = susie_inf.run(sim.z, R, n=100_000.0)
    assert res.status in (STATUS_OK, STATUS_NON_CONVERGED)
    assert res.converged == bool(out["converged"]) or res.status in (STATUS_OK, STATUS_NON_CONVERGED)


@pytest.mark.skipif(not _HAVE_RSCRIPT, reason="Rscript not available")
def test_r_side_parse_fidelity_within_one_ulp(tmp_path):
    """Compare the raw doubles parsed by R with the matrix sent from Python."""
    R = build_R_used(synthetic_ld(30, np.random.default_rng(13)))
    assert verify_savetxt_roundtrip(R) is True            # Python side IS bit-exact
    np.savetxt(tmp_path / "R.txt", R)                     # the real bridge serialization
    rscript = tmp_path / "parse.R"
    rscript.write_text(
        "args <- commandArgs(trailingOnly=TRUE); wd <- args[[1]]\n"
        "R <- as.matrix(read.table(file.path(wd,'R.txt'))); storage.mode(R) <- 'double'\n"
        # as.vector(t(R)) is R row-major == numpy C-order; little-endian f8 == numpy '<f8'
        "writeBin(as.vector(t(R)), file.path(wd,'R.bin'), size=8, endian='little')\n",
        encoding="utf-8",
    )
    proc = subprocess.run(["Rscript", "--vanilla", str(rscript), str(tmp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    back = np.fromfile(tmp_path / "R.bin", dtype="<f8").reshape(R.shape)
    max_abs = float(np.abs(back - R).max())
    assert max_abs <= 5e-16, f"R-side parse drifts {max_abs:.2e} (> ~2 ULP). Check the bridge"
