from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from workflow.data import ukb_af
from concord.harness import gates
from concord.harness.g1_cells import (
    make_cell, persist_replicate, reconstruct_results, run_replicate,
)
from concord.harness.placement import place_causals
from concord.harness.rused import build_R_used, r_used_hash, verify_R_used, verify_savetxt_roundtrip
from concord.methods.base import STATUS_OK, CredibleSet, FineMapResult


def _near_corr(p=40, seed=0):
    """A unit-diagonal symmetric matrix that is (mildly) non-PSD, like a real LD window."""
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((p, 3)) * 0.5
    C = F @ F.T
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)               # correlation matrix (PSD)
    C = C - 0.02 * np.eye(p)             # push some eigenvalues slightly negative
    C[np.diag_indices(p)] = 1.0          # restore unit diagonal -> mildly non-PSD
    return 0.5 * (C + C.T)


def _result(pip, css):
    return FineMapResult(method="m", pip=np.asarray(pip, dtype=float), credible_sets=css,
                         status=STATUS_OK)


def _cs(indices, level=0.95, native=True, purity=1.0):
    return CredibleSet(indices=np.asarray(indices, dtype=int), coverage_level=level,
                       purity_min_abs_corr=purity, passes_native_threshold=native)


def test_r_used_invariants_pass_on_non_psd_input():
    R = _near_corr(50, seed=1)
    assert np.linalg.eigvalsh(R).min() < 0           # input really is non-PSD
    Ru = build_R_used(R)
    inv = verify_R_used(Ru)
    assert inv["ok"]
    assert inv["min_eig"] >= -1e-10
    assert inv["max_diag_dev"] <= 1e-8
    assert inv["recon_max"] <= 1e-10


def test_r_used_deterministic_hash():
    R = _near_corr(30, seed=2)
    assert r_used_hash(build_R_used(R)) == r_used_hash(build_R_used(R))


def test_r_used_savetxt_roundtrip_is_exact():
    # the SuSiE-RSS bridge serialization (np.savetxt %.18e) must round-trip float64 exactly
    assert verify_savetxt_roundtrip(build_R_used(_near_corr(25, seed=3))) is True


def test_g1a_native_threshold_clause():
    p = 20
    low = np.full(p, 0.01)
    # (a) a CS that does NOT clear the native threshold and no high PIP -> NOT a confident FP
    assert gates.is_confident_fp(_result(low, [_cs([1, 2], native=False)])) is False
    # (b) a CS that DOES clear the native threshold -> confident FP (even with low PIPs)
    assert gates.is_confident_fp(_result(low, [_cs([1, 2], native=True)])) is True
    # (c) no CS but a PIP >= 0.5 -> confident FP
    hi = low.copy(); hi[5] = 0.7
    assert gates.is_confident_fp(_result(hi, [])) is True
    # (d) no CS and all PIP < 0.5 -> NOT a confident FP
    assert gates.is_confident_fp(_result(low, [])) is False


def test_g1a_frac_and_mean_pip():
    pip = np.array([0.0, 0.6, 0.5, 0.1, 0.0])
    assert gates.frac_pip_ge(pip if False else _result(pip, []), 0.5) == pytest.approx(2 / 5)
    assert gates.mean_pip(_result(pip, [])) == pytest.approx(pip.mean())


def test_g1a_aggregation_across_loci():
    fp = _result(np.full(6, 0.01), [_cs([0], native=True)])      # confident FP
    clean = _result(np.full(6, 0.01), [_cs([0], native=False)])  # not
    locus1 = gates.g1a_locus_stats([fp, clean])      # rate 0.5
    locus2 = gates.g1a_locus_stats([clean, clean])   # rate 0.0
    assert locus1["confident_fp_rate"] == pytest.approx(0.5)
    method = gates.g1a_method_stats([locus1, locus2])
    assert method["confident_fp_rate"] == pytest.approx(0.25)   # averaged across loci


def test_g1b_coverage_and_cs_size():
    res = _result(np.zeros(30), [_cs([3, 4, 5], level=0.95)])
    assert gates.causal_covered(res, 4) is True
    assert gates.causal_covered(res, 9) is False
    assert gates.covering_cs_size(res, 4) == 3
    assert gates.covering_cs_size(res, 9) is None


def test_g1b_ignores_non_95_level_sets():
    # a set reported at a different coverage level must NOT count toward 95% coverage
    res = _result(np.zeros(10), [_cs([2], level=0.90)])
    assert gates.causal_covered(res, 2) is False
    assert gates.cs_union_indices(res, 0.95) == set()


def test_g1b_locus_stats_coverage_rate():
    covered = _result(np.zeros(10), [_cs([1], level=0.95)])
    missed = _result(np.zeros(10), [_cs([8], level=0.95)])
    ls = gates.g1b_locus_stats([covered, missed, covered], [1, 1, 1], n_variants=10)
    assert ls["coverage"] == pytest.approx(2 / 3)
    assert ls["median_cs_size"] == 1.0


def test_gate_thresholds_loaded_verbatim():
    g1a = gates.g1a_thresholds()
    g1b = gates.g1b_thresholds()
    assert g1a["confident_fp_max"] == 0.05
    assert g1a["mean_pip_max"] == 0.02
    assert g1b["coverage_hard_floor"] == 0.93
    assert g1b["coverage_conservative_flag"] == 0.97


def _panel_window():
    """A tiny panel window: SNP order == R/z index order (CHR, BP, A1, A2)."""
    return pd.DataFrame({
        "SNP": ["v0", "v1", "v2", "v3", "v4"],
        "CHR": [11, 11, 11, 11, 11],
        "BP": [100, 200, 300, 400, 500],
        "A1": ["A", "C", "G", "T", "A"],
        "A2": ["G", "T", "A", "C", "G"],
    })


def test_maf_pairing_is_index_aligned_with_snp_order():
    snps = _panel_window()
    # distinct MAF per position so a misalignment would be detectable; v3 deliberately unmatched
    lookup = {
        (11, 100, frozenset({"A", "G"})): 0.10,
        (11, 200, frozenset({"C", "T"})): 0.20,
        (11, 300, frozenset({"G", "A"})): 0.005,   # rare -> ineligible
        (11, 500, frozenset({"A", "G"})): 0.40,
    }
    maf, rate = ukb_af.pair_window_maf(snps, lookup)
    assert maf.shape == (len(snps),)               # aligned length == p
    assert maf[0] == pytest.approx(0.10)           # row 0 gets position-100's MAF
    assert maf[1] == pytest.approx(0.20)
    assert maf[2] == pytest.approx(0.005)
    assert np.isnan(maf[3])                         # unmatched -> NaN
    assert maf[4] == pytest.approx(0.40)
    assert rate == pytest.approx(4 / 5)


def test_maf_pairing_allele_swap_fold_invariance():
    snps = _panel_window().iloc[[0]].reset_index(drop=True)   # v0: A/G at 11:100
    # lookup keyed with swapped allele order -> unordered frozenset still matches
    assert ukb_af.pair_window_maf(snps, {(11, 100, frozenset({"G", "A"})): 0.33})[0][0] == pytest.approx(0.33)


def test_maf_placement_index_consistency():
    """place_causals selects an index whose MAF (and hence R/z row) is the intended variant."""
    maf = np.array([0.10, 0.20, 0.005, np.nan, 0.40])   # aligned to snps rows / R index
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = place_causals(maf, 1, rng)[0]
        assert maf[idx] >= 0.01                          # never picks rare/unmatched
        assert idx in (0, 1, 4)                           # the eligible aligned indices


def test_baselinelf_loader_parses_info(tmp_path):
    """The baselineLF .info loader builds (chr,pos,alleles)->MAF over a window, folded to MAF."""
    info = tmp_path / "UKBB.11.info"
    info.write_text(
        "RS ID CHR POS A1 A2 MAF\n"
        "rsA 11:100_A_G 11 100 A G 0.10\n"
        "rsB 11:200_C_T 11 200 C T 0.97\n"     # AF>0.5 -> folded to MAF 0.03
        "rsC 11:999_A_G 11 999 A G 0.25\n",    # outside window -> excluded
        encoding="utf-8",
    )
    lk = ukb_af.load_baselinelf_af_for_windows(tmp_path, [(11, 100, 300)])
    assert lk[(11, 100, frozenset({"A", "G"}))] == pytest.approx(0.10)
    assert lk[(11, 200, frozenset({"C", "T"}))] == pytest.approx(0.03)   # folded
    assert (11, 999, frozenset({"A", "G"})) not in lk                    # window-filtered


class _FakeMethod:
    """A lightweight stand-in for a fine-mapper wrapper (no R subprocess in unit tests)."""
    def __init__(self, name):
        self.name = name

    def run(self, z, R, n, *, maf=None, **kw):
        p = z.shape[0]
        pip = np.full(p, 0.01)
        lead = int(np.argmax(np.abs(z)))
        pip[lead] = 0.9
        cs = CredibleSet(indices=np.array([lead]), coverage_level=0.95,
                         purity_min_abs_corr=1.0, passes_native_threshold=True)
        return FineMapResult(method=self.name, pip=pip, credible_sets=[cs], status=STATUS_OK)


def test_g1_cells_runner_and_persistence_roundtrip(tmp_path):
    R = build_R_used(_near_corr(12, seed=7))
    p = R.shape[0]
    maf = np.full(p, 0.2); maf[0] = np.nan        # one ineligible variant
    fake = {"susie_rss": _FakeMethod("susie_rss"), "susie_inf": _FakeMethod("susie_inf")}

    cell = make_cell("G1b", "chrTEST_0_1", R, base_seed=20260604)
    assert cell.K == 1 and cell.beta == pytest.approx(5.0 / np.sqrt(100_000))
    assert cell.extra["r_used_sha256"] == r_used_hash(R)

    sim, results = run_replicate(cell, R, maf, rep_id=0, methods=fake)
    assert sim.causal_idx.size == 1 and maf[sim.causal_idx[0]] >= 0.01   # causal is eligible+aligned
    assert set(results) == {"susie_rss", "susie_inf"}

    persist_replicate(tmp_path, cell, 0, sim, results)
    with pytest.raises(FileExistsError):                                 # immutability
        persist_replicate(tmp_path, cell, 0, sim, results)

    rec = reconstruct_results(tmp_path, cell, 0)
    for name in fake:
        np.testing.assert_array_equal(rec[name].pip, results[name].pip)
        assert gates.causal_covered(rec[name], sim.causal_idx) == gates.causal_covered(
            results[name], sim.causal_idx)
