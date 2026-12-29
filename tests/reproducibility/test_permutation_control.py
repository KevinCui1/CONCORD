"""Permutation negative-control under within-cell label shuffling."""

from __future__ import annotations

import numpy as np

from concord.features.allowlist import model_features
from concord.selector.concord_pick import (
    LightGBMPolicy, permute_within_cells, run_oof,
)
from concord.selector.evaluate_g3 import macro_ovr_auroc

CLASSES = ["abstain", "rsparsepro", "susie_inf", "susie_rss"]


def _synth(n_chrom=8, per_chrom=60, seed=0):
    rng = np.random.default_rng(seed)
    feats = model_features()
    n = n_chrom * per_chrom
    X = rng.standard_normal((n, len(feats)))
    chrom = np.repeat(np.arange(1, n_chrom + 1), per_chrom)
    # informative columns
    j_dent = feats.index("r_dentist_s_max")
    j_lead = feats.index("lead_z")
    dent = rng.uniform(0, 6, n); lead = rng.uniform(2, 10, n)
    X[:, j_dent] = dent; X[:, j_lead] = lead
    # learnable label rule: high DENTIST ⇒ abstain; else lead splits the methods
    y = np.where(dent > 4.0, "abstain",
         np.where(lead > 7.0, "susie_inf",
          np.where(lead > 5.0, "susie_rss", "rsparsepro")))
    # add label noise so AUROC is < 1 but > 0.5
    flip = rng.random(n) < 0.1
    y[flip] = rng.choice(CLASSES, flip.sum())
    ld_tier = rng.choice(["in_sample", "1000g_eur", "1000g_mixed"], n)
    tau2 = rng.choice([0.0, 0.5, 2.0, 5.0], n)
    return X, y.astype(str), feats, chrom, ld_tier, tau2


def test_real_skill_beats_permuted_and_permuted_collapses():
    X, y, feats, chrom, ld_tier, tau2 = _synth()
    pol = {"concord_pick": lambda: LightGBMPolicy(CLASSES, feats)}

    oof, _ = run_oof(pol, X, y, CLASSES, feats, chrom, n_splits=4)
    real = macro_ovr_auroc(y, oof["concord_pick"], CLASSES)[0]

    y_perm = permute_within_cells(y, ld_tier, tau2, seed=1)
    oof_p, _ = run_oof(pol, X, y_perm, CLASSES, feats, chrom, n_splits=4)
    perm = macro_ovr_auroc(y_perm, oof_p["concord_pick"], CLASSES)[0]

    assert real > 0.65, f"real AUROC unexpectedly low: {real}"
    assert perm <= 0.55, f"permuted AUROC failed to collapse: {perm}"
    assert real - perm > 0.1


def test_permute_within_cells_preserves_per_cell_label_counts():
    X, y, feats, chrom, ld_tier, tau2 = _synth(seed=2)
    yp = permute_within_cells(y, ld_tier, tau2, seed=3)
    key = np.array([f"{t}|{f:g}" for t, f in zip(ld_tier, tau2)])
    for cell in np.unique(key):
        idx = key == cell
        a = dict(zip(*np.unique(y[idx], return_counts=True)))
        b = dict(zip(*np.unique(yp[idx], return_counts=True)))
        assert a == b                              # composition within a cell is preserved
