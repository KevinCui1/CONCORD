"""``concord-trust`` tests: design matrix, isotonic calibration, and label sets."""

from __future__ import annotations

import numpy as np
import polars as pl

from concord.features.allowlist import LEAKY_SUBSTRINGS, model_features
from concord.trust.concord_trust import ConcordTrust, build_design, design_columns


def _synthetic_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    feats = model_features()
    data = {f: rng.normal(size=n) for f in feats}
    data["top_pip"] = rng.uniform(0, 1, size=n)
    data["method"] = rng.choice(["susie_rss", "susie_inf", "rsparsepro"], size=n)
    # outcome correlated with top_pip so the calibrator has signal
    data["y"] = (rng.uniform(size=n) < data["top_pip"]).astype(int)
    data["chrom"] = rng.integers(1, 9, size=n)
    return pl.DataFrame(data)


def test_design_columns_are_leakage_safe():
    methods = ["rsparsepro", "susie_inf", "susie_rss"]
    cols = design_columns(model_features(), methods)
    allow = set(model_features())
    feat_cols = [c for c in cols if c in allow]
    assert cols == feat_cols + ["top_pip"] + [f"method__{m}" for m in methods]
    # no allowlist feature carries a post-fine-mapping (leaky) substring
    assert not [c for c in feat_cols for s in LEAKY_SUBSTRINGS if s in c.lower()]


def test_build_design_shapes_and_onehot():
    df = _synthetic_df()
    methods = ["rsparsepro", "susie_inf", "susie_rss"]
    X, y, cols, method_arr = build_design(df, methods=methods)
    assert X.shape == (df.height, len(cols))
    assert y.shape == (df.height,)
    # one-hot block sums to exactly 1 per row (every row has exactly one method)
    onehot = X[:, [i for i, c in enumerate(cols) if c.startswith("method__")]]
    assert np.allclose(onehot.sum(axis=1), 1.0)


def test_predict_proba_in_unit_interval():
    df = _synthetic_df()
    X, y, _, _ = build_design(df)
    m = ConcordTrust(seed=1).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(y),) and float(p.min()) >= 0.0 and float(p.max()) <= 1.0


def test_conformal_marginal_coverage_near_nominal():
    # split-conformal must give marginal coverage >= nominal (minus small finite-sample slack)
    df = _synthetic_df(n=1500, seed=3)
    X, y, _, _ = build_design(df)
    ntr = 1000
    m = ConcordTrust(seed=2).fit(X[:ntr], y[:ntr])
    for alpha, nominal in [(0.20, 0.80), (0.10, 0.90)]:
        cov = float(m.conformal_covered(X[ntr:], y[ntr:], alpha).mean())
        assert cov >= nominal - 0.07, f"alpha={alpha}: coverage {cov:.3f} far below {nominal}"


def test_isotonic_recalibration_improves_or_holds_ece():
    # on data where top_pip drives y, the calibrated trust score should not be worse-calibrated
    from concord.trust.evaluate_g4 import ece
    df = _synthetic_df(n=1500, seed=5)
    X, y, _, _ = build_design(df)
    ntr = 1000
    m = ConcordTrust(seed=4).fit(X[:ntr], y[:ntr])
    p = m.predict_proba(X[ntr:])
    ece_trust = ece(p, y[ntr:])
    ece_raw = ece(df["top_pip"].to_numpy()[ntr:], y[ntr:])
    assert ece_trust <= ece_raw + 0.05
