"""Estimate resolvability from individual diagnostics, a composite and a shallow tree.

Use the same chromosome-disjoint folds as the learned model. Fit each
isotonic map, its direction and any standardization on the training fold.
The composite combines lead significance with DENTIST diagnostics because
the selector's LD purity features can identify the simulation regime.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from concord.audit.evaluate_targets import SEED, WITHIN_REGIME_FEATURES, _oof_proba
from concord.selector.concord_pick import make_folds

# Single-diagnostic rules. All must be within-regime.
SINGLE_FEATURES = ("lead_z", "lead_neglog10p", "z_gap", "ld_condition_number", "frac_dentist_outliers")
# good_cs-style composite from within-regime analogues (lead significance + DENTIST LD cleanliness).
COMPOSITE_FEATURES = ("lead_neglog10p", "frac_dentist_outliers", "r_dentist_s_max")

for _f in SINGLE_FEATURES + COMPOSITE_FEATURES:
    assert _f in WITHIN_REGIME_FEATURES, f"baseline feature {_f!r} is not within-regime"


def _oof_isotonic(score_1d, y, groups, *, n_splits, seed=SEED) -> np.ndarray:
    """Fit isotonic regression and choose its direction within each training fold."""
    score_1d = np.asarray(score_1d, float)
    y = np.asarray(y, int)
    folds = make_folds(np.asarray(groups), n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        iso = IsotonicRegression(increasing="auto", out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(score_1d[tr], y[tr])
        oof[te] = iso.predict(score_1d[te])
    return oof


def _composite_score(X, feature_names, features, train_idx, eval_idx):
    """Mean of TRAIN-standardized columns (train stats only) evaluated on ``eval_idx`` rows."""
    cols = [feature_names.index(f) for f in features]
    parts = []
    for c in cols:
        mu = float(np.mean(X[train_idx, c]))
        sd = float(np.std(X[train_idx, c]) or 1.0)
        parts.append((X[eval_idx, c] - mu) / sd)
    return np.mean(np.vstack(parts), axis=0)


def _oof_composite(X, feature_names, features, y, groups, *, n_splits, seed=SEED) -> np.ndarray:
    """Pooled OOF isotonic on a TRAIN-standardized mean composite (all fitting uses TRAIN only)."""
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    folds = make_folds(np.asarray(groups), n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        comp_tr = _composite_score(X, feature_names, features, tr, tr)
        comp_te = _composite_score(X, feature_names, features, tr, te)
        iso = IsotonicRegression(increasing="auto", out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(comp_tr, y[tr])
        oof[te] = iso.predict(comp_te)
    return oof


def build_resolve_baselines(X, feature_names, y, groups, *, n_splits=5, seed=SEED) -> dict:
    """OOF score (calibrated prob) for every heuristic baseline, keyed by name. Same folds as the head.

    Returns ``{name: oof_prob}`` for the single-diagnostic rules, the good_cs-style composite, and the
    depth-4 single tree on the full 17 features.
    """
    feature_names = list(feature_names)
    out = {}
    for f in SINGLE_FEATURES:
        col = X[:, feature_names.index(f)]
        out[f"single::{f}"] = _oof_isotonic(col, y, groups, n_splits=n_splits, seed=seed)
    out["composite::good_cs_style"] = _oof_composite(
        X, feature_names, COMPOSITE_FEATURES, y, groups, n_splits=n_splits, seed=seed)
    out["tree::depth4"] = _oof_proba(np.asarray(X, float), np.asarray(y, int), np.asarray(groups),
                                     n_splits=n_splits, seed=seed, max_depth=4)
    return out


def single_feature_names() -> list[str]:
    """The names (as they appear in the baseline dict) of the single-diagnostic rules."""
    return [f"single::{f}" for f in SINGLE_FEATURES]
