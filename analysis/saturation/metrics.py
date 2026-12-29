"""Metrics and chromosome-disjoint cross-fitting for the saturation analysis."""

from __future__ import annotations


import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from concord.trust.concord_trust import ConcordTrust
from concord.models import _quiet_sklearn

N_BINS = 10
N_SPLITS = 5
TRUST_SEED = 20260617


def auroc(score, y) -> float | None:
    """Tie-aware AUROC. ``None`` when the stratum is single-class (AUROC undefined)."""
    y = np.asarray(y, int)
    if np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, np.asarray(score, float)))


def ece(prob, y, n_bins: int = N_BINS) -> float:
    """Expected calibration error: sum_b (n_b/N) * |mean(y|b) - mean(p|b)|, equal-width [0,1] bins.

    Bin membership uses half-open [lo, hi) intervals with the last bin closed at 1.0, so p == 1.0
    lands in the top bin. Empty bins contribute nothing.
    """
    prob = np.asarray(prob, float)
    y = np.asarray(y, int)
    n = y.size
    idx = np.clip((prob * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        c = int(m.sum())
        if c:
            total += c / n * abs(float(y[m].mean()) - float(prob[m].mean()))
    return float(total)


def brier(prob, y) -> float:
    return float(np.mean((np.asarray(prob, float) - np.asarray(y, int)) ** 2))


def chromosome_folds(chrom: np.ndarray, n_splits: int = N_SPLITS):
    """Deterministic chromosome-disjoint folds. Every row of a chromosome lands in exactly one fold."""
    chrom = np.asarray(chrom)
    k = min(n_splits, np.unique(chrom).size)
    dummy = np.zeros(chrom.size)
    folds = list(GroupKFold(n_splits=k).split(dummy, dummy, groups=chrom))
    for tr, te in folds:  # hard assertion: no chromosome leaks
        if set(chrom[tr].tolist()) & set(chrom[te].tolist()):
            raise AssertionError("fold train/test share a chromosome")
    return folds


def oof_trust(X, y, chrom, folds, seed: int = TRUST_SEED) -> np.ndarray:
    """Pooled out-of-fold calibrated trust probability (procedure-level, refit each fold)."""
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        model = ConcordTrust(seed=seed).fit(X[tr], y[tr], groups=np.asarray(chrom)[tr])
        with _quiet_sklearn():
            oof[te] = model.predict_proba(X[te])
    if np.isnan(oof).any():
        raise AssertionError("out-of-fold trust vector has unscored rows")
    return oof


def oof_isotonic_per_method(pip, y, method, folds, fit_mask=None) -> np.ndarray:
    """Pooled OOF per-method isotonic regression of ``y`` on ``pip``.

    ``fit_mask`` optionally restricts the *training* rows used to fit each map (used for the
    ``cal_iso``-budget variant). Held-out rows are always the full test fold.
    """
    pip, y = np.asarray(pip, float), np.asarray(y, int)
    method = np.asarray(method, str)
    fit_mask = np.ones(pip.size, bool) if fit_mask is None else np.asarray(fit_mask, bool)
    oof = np.full(pip.size, np.nan)
    for tr, te in folds:
        for m in np.unique(method):
            tr_m = tr[(method[tr] == m) & fit_mask[tr]]
            te_m = te[method[te] == m]
            if te_m.size == 0:
                continue
            if tr_m.size == 0 or np.unique(y[tr_m]).size < 2:
                oof[te_m] = float(y[tr].mean()) if tr.size else float(y.mean())
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(pip[tr_m], y[tr_m])
            oof[te_m] = iso.predict(pip[te_m])
    if np.isnan(oof).any():
        raise AssertionError("out-of-fold isotonic vector has unscored rows")
    return oof
