"""Estimate whether a completed method run recovered the planted variant.

LightGBM uses the diagnostic allowlist, the method's own maximum PIP and
method indicators. The fit, isotonic calibration and label-set calibration
each use a separate group of chromosomes.

The nonconformity score for label y is 1 - p(y). A prediction set contains
each label whose score falls at or below the calibrated quantile. Repeated
runs share loci, so we report empirical coverage.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression

from concord.features.allowlist import model_features

SEED = 20260617
TOP_PIP_COL = "top_pip"                               # the one permitted method-derived input
CONFORMAL_ALPHAS = (0.20, 0.10, 0.05)                 # nominal 80 / 90 / 95% (the G4 metric is 80%)


def design_columns(feature_names: list[str], methods: list[str]) -> list[str]:
    """Deterministic model-matrix column order: allowlist features, then top_pip, then method one-hot."""
    return list(feature_names) + [TOP_PIP_COL] + [f"method__{m}" for m in sorted(methods)]


def build_design(df: pl.DataFrame, methods: list[str] | None = None):
    """Return (X, y, colnames, method_arr) from the trust table.

    ``X`` = allowlist features ∩ df  +  ``top_pip``  +  one-hot(method). ``methods`` fixes the one-hot
    column set (pass the global method list so folds are column-aligned); defaults to those present.
    """
    feature_names = [f for f in model_features() if f in df.columns]
    methods = sorted(methods) if methods is not None else sorted(df["method"].unique().to_list())
    method_arr = df["method"].to_numpy().astype(str)
    cols = design_columns(feature_names, methods)
    blocks = [df.select(feature_names).to_numpy().astype(float),
              df.select(TOP_PIP_COL).to_numpy().astype(float)]
    onehot = np.column_stack([(method_arr == m).astype(float) for m in sorted(methods)])
    blocks.append(onehot)
    X = np.hstack(blocks)
    y = df["y"].to_numpy().astype(int)
    assert X.shape[1] == len(cols)
    return X, y, cols, method_arr


def _group_calib_split(groups: np.ndarray, calib_frac: float, seed: int):
    """Partition row indices without splitting chromosome groups."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    uniq = uniq[rng.permutation(uniq.size)]
    n_cal = max(1, int(round(calib_frac * uniq.size)))
    cal_groups = set(uniq[:n_cal].tolist())
    is_cal = np.array([g in cal_groups for g in groups])
    return np.flatnonzero(~is_cal), np.flatnonzero(is_cal)


def _group_three_way_split(groups: np.ndarray, calib_frac: float, seed: int):
    """Keep the original training groups and split the remaining groups between isotonic and label-set calibration."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if uniq.size < 3:
        raise ValueError("three-way group split requires at least 3 distinct non-empty groups")
    rng = np.random.default_rng(seed)
    uniq = uniq[rng.permutation(uniq.size)]
    n_cal = max(2, int(round(calib_frac * uniq.size)))
    if n_cal >= uniq.size:
        raise ValueError("calibration fraction leaves no fit group")
    cal_groups = uniq[:n_cal]
    is_cal = np.isin(groups, cal_groups)
    fit = np.flatnonzero(~is_cal)
    n_iso = n_cal // 2                                       # >= 1
    is_iso = is_cal & np.isin(groups, cal_groups[:n_iso])
    cal_iso = np.flatnonzero(is_iso)
    cal_conf = np.flatnonzero(is_cal & ~is_iso)
    return fit, cal_iso, cal_conf


def _validate_three_way_split(n: int, fit, cal_iso, cal_conf, groups=None):
    """Validate non-empty, disjoint split indices and group separation; return int arrays."""
    arrays = tuple(np.asarray(x, dtype=int) for x in (fit, cal_iso, cal_conf))
    names = ("fit", "cal_iso", "cal_conf")
    for name, idx in zip(names, arrays):
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError(f"{name} split must be a non-empty one-dimensional index array")
        if np.any(idx < 0) or np.any(idx >= n) or np.unique(idx).size != idx.size:
            raise ValueError(f"{name} split contains duplicate or out-of-range indices")
    if any(np.intersect1d(arrays[i], arrays[j]).size for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("fit/cal_iso/cal_conf indices must be pairwise disjoint")
    if np.unique(np.concatenate(arrays)).size != n:
        raise ValueError("fit/cal_iso/cal_conf must partition every supplied row exactly once")
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (n,):
            raise ValueError("groups must have one value per row")
        group_sets = [set(groups[idx].tolist()) for idx in arrays]
        if any(not s for s in group_sets):
            raise ValueError("each split must contain at least one distinct group")
        if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("fit/cal_iso/cal_conf must be group-disjoint")
    return arrays


def _conformal_qhat(p_true: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1−α) quantile of the LAC nonconformity scores s = 1 − p̂(true)."""
    s = 1.0 - np.asarray(p_true, dtype=float)
    n = s.size
    if n == 0:
        raise ValueError("conformal calibration requires at least one cal_conf row")
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)   # split-conformal correction
    return float(np.quantile(s, level, method="higher"))


class ConcordTrust:
    """Estimate top-variant recovery with separate chromosome groups for fitting and both calibration stages."""

    def __init__(self, *, calib_frac: float = 0.25, seed: int = SEED,
                 n_estimators: int = 200, num_leaves: int = 15, learning_rate: float = 0.03,
                 min_child_samples: int = 50):
        self.calib_frac = calib_frac
        self.seed = seed
        self.params = dict(objective="binary", n_estimators=n_estimators, num_leaves=num_leaves,
                           learning_rate=learning_rate, min_child_samples=min_child_samples,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, n_jobs=1, verbosity=-1, deterministic=True,
                           force_row_wise=True)

    def _raw(self, X) -> np.ndarray:
        return self.model_.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def fit(self, X, y, groups=None, *, split_indices=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2 or y.shape != (X.shape[0],) or X.shape[0] < 3:
            raise ValueError("X/y must contain at least three aligned rows")
        if not np.all(np.isfinite(X)) or not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("X must be finite and y must be binary")
        if split_indices is not None:
            fit, cal_iso, cal_conf = split_indices
        elif groups is None:                               # random 3-way split (tests/fallback)
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(len(y))
            n_cal = max(2, int(round(self.calib_frac * len(y))))
            if n_cal >= len(y):
                raise ValueError("calibration fraction leaves no fit rows")
            cal, fit = perm[:n_cal], perm[n_cal:]
            n_iso = n_cal // 2
            cal_iso, cal_conf = cal[:n_iso], cal[n_iso:]
        else:
            fit, cal_iso, cal_conf = _group_three_way_split(np.asarray(groups), self.calib_frac, self.seed)
        fit, cal_iso, cal_conf = _validate_three_way_split(
            len(y), fit, cal_iso, cal_conf, groups=groups)
        if np.unique(y[fit]).size < 2:
            raise ValueError("fit split must contain both outcome classes")
        self.model_ = LGBMClassifier(**self.params).fit(X[fit], y[fit])
        # isotonic map fit on cal_iso ONLY
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.iso_.fit(self._raw(X[cal_iso]), y[cal_iso])
        # conformal quantile on the DISJOINT cal_conf, scored through the just-fit isotonic map
        p_conf = self.iso_.predict(self._raw(X[cal_conf]))
        p_true = np.where(y[cal_conf] == 1, p_conf, 1.0 - p_conf)
        self.qhat_ = {a: _conformal_qhat(p_true, a) for a in CONFORMAL_ALPHAS}
        self.split_sizes_ = {"fit": int(fit.size), "cal_iso": int(cal_iso.size),
                             "cal_conf": int(cal_conf.size)}
        self.split_groups_ = ({name: sorted(set(np.asarray(groups)[idx].tolist()))
                               for name, idx in zip(("fit", "cal_iso", "cal_conf"),
                                                    (fit, cal_iso, cal_conf))}
                              if groups is not None else None)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Simulation-calibrated top-PIP recovery score."""
        return self.iso_.predict(self._raw(np.asarray(X, dtype=float)))

    def conformal_sets(self, X, alpha: float):
        """(contains0, contains1) boolean membership of the nominal (1−α) LAC prediction set."""
        p = self.predict_proba(X)
        q = self.qhat_[alpha]
        contains1 = p >= (1.0 - q)
        contains0 = (1.0 - p) >= (1.0 - q)
        return contains0, contains1

    def conformal_covered(self, X, y, alpha: float) -> np.ndarray:
        """Boolean: does the nominal (1−α) prediction set contain the realized outcome ``y``."""
        contains0, contains1 = self.conformal_sets(X, alpha)
        y = np.asarray(y, dtype=int)
        return np.where(y == 1, contains1, contains0)
