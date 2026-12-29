"""Predict locus resolvability before running the fine-mappers.

For each (cell_hash, rep), the target is the maximum recovery indicator over
successfully completed methods. Inputs are the 17 diagnostics that vary within
a stress regime. Method names, PIPs and simulation labels are excluded.

Separate chromosome groups train LightGBM, fit the isotonic map and estimate
the label-set quantile. Coverage is empirical because replicates share loci.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression

from concord.audit.evaluate_targets import SEED, WITHIN_REGIME_FEATURES, _LGB_PARAMS
from concord.trust.concord_trust import (CONFORMAL_ALPHAS, _conformal_qhat, _group_three_way_split,
                                 _validate_three_way_split)


def _instance_key(df: pl.DataFrame) -> pl.Expr:
    """The Arm-A/Arm-B instance key ``cell_hash|rep`` used by the target audit."""
    return df["cell_hash"].cast(str) + "|" + df["rep"].cast(str)


def build_resolve_design(df: pl.DataFrame):
    """Collapse the trust table to one row per instance and return ``(X, y, groups, ld_id)``.

    ``resolvable = y.max()`` over the instance's method rows; ``X`` = the 17 within-regime features
    (method-invariant within an instance, so ``.first()`` is exact); ``groups`` = chromosome (for
    chromosome-disjoint CV / calibration splits); ``ld_id`` = the locus (for locus-clustered inference).
    Aggregation mirrors ``audit.evaluate_targets._arm_b_difficulty`` exactly so the OOF discrimination
    reconstructs the audited Arm-B AUROC.
    """
    work = df.with_columns(_instance_key(df).alias("_inst"))
    agg = (work.group_by("_inst")
           .agg([pl.col("y").max().alias("resolvable"),
                 pl.col("chrom").first(), pl.col("ld_id").first(),
                 *[pl.col(f).first() for f in WITHIN_REGIME_FEATURES]])
           .sort("_inst"))
    X = agg.select(WITHIN_REGIME_FEATURES).to_numpy().astype(float)
    y = agg["resolvable"].to_numpy().astype(int)
    groups = agg["chrom"].to_numpy().astype(int)
    ld_id = agg["ld_id"].to_numpy().astype(str)
    assert X.shape[1] == len(WITHIN_REGIME_FEATURES) == 17
    return X, y, groups, ld_id


class ConcordResolve:
    """Calibrate locus resolvability using diagnostic features available before fine-mapping."""

    feature_names = list(WITHIN_REGIME_FEATURES)

    def __init__(self, *, calib_frac: float = 0.25, seed: int = SEED):
        self.calib_frac = calib_frac
        self.seed = seed
        # base learner = the M3.1 audit's LightGBM config (same seed family) so pre-isotonic OOF
        # discrimination is continuous with the audited Arm-B score.
        self.params = {**_LGB_PARAMS, "random_state": seed}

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
        """Simulation-calibrated score for the availability-conditional resolvability target."""
        return self.iso_.predict(self._raw(np.asarray(X, dtype=float)))

    def conformal_sets(self, X, alpha: float):
        """(contains_unresolvable, contains_resolvable) membership of the nominal (1−α) LAC set."""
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
