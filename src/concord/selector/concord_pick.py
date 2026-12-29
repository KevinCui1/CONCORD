"""Fit the diagnostic-based method selector evaluated in the negative selection experiment."""

from __future__ import annotations

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from concord.features.allowlist import model_features
from concord.selector.baselines import SelectorPolicy

ABSTAIN = "abstain"
SEED = 20260604


class LightGBMPolicy(SelectorPolicy):
    """Multiclass LightGBM selector (column-aligned to ``classes_``)."""

    def __init__(self, classes, feature_names, *, n_estimators=300, num_leaves=15,
                 learning_rate=0.03, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                 random_state=SEED):
        super().__init__(classes, feature_names)
        self.params = dict(
            objective="multiclass", num_class=len(classes), n_estimators=n_estimators,
            num_leaves=num_leaves, learning_rate=learning_rate, min_child_samples=min_child_samples,
            subsample=subsample, subsample_freq=1, colsample_bytree=colsample_bytree,
            random_state=random_state, n_jobs=1, verbosity=-1, deterministic=True,
            force_row_wise=True)

    def fit(self, X, y):
        self.model_ = LGBMClassifier(**self.params)
        self.model_.fit(np.asarray(X), np.asarray(y))
        return self

    def predict_proba(self, X):
        proba = self.model_.predict_proba(np.asarray(X))
        P = np.zeros((np.asarray(X).shape[0], len(self.classes_)))
        for j, c in enumerate(self.model_.classes_):
            P[:, self._cidx[str(c)]] = proba[:, j]
        return P


def load_dataset(features_path, labels_path):
    """Join features ⨝ labels on cell_hash; return (df, X, y, classes, feature_names, meta_dict)."""
    feats = pl.read_parquet(features_path)
    labs = pl.read_parquet(labels_path)
    lab_cols = ["cell_hash", "label", "label_cov", "label_fdp", "pareto_front",
                "primary_in_pareto", "n_reps_ok"]
    df = feats.join(labs.select(lab_cols), on="cell_hash", how="inner")
    feature_names = [f for f in model_features() if f in df.columns]
    X = df.select(feature_names).to_numpy().astype(float)
    y = df["label"].to_numpy().astype(str)
    classes = sorted(set(y.tolist()) | {ABSTAIN})
    meta = {
        "ld_id": df["ld_id"].to_numpy().astype(str),
        "chrom": df["chrom"].to_numpy().astype(int),
        "ld_tier": df["ld_tier"].to_numpy().astype(str),
        "tau2_factor": df["tau2_factor"].to_numpy().astype(float),
        "label_cov": df["label_cov"].to_numpy().astype(str),
        "label_fdp": df["label_fdp"].to_numpy().astype(str),
        "pareto_front": df["pareto_front"].to_numpy().astype(str),
        "primary_in_pareto": df["primary_in_pareto"].to_numpy().astype(bool),
    }
    return df, X, y, classes, feature_names, meta


def make_folds(groups: np.ndarray, n_splits: int = 5):
    """Chromosome-disjoint folds: every locus of a chromosome stays in one fold (no chrom leak)."""
    n_groups = len(np.unique(groups))
    k = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=k)
    dummy = np.zeros(len(groups))
    return list(gkf.split(dummy, dummy, groups=groups))


def run_oof(policies: dict, X, y, classes, feature_names, group_for_cv, *, n_splits=5):
    """Pooled out-of-fold ``predict_proba`` for each policy under chromosome-disjoint grouped CV.

    Returns ``{policy_name: (n, n_classes) OOF proba}``. Each policy is re-instantiated per fold via
    its class + constructor args captured in ``policies`` (passed as zero-arg factories).
    """
    folds = make_folds(np.asarray(group_for_cv), n_splits=n_splits)
    n, C = len(y), len(classes)
    oof = {name: np.full((n, C), np.nan) for name in policies}
    for tr, te in folds:
        for name, factory in policies.items():
            pol = factory()
            pol.fit(X[tr], y[tr])
            oof[name][te] = pol.predict_proba(X[te])
    return oof, folds


def permute_within_cells(y, ld_tier, tau2_factor, *, seed=SEED):
    """Shuffle labels within each stress cell for the permutation control."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).copy()
    key = np.array([f"{t}|{f:g}" for t, f in zip(ld_tier, tau2_factor)])
    for cell in np.unique(key):
        idx = np.flatnonzero(key == cell)
        y[idx] = y[idx][rng.permutation(idx.size)]
    return y


def default_policies(classes, feature_names):
    """Factories for concord-pick + the 7 baselines (zero-arg so ``run_oof`` re-instantiates per fold)."""
    from concord.selector.baselines import build_baselines
    facts = {"concord_pick": lambda: LightGBMPolicy(classes, feature_names)}
    base = build_baselines(classes, feature_names)
    for name, proto in base.items():
        facts[name] = (lambda p=proto: _clone(p))
    return facts


def _clone(policy):
    """Fresh, unfitted copy of a baseline policy (re-run its constructor with stored attrs)."""
    cls = type(policy)
    if cls.__name__ == "ScalarRulePolicy":
        return cls(policy.classes_, policy.feature_names, policy.feature)
    if cls.__name__ == "CompositeRulePolicy":
        return cls(policy.classes_, policy.feature_names, policy.features)
    if cls.__name__ == "ShallowTreePolicy":
        return cls(policy.classes_, policy.feature_names, policy.max_depth, policy.random_state)
    return cls(policy.classes_, policy.feature_names)
