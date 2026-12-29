"""Reference policies for comparing method selection within chromosome-disjoint folds."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ABSTAIN = "abstain"
_EPS = 1e-9


class SelectorPolicy:
    """Common interface: ``fit(X, y) -> self``; ``predict_proba(X) -> (n, n_classes)`` in
    ``classes_`` order; ``predict(X) -> labels``. ``X`` is a 2-D float array in ``feature_names``
    order; ``classes_`` is fixed at construction so every policy's score matrix is column-aligned."""

    def __init__(self, classes: list[str], feature_names: list[str]):
        self.classes_ = list(classes)
        self.feature_names = list(feature_names)
        self._cidx = {c: i for i, c in enumerate(self.classes_)}

    def _col(self, X, name):
        return np.asarray(X)[:, self.feature_names.index(name)]

    def _most_frequent(self, y, *, exclude_abstain=False):
        vals, cnts = np.unique([t for t in y if not (exclude_abstain and t == ABSTAIN)] or list(y),
                               return_counts=True)
        return str(vals[int(np.argmax(cnts))])

    def predict(self, X):
        P = self.predict_proba(X)
        return np.array([self.classes_[i] for i in P.argmax(axis=1)])


class ConstantBestPolicy(SelectorPolicy):
    """Baseline (7): always recommend the train-fold's single most-frequent label."""

    def fit(self, X, y):
        self.best_ = self._most_frequent(y)
        return self

    def predict_proba(self, X):
        n = np.asarray(X).shape[0]
        P = np.zeros((n, len(self.classes_)))
        P[:, self._cidx[self.best_]] = 1.0
        return P


class ShallowTreePolicy(SelectorPolicy):
    """Baselines (6): depth-≤4 interpretable decision tree on the feature matrix (also the sanity model)."""

    def __init__(self, classes, feature_names, max_depth=4, random_state=20260604):
        super().__init__(classes, feature_names)
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.tree_ = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)
        self.tree_.fit(np.asarray(X), np.asarray(y))
        return self

    def predict_proba(self, X):
        proba = self.tree_.predict_proba(np.asarray(X))
        # map the tree's own class order onto the fixed classes_ order
        P = np.zeros((np.asarray(X).shape[0], len(self.classes_)))
        for j, c in enumerate(self.tree_.classes_):
            P[:, self._cidx[str(c)]] = proba[:, j]
        return P


class _CDFOrienter:
    """Empirical-CDF transform of a scalar fit on TRAIN, oriented so higher ⇒ more 'suspicious'.

    Orientation is learned from TRAIN by the sign of corr(value, y==abstain): if suspiciousness rises
    with the value, keep it; else flip. ``transform`` returns the train-empirical CDF in [0,1].
    """

    def fit(self, v, y):
        v = np.asarray(v, float)
        is_abs = (np.asarray(y) == ABSTAIN).astype(float)
        if np.std(v) > _EPS and np.std(is_abs) > _EPS:
            self.sign_ = 1.0 if np.corrcoef(v, is_abs)[0, 1] >= 0 else -1.0
        else:
            self.sign_ = 1.0
        self.sorted_ = np.sort(self.sign_ * v)
        return self

    def transform(self, v):
        x = self.sign_ * np.asarray(v, float)
        if self.sorted_.size == 0:
            return np.full(x.shape, 0.5)
        ranks = np.searchsorted(self.sorted_, x, side="right")
        return ranks / float(self.sorted_.size)


class ScalarRulePolicy(SelectorPolicy):
    """Baselines (1)-(4): one diagnostic as a suspiciousness rule + fixed fallback method m*."""

    def __init__(self, classes, feature_names, feature):
        super().__init__(classes, feature_names)
        self.feature = feature

    def fit(self, X, y):
        v = self._col(X, self.feature)
        self.orient_ = _CDFOrienter().fit(v, y)
        self.mstar_ = self._most_frequent(y, exclude_abstain=True)
        return self

    def _suspiciousness(self, X):
        return self.orient_.transform(self._col(X, self.feature))

    def predict_proba(self, X):
        susp = self._suspiciousness(X)
        P = np.zeros((np.asarray(X).shape[0], len(self.classes_)))
        if ABSTAIN in self._cidx:
            P[:, self._cidx[ABSTAIN]] = susp
        P[:, self._cidx[self.mstar_]] = np.maximum(P[:, self._cidx[self.mstar_]], 1.0 - susp)
        rs = P.sum(axis=1, keepdims=True)
        return np.divide(P, rs, out=np.full_like(P, 1.0 / P.shape[1]), where=rs > _EPS)


class CompositeRulePolicy(ScalarRulePolicy):
    """Baseline (5): FinnGen good_cs-style composite of several pre-fine-mapping quality diagnostics."""

    def __init__(self, classes, feature_names, features):
        SelectorPolicy.__init__(self, classes, feature_names)
        self.features = list(features)

    def fit(self, X, y):
        X = np.asarray(X)
        cols = [self._col(X, f) for f in self.features]
        self._mu = [float(np.mean(c)) for c in cols]
        self._sd = [float(np.std(c) or 1.0) for c in cols]
        comp = self._composite(X)
        self.orient_ = _CDFOrienter().fit(comp, y)
        self.mstar_ = self._most_frequent(y, exclude_abstain=True)
        return self

    def _composite(self, X):
        X = np.asarray(X)
        z = [ (self._col(X, f) - self._mu[i]) / self._sd[i] for i, f in enumerate(self.features) ]
        return np.mean(np.vstack(z), axis=0)

    def _suspiciousness(self, X):
        return self.orient_.transform(self._composite(X))


# Default scalar features (must all be in the allowlist).
LEADZ_FEAT = "lead_z"
ZGAP_FEAT = "z_gap"
LDCOND_FEAT = "ld_condition_number"
DENTIST_FEAT = "frac_dentist_outliers"
GOOD_CS_FEATS = ("lead_neglog10p", "frac_dentist_outliers", "ld_purity_mean_top50")


def build_baselines(classes: list[str], feature_names: list[str]) -> dict[str, SelectorPolicy]:
    """Construct the seven  baselines as column-aligned ``SelectorPolicy`` objects."""
    return {
        "lead_z_rule": ScalarRulePolicy(classes, feature_names, LEADZ_FEAT),
        "z_gap_rule": ScalarRulePolicy(classes, feature_names, ZGAP_FEAT),
        "ld_condition_rule": ScalarRulePolicy(classes, feature_names, LDCOND_FEAT),
        "dentist_slalom_flag": ScalarRulePolicy(classes, feature_names, DENTIST_FEAT),
        "finngen_good_cs": CompositeRulePolicy(classes, feature_names, GOOD_CS_FEATS),
        "shallow_tree_depth4": ShallowTreePolicy(classes, feature_names, max_depth=4),
        "always_best_fixed": ConstantBestPolicy(classes, feature_names),
    }
