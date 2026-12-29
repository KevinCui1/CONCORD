"""Load the shipped, pre-trained ``concord-trust`` and ``concord-resolve`` heads.

The artifacts under ``src/concord/artifacts/`` are produced by :mod:`concord.train_artifacts` (fit once on
the versioned simulation trust table). Each is a joblib bundle carrying the fitted estimator plus the
exact feature/column ordering it expects, so scoring a new locus reconstructs the training design
matrix deterministically.
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from concord.trust.concord_trust import CONFORMAL_ALPHAS, design_columns


@contextmanager
def _quiet_sklearn():
    """Silence the cosmetic 'X does not have valid feature names' UserWarning on numpy predict."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*does not have valid feature names.*",
                                category=UserWarning)
        yield

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
TRUST_ARTIFACT = ARTIFACT_DIR / "concord_trust.joblib"
RESOLVE_ARTIFACT = ARTIFACT_DIR / "concord_resolve.joblib"
MANIFEST = ARTIFACT_DIR / "model_manifest.json"

_DEFAULT_ALPHA = 0.20                                    # nominal 80% LAC label set (the G4 metric)


@dataclass
class Estimate:
    """A calibrated point estimate with its empirical LAC label set at one nominal level."""

    value: float                                         # calibrated probability in [0, 1]
    alpha: float                                         # band is nominal (1 - alpha)
    contains_zero: bool                                  # set includes the negative class
    contains_one: bool                                   # set includes the positive class

    @property
    def level(self) -> float:
        return 1.0 - self.alpha

    @property
    def band(self) -> str:
        """Human label distinguishing singleton, ambiguous-both, and empty prediction sets."""
        if self.contains_one and not self.contains_zero:
            return "confident-yes"
        if self.contains_zero and not self.contains_one:
            return "confident-no"
        if self.contains_zero and self.contains_one:
            return "ambiguous"                           # honest both-class abstention
        return "empty-set"                               # empirical coverage miss / degenerate set

    def __repr__(self) -> str:
        return f"Estimate({self.value:.3f}, {int(self.level * 100)}%-set={self.band})"


class LoadedTrust:
    """Pre-trained ``concord-trust`` head + the design-column contract it was fit with."""

    def __init__(self, model, feature_names: list[str], methods: list[str]):
        self.model = model
        self.feature_names = list(feature_names)
        self.methods = sorted(methods)
        self.columns = design_columns(self.feature_names, self.methods)

    def _row(self, feats: dict, method: str, top_pip: float) -> np.ndarray:
        if method not in self.methods:
            raise ValueError(f"unknown method {method!r}; trained on {self.methods}")
        vals = [float(feats[name]) for name in self.feature_names]
        vals.append(float(top_pip))
        vals.extend(1.0 if method == m else 0.0 for m in self.methods)
        return np.asarray(vals, dtype=float).reshape(1, -1)

    def score(self, feats: dict, method: str, top_pip: float, *, alpha: float = _DEFAULT_ALPHA) -> Estimate:
        """Simulation-calibrated top-PIP recovery score and requested-level label set."""
        X = self._row(feats, method, top_pip)
        with _quiet_sklearn():
            p = float(self.model.predict_proba(X)[0])
            c0, c1 = self.model.conformal_sets(X, alpha)
        return Estimate(p, alpha, bool(c0[0]), bool(c1[0]))


class LoadedResolve:
    """Pre-trained ``concord-resolve`` head + its 17 within-regime feature contract."""

    def __init__(self, model, feature_names: list[str]):
        self.model = model
        self.feature_names = list(feature_names)

    def _row(self, feats: dict) -> np.ndarray:
        return np.asarray([float(feats[name]) for name in self.feature_names], dtype=float).reshape(1, -1)

    def score(self, feats: dict, *, alpha: float = _DEFAULT_ALPHA) -> Estimate:
        """Simulation-calibrated resolvability score and requested-level label set."""
        X = self._row(feats)
        with _quiet_sklearn():
            p = float(self.model.predict_proba(X)[0])
            c0, c1 = self.model.conformal_sets(X, alpha)
        return Estimate(p, alpha, bool(c0[0]), bool(c1[0]))


def _require(path: Path):
    """Check the installed bytes against the release manifest before loading."""
    expected = json.loads(MANIFEST.read_text())["artifact_sha256"][path.name]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"model checksum mismatch: {path.name}")
    return joblib.load(io.BytesIO(data))


def load_trust() -> LoadedTrust:
    """Load the shipped ``concord-trust`` head."""
    b = _require(TRUST_ARTIFACT)
    return LoadedTrust(b["model"], b["feature_names"], b["methods"])


def load_resolve() -> LoadedResolve:
    """Load the shipped ``concord-resolve`` head."""
    b = _require(RESOLVE_ARTIFACT)
    return LoadedResolve(b["model"], b["feature_names"])


__all__ = ["Estimate", "LoadedTrust", "LoadedResolve", "load_trust", "load_resolve",
           "CONFORMAL_ALPHAS", "ARTIFACT_DIR", "MANIFEST"]
