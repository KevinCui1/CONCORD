"""Score a locus before fine-mapping and estimate recovery for each completed method."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from concord.features_api import compute_features
from concord.recalibration import recalibrate
from concord.models import Estimate, load_resolve, load_trust

CORE_METHODS = ("susie_rss", "susie_inf", "rsparsepro")


def _method_module(name: str):
    if name == "susie_rss":
        from concord.methods import susie_rss as m
    elif name == "susie_inf":
        from concord.methods import susie_inf as m
    elif name == "rsparsepro":
        from concord.methods import rsparsepro as m
    else:
        raise ValueError(f"unknown method {name!r}; supported: {CORE_METHODS}")
    return m


@dataclass
class MethodRun:
    """One fine-mapper's output on the locus, plus its ``concord-trust`` estimate."""

    method: str
    ok: bool
    top_pip: float
    top_idx: int
    n_credible_sets: int
    cs_size_sum: int
    converged: bool
    trust: Estimate | None = None
    error: str | None = None

    @property
    def two_cell(self) -> float | None:
        """Recovery estimate from the method and its exact maximum PIP alone."""
        return recalibrate(self.method, self.top_pip) if self.ok else None


@dataclass
class RunResult:
    """Result of :func:`run` on one locus: per-method trust + per-locus resolvability."""

    locus: object
    features: dict
    resolvability: Estimate
    methods: dict[str, MethodRun] = field(default_factory=dict)

    def trust_score(self, method: str) -> Estimate:
        """The ``concord-trust`` estimate for ``method`` (raises if the method was not run/failed)."""
        if method not in self.methods:
            raise KeyError(f"method {method!r} was not run; have {sorted(self.methods)}")
        mr = self.methods[method]
        if mr.trust is None:
            raise ValueError(f"method {method!r} did not produce a usable top-PIP ({mr.error})")
        return mr.trust

    @property
    def calibrated_pips(self) -> dict[str, float]:
        """Per-method calibrated top-PIP trust score (point estimate)."""
        return {m: r.trust.value for m, r in self.methods.items() if r.trust is not None}

    def plot(self, path: str) -> str:
        """Write the diagnostic locus report PNG (see :mod:`concord.plotting`)."""
        from concord.plotting import plot_result
        return plot_result(self, path)

    def __repr__(self) -> str:
        ts = ", ".join(f"{m}={r.trust.value:.2f}" for m, r in self.methods.items() if r.trust)
        return f"RunResult(resolvability={self.resolvability.value:.2f}, trust[{ts}])"


def resolve_locus(locus, *, alpha: float = 0.20, features: dict | None = None,
                  resolve_head=None) -> Estimate:
    """Pre-run, method-agnostic ``concord-resolve`` resolvability for a locus (no fine-mapper run)."""
    feats = features if features is not None else compute_features(locus)
    head = resolve_head if resolve_head is not None else load_resolve()
    return head.score(feats, alpha=alpha)


def run(locus, methods=CORE_METHODS, *, alpha: float = 0.20) -> RunResult:
    """Run the Stage-1 core fine-mappers + both heads on a locus and return a :class:`RunResult`.

    Loads the shipped ``concord-trust`` / ``concord-resolve`` heads, computes the diagnostic features
    once, scores resolvability (pre-run), then per method runs the fine-mapper and scores its top-PIP
    variant's trust. A method that errors is recorded with ``ok=False`` and no trust estimate, rather
    than aborting the locus (mirrors the M5 real-data runner's per-method error handling).
    """
    methods = list(methods)
    feats = compute_features(locus)
    resolve_head = load_resolve()
    trust_head = load_trust()
    resolvability = resolve_head.score(feats, alpha=alpha)

    z, R, n, maf = locus.z, locus.R, float(locus.n), locus.maf
    runs: dict[str, MethodRun] = {}
    for name in methods:
        mod = _method_module(name)
        try:
            res = mod.run(z, R, n, maf=maf)
            if res.status != "ok":
                raise ValueError(f"method status: {res.status}")
            pip = np.asarray(res.pip, dtype=float)
            top = int(np.argmax(pip))
            cs_sz = int(sum(int(cs.indices.size) for cs in res.credible_sets))
            est = trust_head.score(feats, name, float(pip[top]), alpha=alpha)
            runs[name] = MethodRun(method=name, ok=True, top_pip=float(pip[top]), top_idx=top,
                                   n_credible_sets=len(res.credible_sets), cs_size_sum=cs_sz,
                                   converged=bool(res.converged), trust=est)
        except Exception as exc:                          # one method failing must not sink the locus
            runs[name] = MethodRun(method=name, ok=False, top_pip=float("nan"), top_idx=-1,
                                   n_credible_sets=0, cs_size_sum=0, converged=False,
                                   error=str(exc)[:200])
    return RunResult(locus=locus, features=feats, resolvability=resolvability, methods=runs)


__all__ = ["run", "resolve_locus", "RunResult", "MethodRun", "CORE_METHODS"]
