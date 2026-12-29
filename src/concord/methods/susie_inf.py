"""Run SuSiE-inf with summary statistics and a reference correlation matrix."""

from __future__ import annotations

import time

import numpy as np

from concord.methods._vendor import susieinf as _susieinf
from concord.methods.base import (
    STATUS_NON_CONVERGED,
    STATUS_OK,
    CredibleSet,
    FineMapResult,
    min_abs_corr,
)

METHOD = "susie_inf"

# Native defaults from the FinucaneLab implementation / SuSiE convention.
_DEFAULT_L = 10              # number of modeled single effects (susieR/SuSiE-inf convention)
_DEFAULT_MEANSQ = 1.0        # ||y||^2 / n for a standardized phenotype
_GATE_COVERAGE = 0.95        # the G1b-relevant credible-set coverage
_NATIVE_PURITY = 0.5         # SuSiE-inf cred() default purity (min |r|) threshold


def run(
    z: np.ndarray,
    R: np.ndarray,
    n: float,
    *,
    maf: np.ndarray | None = None,
    L: int = _DEFAULT_L,
    meansq: float = _DEFAULT_MEANSQ,
    coverage: float = _GATE_COVERAGE,
    purity: float = _NATIVE_PURITY,
    **opts,
) -> FineMapResult:
    """Run SuSiE-inf on one locus and return a uniform :class:`FineMapResult`.

    ``maf`` is accepted for interface uniformity (SuSiE-inf does not use it).
    Extra ``opts`` are forwarded to the underlying ``susieinf.susie`` call.
    """
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    p = z.shape[0]

    t0 = time.perf_counter()
    out = _susieinf.susie(
        z=z,
        meansq=meansq,
        n=float(n),
        L=int(L),
        LD=R,
        verbose=False,
        **opts,
    )
    runtime_s = time.perf_counter() - t0

    pip_matrix = np.asarray(out["PIP"], dtype=float)   # p x L, per single effect
    # Per-variant PIP = 1 - prod_l (1 - PIP[:, l]).
    pip = 1.0 - np.prod(1.0 - pip_matrix, axis=1)
    pip = np.clip(pip, 0.0, 1.0)

    converged = bool(out.get("converged", True))

    # Native 95% credible sets, purity-filtered by the implementation's own cred.
    cred_sets = _susieinf.cred(
        pip_matrix, coverage=coverage, purity=purity, LD=R, n=float(n)
    )
    credible_sets: list[CredibleSet] = []
    for members in cred_sets:
        idx = np.sort(np.asarray(members, dtype=int))
        purity_val = min_abs_corr(R, idx)
        # cred samples up to 100 members, so check the threshold on the full set.
        credible_sets.append(
            CredibleSet(
                indices=idx,
                coverage_level=coverage,
                purity_min_abs_corr=purity_val,
                passes_native_threshold=bool(purity_val >= float(purity) - 1e-6),
            )
        )

    result = FineMapResult(
        method=METHOD,
        pip=pip,
        credible_sets=credible_sets,
        converged=converged,
        status=STATUS_OK if converged else STATUS_NON_CONVERGED,
        runtime_s=runtime_s,
        extra={
            "tausq": float(out.get("tausq", float("nan"))),
            "sigmasq": float(out.get("sigmasq", float("nan"))),
            "L": int(L),
            "meansq": float(meansq),
        },
    )
    result.validate(p)
    return result
