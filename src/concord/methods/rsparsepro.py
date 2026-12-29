"""Adapt the external RSparsePro backend. Its interface does not expose convergence."""

from __future__ import annotations

import logging
import time

import numpy as np

from concord.methods.base import STATUS_OK, CredibleSet, FineMapResult, min_abs_corr

METHOD = "rsparsepro"


def _backend():
    try:
        import rsparsepro_ld
    except ImportError as exc:
        raise ImportError(
            "RSparsePro is an optional external backend and is not distributed with CONCORD. "
            "Install an authorized copy of RSparsePro_LD so that 'import rsparsepro_ld' works, "
            "then rerun 'concord verify --backends'."
        ) from exc
    return rsparsepro_ld

# Native CLI defaults (rsparsepro_ld.parse_args).
_DEFAULTS = dict(
    K=10,
    maxite=100,
    eps=1e-5,
    ubound=100000,
    cthres=0.95,
    minldthres=0.7,
    maxldthres=0.2,
    eincre=1.5,
    varemax=100.0,
    varemin=1e-3,
)


def run(
    z: np.ndarray,
    R: np.ndarray,
    n: float | None = None,
    *,
    maf: np.ndarray | None = None,
    **opts,
) -> FineMapResult:
    """Run RSparsePro on one locus and return a uniform :class:`FineMapResult`.

    ``n`` and ``maf`` are accepted for interface uniformity; RSparsePro consumes only
    the z-scores and the LD matrix. Extra ``opts`` override the native defaults.
    """
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    p = z.shape[0]

    params = dict(_DEFAULTS)
    params.update({k: v for k, v in opts.items() if k in _DEFAULTS})
    _rspro = _backend()

    # The external module emits progress via the logging module; keep it quiet
    # without mutating the vendored source.
    _logger = logging.getLogger()
    _prev_level = _logger.level
    _logger.setLevel(logging.WARNING)
    try:
        t0 = time.perf_counter()
        eff, eff_gamma, eff_mu, pip, _ztilde = _rspro.adaptive_train(
            z,
            R,
            params["K"],
            params["maxite"],
            params["eps"],
            params["ubound"],
            params["cthres"],
            params["minldthres"],
            params["maxldthres"],
            params["eincre"],
            params["varemax"],
            params["varemin"],
        )
        runtime_s = time.perf_counter() - t0
    finally:
        _logger.setLevel(_prev_level)

    pip = np.clip(np.asarray(pip, dtype=float), 0.0, 1.0)

    # The K=1 fallback can return a group without rechecking minldthres.
    native_threshold = float(params["minldthres"])
    credible_sets: list[CredibleSet] = []
    for _k, members in eff.items():
        idx = np.sort(np.asarray(members, dtype=int))
        purity = min_abs_corr(R, idx)
        credible_sets.append(
            CredibleSet(
                indices=idx,
                coverage_level=params["cthres"],
                purity_min_abs_corr=purity,
                passes_native_threshold=bool(purity >= native_threshold - 1e-6),
            )
        )

    # RSparsePro exposes no convergence flag. A returned result counts as complete.
    result = FineMapResult(
        method=METHOD,
        pip=pip,
        credible_sets=credible_sets,
        converged=True,
        status=STATUS_OK,
        runtime_s=runtime_s,
        extra={
            "n_effect_groups": len(eff),
            "K": params["K"],
            "cthres": params["cthres"],
        },
    )
    result.validate(p)
    return result
