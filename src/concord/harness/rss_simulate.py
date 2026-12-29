"""RSS generative model for summary-statistics fine-mapping simulations.

For LD matrix ``R``, planted effect vector ``beta``, and sample size ``N``:

``z = R @ (beta * sqrt(N)) + eps + u``

where ``eps ~ N(0, R)`` and the optional polygenic background is
``u ~ N(0, tau2 * R)``. Thus ``E[z] = R beta sqrt(N)`` and
``Cov[z] = (1 + tau2) R``. Gaussian draws use a symmetric eigendecomposition
because empirical LD matrices may be positive semidefinite and rank deficient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from concord.harness.dgp_version import (
    DEFAULT_NORM_CAP,
    DGP_V1,
    DGP_V2,
    VG_TARGET,
    validate_dgp_version,
)
from concord.harness.placement import NEUTRAL, place_causals

# Eigenvalues below this fraction of the largest eigenvalue are treated as numerical zero.
_EIG_RTOL = 1e-10


def validate_dgp_v2_matrix(R: np.ndarray) -> dict[str, float]:
    """Strict correlation-matrix validation performed once per v2 generating locus."""
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] == 0:
        raise ValueError("R must be a non-empty square matrix")
    if not np.all(np.isfinite(R)):
        raise ValueError("R must contain only finite values")
    max_asym = float(np.max(np.abs(R - R.T)))
    if max_asym > 1e-8:
        raise ValueError("R must be symmetric within atol=1e-8")
    max_diag_dev = float(np.max(np.abs(np.diag(R) - 1.0)))
    if max_diag_dev > 1e-6:
        raise ValueError("R must be a correlation matrix with unit diagonal")
    min_eig = float(np.linalg.eigvalsh(0.5 * (R + R.T))[0])
    if min_eig < -1e-8:
        raise ValueError(f"R must be positive semidefinite within tolerance; min_eig={min_eig}")
    return {"min_eigenvalue": min_eig, "max_asymmetry": max_asym,
            "max_diagonal_deviation": max_diag_dev}


@dataclass
class SimResult:
    """One simulated locus replicate.

    Attributes
    ----------
    z : np.ndarray
        Marginal z-scores (length p).
    beta : np.ndarray
        True standardized effect vector (length p); nonzero only at causals.
    causal_idx : np.ndarray
        Sorted indices of the causal variants.
    diag : dict
        Provenance for the effect draw. Empty for the legacy DGP_V1 path (constant scalar beta);
        for DGP_V2 it records signs, magnitude, the realized ``bᵀ R_CC b``, per-causal NCPs, and the
        ``scaling_fallback`` flag (see :func:`draw_effects_v2`).
    """
    z: np.ndarray
    beta: np.ndarray
    causal_idx: np.ndarray
    diag: dict[str, Any] = field(default_factory=dict)


def draw_effects_v2(
    R: np.ndarray,
    causal_idx: np.ndarray,
    rng: np.random.Generator,
    *,
    vg_target: float = VG_TARGET,
    norm_cap: float = DEFAULT_NORM_CAP,
    _validated_R: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize signed effects to constant genetic variance. Cap the norm when opposing effects nearly cancel in high LD."""
    R = np.asarray(R, dtype=float)
    if not _validated_R:
        validate_dgp_v2_matrix(R)
    if not math.isfinite(float(vg_target)) or float(vg_target) <= 0:
        raise ValueError("vg_target must be positive and finite")
    if not math.isfinite(float(norm_cap)) or float(norm_cap) <= 0:
        raise ValueError("norm_cap must be positive and finite")

    causal_idx = np.asarray(causal_idx, dtype=int)
    if causal_idx.ndim != 1:
        raise ValueError("causal_idx must be one-dimensional")
    if len(np.unique(causal_idx)) != causal_idx.size:
        raise ValueError("causal_idx must contain unique indices")
    K = int(causal_idx.size)
    p = int(R.shape[0])
    if K and (int(causal_idx.min()) < 0 or int(causal_idx.max()) >= p):
        raise ValueError("causal_idx contains an out-of-range index")
    if K == 0:
        return np.zeros(p), {
            "dgp_version": DGP_V2, "K": 0, "causal_indices": [], "signs": [],
            "normalized_b": [], "magnitude": 0.0, "quad_form_sRs": 0.0,
            "vg_target": float(vg_target), "realized_vg": 0.0,
            "scaling_fallback": False, "fallback_reason": None, "b_norm": 0.0,
            "norm_cap": float(norm_cap), "causal_pair_ld": [],
            "causal_pair_ld_summary": {"n_pairs": 0, "mean_abs_r": None,
                                        "max_abs_r": None, "min_r": None, "max_r": None},
        }

    signs = rng.choice(np.array([-1.0, 1.0]), size=K)
    R_cc = R[np.ix_(causal_idx, causal_idx)]
    R_cc = 0.5 * (R_cc + R_cc.T)
    quad = float(signs @ R_cc @ signs)  # sᵀ R_CC s

    if not math.isfinite(quad) or quad < -1e-8:
        raise ValueError(f"causal quadratic form must be finite and non-negative; got {quad}")
    quad = max(0.0, quad)
    fallback = quad < (K / (norm_cap ** 2))  # covers quad==0 and the ‖b‖-inflation cap
    if fallback:
        m = math.sqrt(vg_target / K)        # per-causal-variance scaling (ignore cross terms)
    else:
        m = math.sqrt(vg_target / quad)

    b = m * signs
    beta_vec = np.zeros(p)
    beta_vec[causal_idx] = b
    realized_vg = float(b @ R_cc @ b)
    pair_ld = [
        {"i": int(causal_idx[i]), "j": int(causal_idx[j]), "r": float(R_cc[i, j])}
        for i in range(K) for j in range(i + 1, K)
    ]
    pair_r = np.asarray([x["r"] for x in pair_ld], dtype=float)
    diag = {
        "dgp_version": DGP_V2,
        "K": K,
        "causal_indices": [int(i) for i in causal_idx],
        "signs": [int(s) for s in signs],
        "normalized_b": [float(x) for x in b],
        "magnitude": float(m),
        "quad_form_sRs": quad,
        "vg_target": float(vg_target),
        "realized_vg": realized_vg,
        "scaling_fallback": bool(fallback),
        "fallback_reason": "norm_inflation_cap" if fallback else None,
        "b_norm": float(np.linalg.norm(b)),
        "norm_cap": float(norm_cap),
        "causal_pair_ld": pair_ld,
        "causal_pair_ld_summary": {
            "n_pairs": int(pair_r.size),
            "mean_abs_r": float(np.mean(np.abs(pair_r))) if pair_r.size else None,
            "max_abs_r": float(np.max(np.abs(pair_r))) if pair_r.size else None,
            "min_r": float(np.min(pair_r)) if pair_r.size else None,
            "max_r": float(np.max(pair_r)) if pair_r.size else None,
        },
    }
    return beta_vec, diag


def _symmetric_sqrt(R: np.ndarray) -> np.ndarray:
    """Symmetric PSD square root of a near-correlation matrix via eigendecomposition.

    Negative eigenvalues (numerical noise / genuine rank deficiency) are clipped to 0.
    """
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R must be a square matrix")
    # Symmetrize to guard against tiny asymmetries in supplied LD.
    Rsym = 0.5 * (R + R.T)
    evals, evecs = np.linalg.eigh(Rsym)
    if evals.size:
        thresh = _EIG_RTOL * max(evals[-1], 0.0)
        evals = np.where(evals > thresh, evals, 0.0)
    return (evecs * np.sqrt(evals)) @ evecs.T


def _draw_mvn_zero(sqrt_cov: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    """Draw N(0, scale^2 * Cov) given the symmetric sqrt of Cov."""
    g = rng.standard_normal(sqrt_cov.shape[0])
    return scale * (sqrt_cov @ g)


def simulate_rss(
    R: np.ndarray,
    maf: np.ndarray,
    N,
    K: int,
    beta: float,
    tau2: float,
    rng: np.random.Generator,
    regime: str = NEUTRAL,
    *,
    dgp_version: str = DGP_V1,
    vg_target: float = VG_TARGET,
    norm_cap: float = DEFAULT_NORM_CAP,
    rng_placement: np.random.Generator | None = None,
    rng_effects: np.random.Generator | None = None,
    rng_noise: np.random.Generator | None = None,
    rng_background: np.random.Generator | None = None,
    _sqrt_cov: np.ndarray | None = None,
    _v2_R_validated: bool = False,
) -> SimResult:
    """Simulate RSS summary statistics with an optional infinitesimal background. Separate random streams allow the v2 worker to vary effects independently of placement."""
    validate_dgp_version(dgp_version)
    R = np.asarray(R, dtype=float)
    maf = np.asarray(maf, dtype=float)
    p = R.shape[0]
    if maf.shape != (p,):
        raise ValueError("maf must have length p matching R")
    if tau2 < 0:
        raise ValueError("tau2 must be >= 0")

    N_arr = np.asarray(N, dtype=float)
    if N_arr.ndim == 0:
        sqrtN = float(np.sqrt(N_arr)) * np.ones(p)
    elif N_arr.shape == (p,):
        sqrtN = np.sqrt(N_arr)
    else:
        raise ValueError("N must be a scalar or a length-p vector")

    r_place = rng_placement if rng_placement is not None else rng
    r_eff = rng_effects if rng_effects is not None else rng
    r_noise = rng_noise if rng_noise is not None else rng
    r_bg = rng_background if rng_background is not None else rng

    causal_idx = place_causals(maf, K, r_place, regime=regime)

    if dgp_version == DGP_V2:
        beta_vec, diag = draw_effects_v2(
            R, causal_idx, r_eff, vg_target=vg_target, norm_cap=norm_cap,
            _validated_R=_v2_R_validated,
        )
    else:
        beta_vec = np.zeros(p)
        beta_vec[causal_idx] = beta
        diag = {}

    sqrt_cov = _symmetric_sqrt(R) if _sqrt_cov is None else _sqrt_cov

    mean = R @ (beta_vec * sqrtN)
    eps = _draw_mvn_zero(sqrt_cov, 1.0, r_noise)
    z = mean + eps
    if tau2 > 0.0:
        u = _draw_mvn_zero(sqrt_cov, float(np.sqrt(tau2)), r_bg)
        z = z + u

    if dgp_version == DGP_V2:
        # Per-causal non-centrality = expected z at each causal (includes LD from the other causals).
        diag["per_causal_ncp"] = [float(mean[i]) for i in causal_idx]

    return SimResult(z=z, beta=beta_vec, causal_idx=causal_idx, diag=diag)


def precompute_sqrt(R: np.ndarray) -> np.ndarray:
    """Public helper to precompute the symmetric sqrt of R for reuse across reps."""
    return _symmetric_sqrt(R)
