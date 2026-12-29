"""Construct the shared LD matrix for the matched simulations.

Symmetrize the panel, clip negative eigenvalues and rescale to a unit diagonal.
The generator and the methods use this matrix. We check the minimum eigenvalue,
diagonal and reconstruction from the symmetric square root, then record a hash
of the little-endian float64 values. The R bridge uses a text representation.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np

from concord.harness.rss_simulate import _symmetric_sqrt


def build_R_used(R: np.ndarray) -> np.ndarray:
    """Return the canonical matched-anchor ``R_used`` for a raw panel window ``R``.

    Symmetrize -> PSD eigen-clip (via the generator's ``_symmetric_sqrt``) -> renormalize
    to unit diagonal. The result is C-contiguous float64.
    """
    R = np.asarray(R, dtype=np.float64)
    Rsym = 0.5 * (R + R.T)
    S = _symmetric_sqrt(Rsym)            # generator's clipped symmetric sqrt
    Rg = S @ S.T                         # PSD projection = covariance the generator draws
    diag = np.clip(np.diag(Rg), 0.0, None)
    d = np.sqrt(diag)
    d_safe = np.where(d > 0.0, d, 1.0)   # guard a degenerate (monomorphic) variant
    Rc = Rg / np.outer(d_safe, d_safe)
    Rc = 0.5 * (Rc + Rc.T)               # kill residual asymmetry from the division
    return np.ascontiguousarray(Rc, dtype=np.float64)


def r_used_hash(R_used: np.ndarray) -> str:
    """sha256 of ``R_used`` in canonical little-endian C-order float64 bytes (invariant iv)."""
    arr = np.ascontiguousarray(R_used, dtype="<f8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def verify_R_used(
    R_used: np.ndarray,
    *,
    atol_psd: float = 1e-10,
    atol_diag: float = 1e-8,
    atol_recon: float = 1e-10,
) -> dict:
    """Compute invariants (i)-(iii) + the canonical hash; return a result dict.

    ``result["ok"]`` is True iff all three numeric invariants hold. The caller decides the
    STOP action; this function never raises on an invariant breach (it reports it).
    """
    R_used = np.asarray(R_used, dtype=np.float64)
    Rsym = 0.5 * (R_used + R_used.T)
    evals = np.linalg.eigvalsh(Rsym)
    min_eig = float(evals.min())
    max_diag_dev = float(np.abs(np.diag(R_used) - 1.0).max())
    S = _symmetric_sqrt(R_used)
    recon_max = float(np.abs(S @ S.T - R_used).max())
    ok = (min_eig >= -atol_psd) and (max_diag_dev <= atol_diag) and (recon_max <= atol_recon)
    return {
        "p": int(R_used.shape[0]),
        "min_eig": min_eig,
        "max_diag_dev": max_diag_dev,
        "recon_max": recon_max,
        "sha256": r_used_hash(R_used),
        "ok": bool(ok),
        "atol_psd": atol_psd,
        "atol_diag": atol_diag,
        "atol_recon": atol_recon,
    }


def verify_savetxt_roundtrip(R_used: np.ndarray, work_dir: str | Path | None = None) -> bool:
    """Check that NumPy can recover each float64 value from the exported text.

    The separate R parsing test in tests/reproducibility/test_phase2b_gates.py
    checks for a maximum absolute error of 5e-16 on the test matrix.
    """
    R_used = np.asarray(R_used, dtype=np.float64)
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="concord_rt_") as wd:
        path = Path(wd) / "R.txt"
        np.savetxt(path, R_used)
        back = np.loadtxt(path)
        if back.ndim != R_used.ndim or back.shape != R_used.shape:
            return False
        return bool(np.array_equal(back, R_used))
