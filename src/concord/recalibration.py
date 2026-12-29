"""Apply the single-causal, development-fitted two-cell correction."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
import hashlib
import json

import numpy as np


@lru_cache(maxsize=1)
def _maps() -> dict:
    path = files("concord").joinpath("artifacts/two_cell.json")
    data = path.read_bytes()
    manifest = files("concord").joinpath("artifacts/model_manifest.json")
    if hashlib.sha256(data).hexdigest() != json.loads(manifest.read_text())["two_cell_sha256"]:
        raise ValueError("two-cell map checksum mismatch")
    return json.loads(data)["methods"]


def _apply(cells: dict, top_pip):
    pip = np.asarray(top_pip, dtype=float)
    if not np.all(np.isfinite(pip) & (pip >= 0) & (pip <= 1)):
        raise ValueError("top_pip must contain finite probabilities in [0, 1]")
    # Linear interpolation with endpoint clipping matches the fitted isotonic map.
    curve = cells["unsaturated"]
    interpolated = np.interp(pip, curve["x"], curve["y"])
    values = np.where(pip == 1.0, cells["saturated"], interpolated)
    return float(values) if values.ndim == 0 else values


def recalibrate(method: str, top_pip):
    """Estimate top-variant recovery for a completed method run in the K=1 grid.

    Pass the full-precision maximum PIP (scalar or array) for one method.
    Rounding before this call can move a value into the exact-1.0 cell.
    """
    maps = _maps()
    if method not in maps:
        raise ValueError(f"unknown method {method!r}, expected one of {sorted(maps)}")
    return _apply(maps[method], top_pip)
