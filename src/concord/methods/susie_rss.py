"""Run susieR in a subprocess and read variant probabilities and credible sets."""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from concord.methods.base import (
    STATUS_NON_CONVERGED,
    STATUS_OK,
    CredibleSet,
    FineMapResult,
    min_abs_corr,
)

METHOD = "susie_rss"

_DRIVER = Path(__file__).resolve().parent / "r" / "susie_rss.R"
_DEFAULT_L = 10
_GATE_COVERAGE = 0.95
_NATIVE_PURITY = 0.5         # susie_get_cs default min_abs_corr purity threshold

# Cache the text matrix across replicates to avoid repeated serialization for R.
_R_CACHE_DIR: Path | None = None


def _cache_dir() -> Path:
    global _R_CACHE_DIR
    if _R_CACHE_DIR is None:
        _R_CACHE_DIR = Path(tempfile.mkdtemp(prefix="concord_susie_rss_Rcache_"))
        atexit.register(lambda d=_R_CACHE_DIR: shutil.rmtree(d, ignore_errors=True))
    return _R_CACHE_DIR


def _cached_r_txt(R: np.ndarray) -> Path:
    """Return a path to ``R``'s np.savetxt text, writing it once (atomically) per distinct R."""
    key = hashlib.sha256(np.ascontiguousarray(R, dtype="<f8").tobytes()).hexdigest()
    path = _cache_dir() / f"{key}.txt"
    if not path.exists():
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".txt")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            np.savetxt(tmp, R)            # default %.18e, identical to a per-call np.savetxt(R)
            os.replace(tmp, path)         # atomic: a crash mid-write never leaves a partial cache
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return path


def _link_r_txt(R: np.ndarray, dest: Path) -> None:
    """Place ``R``'s cached R.txt at ``dest`` (symlink; copy fallback)."""
    src = _cached_r_txt(R)
    try:
        os.symlink(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def _find_rscript() -> str:
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError(
            "Rscript not found on PATH; SuSiE-RSS requires R with susieR installed "
            "Install the methods environment or set RSCRIPT to the executable path."
        )
    return rscript


def run(
    z: np.ndarray,
    R: np.ndarray,
    n: float,
    *,
    maf: np.ndarray | None = None,
    L: int = _DEFAULT_L,
    coverage: float = _GATE_COVERAGE,
    rscript_path: str | None = None,
    timeout_s: float | None = None,
    **opts,
) -> FineMapResult:
    """Run SuSiE-RSS on one locus and return a uniform :class:`FineMapResult`.

    ``maf`` is accepted for interface uniformity (susie_rss does not use it).
    """
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    p = z.shape[0]
    rscript = rscript_path or _find_rscript()

    with tempfile.TemporaryDirectory(prefix="concord_susie_rss_") as wd:
        wdp = Path(wd)
        np.savetxt(wdp / "z.txt", z)
        _link_r_txt(R, wdp / "R.txt")     # O1: reuse the once-written cached R.txt (bit-identical)
        (wdp / "meta.txt").write_text(f"{float(n)}\n{int(L)}\n", encoding="utf-8")
        (wdp / "coverage.txt").write_text(f"{float(coverage)}\n", encoding="utf-8")

        t0 = time.perf_counter()
        proc = subprocess.run(
            [rscript, "--vanilla", str(_DRIVER), str(wdp)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        runtime_s = time.perf_counter() - t0

        ok = (wdp / "ok.txt").exists()
        if proc.returncode != 0 or not ok:
            raise RuntimeError(
                f"susie_rss R driver failed (rc={proc.returncode}).\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )

        pip = np.loadtxt(wdp / "pip.txt", ndmin=1).astype(float)
        pip = np.clip(pip, 0.0, 1.0)
        converged = (wdp / "converged.txt").read_text(encoding="utf-8").strip() == "TRUE"

        # Runtime software identity (env/r-susieR.lock.json records the pin; this is what ran).
        # Tolerated as missing so an older driver still works, but never invented.
        sw_path = wdp / "software.txt"
        sw = sw_path.read_text(encoding="utf-8").splitlines() if sw_path.exists() else []
        susier_version = sw[0].strip() if len(sw) > 0 else None
        r_version = sw[1].strip() if len(sw) > 1 else None

        credible_sets: list[CredibleSet] = []
        cs_text = (wdp / "cs.txt").read_text(encoding="utf-8").strip()
        if cs_text:
            for line in cs_text.splitlines():
                mac_str, _, idx_str = line.partition("\t")
                idx = (
                    np.sort(np.array(idx_str.split(), dtype=int))
                    if idx_str.strip()
                    else np.empty(0, dtype=int)
                )
                # susie_get_cs can subsample large sets. Check purity on all members.
                purity_val = min_abs_corr(R, idx)
                credible_sets.append(
                    CredibleSet(
                        indices=idx,
                        coverage_level=coverage,
                        purity_min_abs_corr=purity_val,
                        passes_native_threshold=bool(purity_val >= _NATIVE_PURITY - 1e-6),
                    )
                )

    result = FineMapResult(
        method=METHOD,
        pip=pip,
        credible_sets=credible_sets,
        converged=converged,
        status=STATUS_OK if converged else STATUS_NON_CONVERGED,
        runtime_s=runtime_s,
        extra={"L": int(L), "rscript": rscript,
               "susier_version": susier_version, "r_version": r_version},
    )
    result.validate(p)
    return result
