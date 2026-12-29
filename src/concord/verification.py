"""Verification of installed model artifacts and optional fine-mapper backends."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_installation(*, check_backends: bool = False) -> dict:
    artifact_dir = Path(__file__).resolve().parent / "artifacts"
    manifest_path = artifact_dir / "model_manifest.json"
    checks = []

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks.append({"name": "model manifest", "ok": True, "detail": str(manifest_path)})
    except Exception as exc:
        return {"ok": False, "checks": [
            {"name": "model manifest", "ok": False, "detail": str(exc)}
        ]}

    for name, expected in manifest.get("artifact_sha256", {}).items():
        path = artifact_dir / name
        actual = _sha256(path) if path.is_file() else None
        checks.append({
            "name": f"artifact {name}",
            "ok": actual == expected,
            "detail": actual or "missing",
        })

    path = artifact_dir / "two_cell.json"
    ok = path.is_file() and _sha256(path) == manifest.get("two_cell_sha256")
    checks.append({"name": "two-cell checksum", "ok": ok, "detail": "verified" if ok else "mismatch"})
    from concord.recalibration import _maps
    try:
        valid = set(_maps()) == set(manifest["training_table"]["methods"])
    except (OSError, KeyError, ValueError):
        valid = False
    checks.append({"name": "two-cell map", "ok": valid,
                   "detail": "three methods" if valid else "missing or invalid"})

    required = {"allowlist_version", "training_table", "frozen_split", "concord_trust",
                "concord_resolve", "artifact_sha256"}
    missing = sorted(required - set(manifest))
    checks.append({"name": "manifest compatibility", "ok": not missing,
                   "detail": "compatible" if not missing else f"missing: {missing}"})

    if check_backends:
        try:
            importlib.import_module("concord.methods.susie_inf")
            checks.append({"name": "backend susie_inf", "ok": True, "detail": "packaged"})
        except Exception as exc:
            checks.append({"name": "backend susie_inf", "ok": False, "detail": str(exc)})

        rscript = shutil.which("Rscript")
        if rscript:
            probe = subprocess.run(
                [rscript, "--vanilla", "-e", 'cat(requireNamespace("susieR", quietly=TRUE))'],
                capture_output=True, text=True,
            )
            have_susier = probe.returncode == 0 and probe.stdout.strip() == "TRUE"
        else:
            have_susier = False
        checks.append({"name": "backend susie_rss", "ok": have_susier,
                       "detail": "Rscript and susieR available" if have_susier
                       else "install Rscript and the optional susieR package"})

        try:
            module = importlib.import_module("concord.methods.rsparsepro")
            module._backend()
            checks.append({"name": "backend rsparsepro", "ok": True,
                           "detail": "external rsparsepro_ld module available"})
        except Exception as exc:
            checks.append({"name": "backend rsparsepro", "ok": False, "detail": str(exc)})

    return {"ok": all(check["ok"] for check in checks), "checks": checks}
