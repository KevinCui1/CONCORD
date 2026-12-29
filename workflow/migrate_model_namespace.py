"""Reserialize frozen models under the installed ``concord`` namespace without refitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import joblib
import numpy as np

import concord.resolve.concord_resolve as resolve_module
import concord.trust.concord_trust as trust_module


ARTIFACTS = {
    "concord_trust.joblib": ("trust", "trust.concord_trust", trust_module, 33),
    "concord_resolve.joblib": ("resolve", "resolve.concord_resolve", resolve_module, 17),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_legacy(path: Path, package_name: str, module_name: str, module):
    package = types.ModuleType(package_name)
    package.__path__ = []
    setattr(package, module_name.rsplit(".", 1)[1], module)
    sys.modules[package_name] = package
    sys.modules[module_name] = module
    try:
        return joblib.load(path)
    finally:
        sys.modules.pop(module_name, None)
        sys.modules.pop(package_name, None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = Path(__file__).resolve().parents[1] / "config/model_serialization_migration.json"
    expected = {r["artifact"]: r["legacy_evaluated_sha256"]
                for r in json.loads(reference.read_text())["artifacts"]}
    records = []
    for name, (package_name, module_name, module, n_features) in ARTIFACTS.items():
        source = args.legacy_dir / name
        if sha256(source) != expected[name]:
            raise ValueError(f"unexpected legacy model: {name}")
        output = args.output_dir / name
        bundle = load_legacy(source, package_name, module_name, module)
        probe = np.vstack((np.zeros(n_features), np.linspace(-0.5, 0.5, n_features)))
        before = bundle["model"].predict_proba(probe)
        joblib.dump(bundle, output, compress=3, protocol=5)
        migrated = joblib.load(output)
        after = migrated["model"].predict_proba(probe)
        np.testing.assert_array_equal(before, after)
        records.append({
            "artifact": name,
            "legacy_evaluated_sha256": sha256(source),
            "release_sha256": sha256(output),
            "release_byte_size": output.stat().st_size,
            "verification": "bit-identical predict_proba on deterministic probe; no fit invoked",
        })
    args.record.write_text(json.dumps({
        "schema_version": "concord-model-namespace-migration-v1",
        "reason": "replace former top-level research-package pickle names with concord.* names",
        "scientific_change": False,
        "artifacts": records,
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
