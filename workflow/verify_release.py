"""Validate publication metadata, hashes, schemas, links, and repository hygiene."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

import jsonschema
import yaml

from workflow.license_audit import main as license_audit
from workflow.release_inventory import main as inventory_audit, publication_files

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "artifact_manifest.json"
SCHEMA = ROOT / "config" / "schemas" / "artifact-manifest.schema.json"
LINK = re.compile(r"(?<!!)\[[^]]+\]\(([^)]+)\)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_structured_files(errors: list[str]) -> None:
    for path in publication_files():
        if not path.is_file():
            continue
        if path.suffix not in {".json", ".yml", ".yaml", ".cff"}:
            continue
        try:
            parse = json.loads if path.suffix == ".json" else yaml.safe_load
            parse(path.read_text(encoding="utf-8"))
        except (ValueError, yaml.YAMLError) as exc:
            errors.append(f"invalid file {path.relative_to(ROOT)}: {exc}")


def validate_artifacts(errors: list[str]) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(manifest)
    for artifact in manifest["artifacts"]:
        if "path" not in artifact:
            continue
        path = ROOT / artifact["path"]
        if not path.is_file():
            errors.append(f"missing artifact: {artifact['path']}")
            continue
        if path.stat().st_size != artifact["byte_size"]:
            errors.append(f"size mismatch: {artifact['path']}")
        if sha256(path) != artifact["sha256"]:
            errors.append(f"SHA-256 mismatch: {artifact['path']}")

    model_dir = ROOT / "src" / "concord" / "artifacts"
    models = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
    for name, expected in models["artifact_sha256"].items():
        if sha256(model_dir / name) != expected:
            errors.append(f"model manifest mismatch: {name}")

    events = json.loads((ROOT / "config" / "evaluation_events.json").read_text())
    if sha256(ROOT / events["split_manifest"]) != events["split_manifest_sha256"]:
        errors.append("evaluation event split hash mismatch")
    for event in events["events"]:
        if sha256(ROOT / event["result_path"]) != event["result_sha256"]:
            errors.append(f"evaluation event result mismatch: {event['event_id']}")


def validate_links(errors: list[str]) -> None:
    for path in publication_files():
        if path.suffix != ".md" or not path.is_file():
            continue
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            target = target.strip().split("#", 1)[0]
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"broken link in {path.relative_to(ROOT)}: {target}")


def validate_hygiene(errors: list[str]) -> None:
    prohibited = re.compile(r"/Users/|/home/[^/]+/|docs/internal_notes", re.I)
    for path in publication_files():
        rel = path.relative_to(ROOT)
        if path.stat().st_size >= 95 * 1024 * 1024:
            errors.append(f"large file: {rel}")
        if path.suffix in {".joblib", ".parquet"} or rel == Path("workflow/verify_release.py"):
            continue
        if prohibited.search(path.read_text(encoding="utf-8", errors="replace")):
            errors.append(f"private or host-specific reference: {rel}")

    if (ROOT / ".git").is_dir():
        ignored = subprocess.run(
            ["git", "ls-files", "-ci", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if ignored:
            errors.append(f"tracked files are ignored: {ignored}")


def validate_evidence(errors: list[str]) -> None:
    from concord.audit.frozen_split import load_split
    from workflow.cluster.campaign import validate_campaign

    def read(path):
        return json.loads((ROOT / path).read_text())

    models = read("src/concord/artifacts/model_manifest.json")
    split = models["frozen_split"]
    payload, _ = load_split(ROOT / split["path"], expected_sha256=split["manifest_sha256"])
    studies = "results/studies/"
    if (
        sha256(ROOT / studies / "M2.0_stress_benchmark/manifest.json")
        != payload["source_locus_manifest_sha256"]
    ):
        errors.append("locus manifest mismatch")
    if sha256(ROOT / models["training_table"]["path"]) != models["training_table"]["sha256"]:
        errors.append("training table mismatch")
    correction = read("src/concord/artifacts/two_cell.json")
    if sha256(ROOT / "src/concord/artifacts/two_cell.json") != models["two_cell_sha256"]:
        errors.append("two-cell map checksum mismatch")
    if correction["split_manifest_sha256"] != split["manifest_sha256"]:
        errors.append("two-cell model belongs to another split")
    for item in read("config/model_serialization_migration.json")["artifacts"]:
        name = item["artifact"]
        if sha256(ROOT / "results/evaluated_artifacts" / name) != item["legacy_evaluated_sha256"]:
            errors.append(f"original model mismatch: {name}")
        if item["release_sha256"] != models["artifact_sha256"][name]:
            errors.append(f"model migration mismatch: {name}")
    for claim in read("results/claims.json")["claims"]:
        if not (ROOT / claim["evidence"]).is_file():
            errors.append(f"missing evidence for {claim['id']}")
    for line in (ROOT / "workflow/cluster/vendor.sha256").read_text().splitlines():
        expected, path = line.split()
        if sha256(ROOT / path) != expected:
            errors.append(f"worker source hash mismatch: {path}")
    provenance = read(studies + "M2.5_multicausal_gate_adjudication/PROVENANCE.json")
    run = provenance["run"]
    campaign = validate_campaign(read(run["campaign_path"]))
    if campaign.campaign_sha256 != run["campaign_sha256"]:
        errors.append("multi-causal campaign ID mismatch")
    for entry in provenance["implementation"].values():
        if sha256(ROOT / entry["path"]) != entry["sha256"]:
            errors.append(f"multi-causal implementation mismatch: {entry['path']}")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    from concord import __version__

    if citation["version"] != __version__:
        errors.append("software version mismatch")


def main() -> int:
    errors: list[str] = []
    validate_structured_files(errors)
    validate_artifacts(errors)
    validate_evidence(errors)
    validate_links(errors)
    validate_hygiene(errors)
    if license_audit() != 0:
        errors.append("third-party license audit failed")
    if inventory_audit() != 0:
        errors.append("release file inventory failed")
    if errors:
        for error in errors:
            print(f"FAIL  {error}")
        return 1
    print("PASS  release structure, manifests, hashes, links, and hygiene")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
