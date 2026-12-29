"""Fit trust and resolvability on the development partition and save models with their input hashes."""

from __future__ import annotations

import datetime as _dt
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from concord.features.allowlist import ALLOWLIST_VERSION, model_features
from concord.audit.frozen_split import development_table
from concord.resolve.concord_resolve import ConcordResolve, build_resolve_design
from concord.trust.concord_trust import ConcordTrust, build_design

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _role_indices(role_values) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    roles = np.asarray(role_values, dtype=str)
    return tuple(np.flatnonzero(roles == name) for name in ("fit", "cal_iso", "cal_conf"))


def train(trust_table: Path, out_dir: Path = Path("results/work/models"),
          split_manifest: Path = Path("config/frozen_locus_split.json")) -> dict:
    """Fit both heads and write the artifacts + manifest; return the manifest dict."""
    if not trust_table.exists():
        raise FileNotFoundError(
            f"training table not found: {trust_table}. Supply the tracked derived table or a file "
            f"restored from the release archive."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    df, split = development_table(trust_table, split_manifest)

    # concord-trust: full design (allowlist features + top_pip + method one-hot)
    methods = sorted(df["method"].unique().to_list())
    feature_names = [f for f in model_features() if f in df.columns]
    Xt, yt, cols, _ = build_design(df, methods=methods)
    groups_t = df["chrom"].to_numpy()
    trust_split = _role_indices(df["_split_role"].to_numpy())
    trust = ConcordTrust().fit(Xt, yt, groups=groups_t, split_indices=trust_split)
    trust_bundle = {"model": trust, "feature_names": feature_names, "methods": methods,
                    "columns": cols, "allowlist_version": ALLOWLIST_VERSION,
                    "training_scope": "frozen_development_loci_only",
                    "split_manifest_sha256": split["manifest_sha256"]}
    joblib.dump(trust_bundle, out_dir / "concord_trust.joblib")

    # concord-resolve: 17 within-regime features, instance-collapsed
    Xr, yr, groups_r, ld_id_r = build_resolve_design(df)
    role_by_id = {row["ld_id"]: row["role"] for row in split["loci"] if row["role"] != "final"}
    resolve_split = _role_indices([role_by_id[x] for x in ld_id_r])
    resolve = ConcordResolve().fit(Xr, yr, groups=groups_r, split_indices=resolve_split)
    resolve_bundle = {"model": resolve, "feature_names": list(resolve.feature_names),
                      "allowlist_version": ALLOWLIST_VERSION,
                      "training_scope": "frozen_development_loci_only",
                      "split_manifest_sha256": split["manifest_sha256"]}
    joblib.dump(resolve_bundle, out_dir / "concord_resolve.joblib")

    # Re-load what was actually serialized; manifest metadata is derived from these bundles rather
    # than copied from literals or from in-memory assumptions.
    trust_disk = joblib.load(out_dir / "concord_trust.joblib")
    resolve_disk = joblib.load(out_dir / "concord_resolve.joblib")

    manifest = {
        "package_artifacts": "concord-trust + concord-resolve",
        "trained_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "allowlist_version": ALLOWLIST_VERSION,
        "training_table": {
            "path": str(trust_table),
            "sha256": _sha256(trust_table),
            "n_rows": int(df.height),
            "n_instances_resolve": int(Xr.shape[0]),
            "methods": methods,
            "scope": "160 frozen outcome-blind development loci only",
            "n_loci": int(df["ld_id"].n_unique()),
        },
        "frozen_split": {
            "path": str(split_manifest),
            "manifest_sha256": split["manifest_sha256"],
            "counts": split["counts"],
            "status_at_split_creation": "SEALED_NOT_EVALUATED",
            "evaluation_event": "results/studies/M4.1_sealed_final_eval/sealed_final_results.json",
        },
        "concord_trust": {
            "n_design_columns": int(Xt.shape[1]),
            "feature_names": list(trust_disk["feature_names"]),
            "design_columns": list(trust_disk["columns"]),
            "positive_rate": float(np.mean(yt)),
            "split_sizes": dict(trust_disk["model"].split_sizes_),
            "metrics_status": "procedure-level OOF and exact-artifact final evaluation are separate",
        },
        "concord_resolve": {
            "n_features": int(Xr.shape[1]),
            "feature_names": list(resolve_disk["feature_names"]),
            "positive_rate": float(np.mean(yr)),
            "split_sizes": dict(resolve_disk["model"].split_sizes_),
            "metrics_status": "procedure-level OOF and exact-artifact final evaluation are separate",
        },
        "artifact_sha256": {
            "concord_trust.joblib": _sha256(out_dir / "concord_trust.joblib"),
            "concord_resolve.joblib": _sha256(out_dir / "concord_resolve.joblib"),
        },
    }
    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-table", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("config/frozen_locus_split.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/work/models"))
    args = parser.parse_args(argv)
    m = train(args.training_table, args.out_dir, args.split)
    print(f"[concord] trained heads on {m['training_table']['n_rows']} rows "
          f"({m['training_table']['n_instances_resolve']} resolve instances)")
    print(f"[concord] trust design: {m['concord_trust']['n_design_columns']} cols; "
          f"resolve: {m['concord_resolve']['n_features']} features")
    print(f"[concord] artifacts -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
