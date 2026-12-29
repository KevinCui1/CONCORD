"""Apply the shipped model artifacts to the recorded 40-locus evaluation partition.

Only prediction and conformal-set methods are called; fitting is prohibited. Metric functions are
shared with the development evaluator. The immutable result is recorded separately from the split's
historical creation-time state.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from concord.models import _require, _quiet_sklearn
import numpy as np
import polars as pl

from concord.audit.frozen_split import load_split
from concord.resolve.concord_resolve import build_resolve_design
from concord.trust.baselines import all_baselines
from concord.trust.concord_trust import CONFORMAL_ALPHAS, build_design
from concord.trust.evaluate_g4 import _auroc, brier_decomposition, ece, mce, reliability_curve
from concord.harness.gates import load_gate_config

ROOT = Path.cwd()
TRUST_TABLE = ROOT / "data" / "derived" / "trust_table.parquet"
SPLIT = ROOT / "config" / "frozen_locus_split.json"
TRUST_ART = Path(__file__).resolve().parent.parent / "artifacts" / "concord_trust.joblib"
RESOLVE_ART = Path(__file__).resolve().parent.parent / "artifacts" / "concord_resolve.joblib"


def _role_table(table_path: Path, split_path: Path, roles_wanted: set[str]):
    """Load only rows whose locus role ∈ ``roles_wanted`` and attach the split role."""
    payload, roles = load_split(Path(split_path))
    ids = [ld for ld, r in roles.items() if r in roles_wanted]
    role_df = pl.DataFrame({"ld_id": ids, "_split_role": [roles[i] for i in ids]})
    df = (pl.scan_parquet(table_path)
          .join(role_df.lazy(), on="ld_id", how="inner", validate="m:1")
          .collect())
    return df, payload, roles


def _assert_no_refit(model) -> None:
    """The frozen artifact must already be fit; this evaluator never trains it."""
    if not hasattr(model, "split_sizes_") or not getattr(model, "split_sizes_"):
        raise ValueError("loaded artifact is not a fitted frozen model (missing split_sizes_)")
    for attr in ("model_", "iso_", "qhat_"):
        if not hasattr(model, attr):
            raise ValueError(f"frozen artifact missing fitted attribute {attr!r}")


def _conformal_block(model, X, y) -> dict:
    cov, comp = {}, {}
    for a in CONFORMAL_ALPHAS:
        name = f"nominal_{int((1 - a) * 100)}"
        cov[name] = float(np.mean(model.conformal_covered(X, y, a)))
        c0, c1 = model.conformal_sets(X, a)
        comp[name] = {"empty_rate": float(np.mean((~c0) & (~c1))),
                      "ambiguous_rate": float(np.mean(c0 & c1)),
                      "singleton_rate": float(np.mean(c0 ^ c1))}
    return {"coverage": cov, "set_composition": comp}


def apply_trust(df: pl.DataFrame, bundle: dict) -> dict:
    model = bundle["model"]
    _assert_no_refit(model)
    methods = list(bundle["methods"])
    X, y, cols, method_arr = build_design(df, methods=methods)
    if list(cols) != list(bundle["columns"]):
        raise ValueError("exact-artifact column contract violated: design columns != frozen columns")
    p = model.predict_proba(X)                       # frozen: iso_(model_.predict_proba); no fit
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError("frozen trust predictions are not finite probabilities")
    raw = all_baselines(df)["raw_pip"]
    ece_trust, ece_raw = ece(p, y), ece(raw, y)
    conf = _conformal_block(model, X, y)
    per_method = {}
    for m in methods:
        mask = method_arr == m
        per_method[m] = {"n": int(mask.sum()), "base_rate": float(y[mask].mean()),
                         "ece_trust": ece(p[mask], y[mask]), "auroc_trust": _auroc(p[mask], y[mask])}
    return {
        "n_rows": int(len(y)), "n_loci": int(df["ld_id"].n_unique()),
        "base_rate": float(y.mean()), "n_design_columns": int(X.shape[1]),
        "ece_trust": ece_trust, "ece_raw_pip": ece_raw,
        "ece_improvement_over_raw_pip": float(ece_raw - ece_trust),
        "mce_trust": mce(p, y), "auroc_trust": _auroc(p, y), "auroc_raw_pip": _auroc(raw, y),
        **brier_decomposition(p, y),
        "conformal_coverage": conf["coverage"], "conformal_set_composition": conf["set_composition"],
        "reliability_curve": reliability_curve(p, y), "per_method": per_method,
    }


def apply_resolve(df: pl.DataFrame, bundle: dict) -> dict:
    model = bundle["model"]
    _assert_no_refit(model)
    X, y, groups, ld_id = build_resolve_design(df)
    if int(X.shape[1]) != len(bundle["feature_names"]):
        raise ValueError("exact-artifact feature contract violated: resolve feature count mismatch")
    p = model.predict_proba(X)
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError("frozen resolve predictions are not finite probabilities")
    conf = _conformal_block(model, X, y)
    return {
        "n_instances": int(len(y)), "n_loci": int(len(set(ld_id.tolist()))),
        "base_rate": float(y.mean()), "n_features": int(X.shape[1]),
        "ece_resolve": ece(p, y), "mce_resolve": mce(p, y), "auroc_resolve": _auroc(p, y),
        **brier_decomposition(p, y),
        "conformal_coverage": conf["coverage"], "conformal_set_composition": conf["set_composition"],
        "reliability_curve": reliability_curve(p, y),
    }


def evaluate(*, verify_only: bool, table_path: Path = TRUST_TABLE, split_path: Path = SPLIT) -> dict:
    trust_bundle = _require(TRUST_ART)
    resolve_bundle = _require(RESOLVE_ART)
    payload, roles = load_split(Path(split_path))
    # The frozen artifacts must be bound to this exact split.
    for name, b in (("trust", trust_bundle), ("resolve", resolve_bundle)):
        if b.get("split_manifest_sha256") != payload["manifest_sha256"]:
            raise ValueError(f"{name} artifact split_manifest_sha256 != frozen split; refusing to evaluate")

    if verify_only:
        # Exercise the scoring path on calibration rows without loading held-out loci.
        df, _, _ = _role_table(table_path, split_path, {"cal_conf"})
        scope = {"mode": "VERIFY_ONLY_DEV_CAL_CONF", "sealed_final_loci_used": False,
                 "role_population": "cal_conf", "note": "in-sample to conformal calibration; plumbing proof only"}
    else:
        df, _, _ = _role_table(table_path, split_path, {"final"})
        if df["ld_id"].n_unique() != 40:
            raise ValueError("sealed evaluation requires exactly the 40 final loci")
        scope = {"mode": "SEALED_FINAL_ONE_SHOT", "sealed_final_loci_used": True,
                 "role_population": "final", "n_final_loci": int(df["ld_id"].n_unique())}

    cfg = load_gate_config()
    g4 = cfg["gates"]["G4"]["criteria"]
    import re
    def _bound(rule): return float(re.search(r"([0-9]*\.?[0-9]+)", str(rule)).group(1))
    ece_thresh = _bound(g4["ece_improvement_over_raw_pip"]["rule"])
    conf80_thresh = _bound(g4["conformal_80_coverage"]["rule"])

    with _quiet_sklearn():
        trust = apply_trust(df, trust_bundle)
        resolve = apply_resolve(df, resolve_bundle)

    pass_ece = trust["ece_improvement_over_raw_pip"] >= ece_thresh
    pass_conf = trust["conformal_coverage"]["nominal_80"] >= conf80_thresh
    trust_verdict = "PASS" if (pass_ece and pass_conf) else "FAIL"

    return {
        "schema_version": "concord-sealed-final-eval-v1",
        "evaluation_kind": "exact_frozen_artifact_no_refit",
        "scope": scope,
        "split_manifest_sha256": payload["manifest_sha256"],
        "artifact_sha256": {
            "concord_trust.joblib": _sha256(TRUST_ART),
            "concord_resolve.joblib": _sha256(RESOLVE_ART),
        },
        "g4_thresholds": {"ece_improvement_min": ece_thresh, "conformal_80_min": conf80_thresh},
        "trust": {**trust, "pass_ece_improvement": bool(pass_ece),
                  "pass_conformal_80": bool(pass_conf), "verdict": trust_verdict},
        "resolve": resolve,
    }


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exact-artifact sealed final-locus evaluation")
    ap.add_argument("--verify-only", action="store_true",
                    help="reversible dev-loci correctness proof; does not touch the sealed final loci")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    res = evaluate(verify_only=args.verify_only)
    text = json.dumps(res, indent=2) + "\n"
    if args.out:
        out = Path(args.out)
        if out.exists() and out.read_text() != text:
            raise FileExistsError(f"refusing to overwrite non-identical sealed-eval result: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    t = res["trust"]
    print(f"[{res['scope']['mode']}] TRUST {t['verdict']}: "
          f"ECE {t['ece_raw_pip']:.4f}->{t['ece_trust']:.4f} (Δ{t['ece_improvement_over_raw_pip']:.4f} "
          f">= {res['g4_thresholds']['ece_improvement_min']}); conf-80 "
          f"{t['conformal_coverage']['nominal_80']:.4f} (>= {res['g4_thresholds']['conformal_80_min']}); "
          f"AUROC {t['auroc_trust']:.4f}")
    r = res["resolve"]
    print(f"  RESOLVE: AUROC {r['auroc_resolve']:.4f}, ECE {r['ece_resolve']:.4f}, "
          f"conf-80 {r['conformal_coverage']['nominal_80']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
