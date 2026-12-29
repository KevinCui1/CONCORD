"""Decompose pooled AUROC by saturation of the positive and negative examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from concord.audit.frozen_split import development_table
from analysis.saturation.metrics import N_SPLITS, TRUST_SEED, auroc, chromosome_folds, oof_trust
from concord.trust.concord_trust import build_design

MIN_STRATUM_N = 200


def _block_auc(s_pos: np.ndarray, s_neg: np.ndarray) -> float | None:
    """P(score(pos) > score(neg)) + 0.5 P(tie), over one positive x negative block."""
    if s_pos.size == 0 or s_neg.size == 0:
        return None
    order = np.argsort(s_neg, kind="stable")
    ns = s_neg[order]
    lt = np.searchsorted(ns, s_pos, side="left")  # negatives strictly below each positive
    le = np.searchsorted(ns, s_pos, side="right")  # negatives at or below
    return float((lt + 0.5 * (le - lt)).sum() / (s_pos.size * s_neg.size))


def pair_block_decomposition(
    trust: np.ndarray, raw: np.ndarray, y: np.ndarray, sat: np.ndarray
) -> dict:
    """Exact additive split of the pooled AUROC difference over the four pair blocks."""
    pos, neg = y == 1, y == 0
    npos, nneg = int(pos.sum()), int(neg.sum())
    total_pairs = npos * nneg
    blocks = {
        "C_pos x C_neg": (pos & ~sat, neg & ~sat),
        "S_pos x S_neg": (pos & sat, neg & sat),
        "S_pos x C_neg": (pos & sat, neg & ~sat),
        "C_pos x S_neg": (pos & ~sat, neg & sat),
    }
    out, recon_t, recon_r = {}, 0.0, 0.0
    for name, (pm, nm) in blocks.items():
        w = (int(pm.sum()) * int(nm.sum())) / total_pairs
        a_t = _block_auc(trust[pm], trust[nm])
        a_r = _block_auc(raw[pm], raw[nm])
        contrib = None if (a_t is None or a_r is None) else w * (a_t - a_r)
        out[name] = {
            "n_pos": int(pm.sum()),
            "n_neg": int(nm.sum()),
            "pair_weight": w,
            "auroc_trust": a_t,
            "auroc_raw_pip": a_r,
            "contribution": contrib,
        }
        if a_t is not None:
            recon_t += w * a_t
            recon_r += w * a_r
    total = auroc(trust, y) - auroc(raw, y)
    sat_contrib = sum(
        out[b]["contribution"] or 0.0 for b in ("S_pos x S_neg", "S_pos x C_neg", "C_pos x S_neg")
    )
    return {
        "blocks": out,
        "auroc_trust_pooled": auroc(trust, y),
        "auroc_raw_pooled": auroc(raw, y),
        "auroc_trust_reconstructed": recon_t,
        "auroc_raw_reconstructed": recon_r,
        "reconstruction_max_abs_error": max(
            abs(recon_t - auroc(trust, y)), abs(recon_r - auroc(raw, y))
        ),
        "total_difference": total,
        "contribution_complement_only": out["C_pos x C_neg"]["contribution"],
        "contribution_saturated_blocks": sat_contrib,
        "fraction_attributable_to_saturated": sat_contrib / total if total else None,
    }


def _cmp(mask, trust, raw, y) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "n_pos": 0, "auroc_raw_pip": None, "auroc_trust": None, "delta": None}
    a_r, a_t = auroc(raw[mask], y[mask]), auroc(trust[mask], y[mask])
    return {
        "n": n,
        "n_pos": int(y[mask].sum()),
        "base_rate": float(y[mask].mean()),
        "auroc_raw_pip": a_r,
        "auroc_trust": a_t,
        "delta": None if (a_r is None or a_t is None) else a_t - a_r,
        "thin": bool(n < MIN_STRATUM_N),
    }


def strata(df: pl.DataFrame, trust, raw, y, keep: np.ndarray) -> dict:
    tier = df["ld_tier"].to_numpy().astype(str)
    meth = df["method"].to_numpy().astype(str)
    tau2 = df["tau2_factor"].to_numpy().astype(float)
    out = {
        "pooled": _cmp(keep, trust, raw, y),
        "by_ld_tier": {t: _cmp(keep & (tier == t), trust, raw, y) for t in sorted(set(tier))},
        "by_method": {m: _cmp(keep & (meth == m), trust, raw, y) for m in sorted(set(meth))},
        "by_tier_method": {
            f"{t}|{m}": _cmp(keep & (tier == t) & (meth == m), trust, raw, y)
            for t in sorted(set(tier))
            for m in sorted(set(meth))
        },
        "by_tier_tau2_method": {},
    }
    for t in sorted(set(tier)):
        for f in sorted(set(tau2)):
            for m in sorted(set(meth)):
                mask = keep & (tier == t) & (tau2 == f) & (meth == m)
                if mask.sum():
                    out["by_tier_tau2_method"][f"{t}|tau2={f:g}|{m}"] = _cmp(mask, trust, raw, y)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, default=Path("data/derived/trust_table.parquet"))
    ap.add_argument("--split", type=Path, default=Path("config/frozen_locus_split.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/work"))
    args = ap.parse_args()

    df, frozen = development_table(args.table, args.split)
    methods = sorted(df["method"].unique().to_list())
    X, y, _cols, _marr = build_design(df, methods=methods)
    chrom = df["chrom"].to_numpy().astype(int)
    raw = df["top_pip"].to_numpy().astype(float)

    folds = chromosome_folds(chrom, n_splits=N_SPLITS)
    trust = oof_trust(X, y, chrom, folds, seed=TRUST_SEED)

    restrictions = {
        "unrestricted": np.ones(y.size, bool),
        "excl_pip_eq_1": raw != 1.0,
        "excl_pip_ge_099": raw < 0.99,
    }
    result = {
        "scope": {
            "population": "frozen 160-locus development partition",
            "split_manifest_sha256": frozen["manifest_sha256"],
            "n_rows": int(df.height),
            "base_rate": float(y.mean()),
            "trust_score": (
                "chromosome-disjoint OOF, head refit per fold on the FULL "
                "development partition; restrictions applied at metric time only"
            ),
            "n_excluded": {k: int((~m).sum()) for k, m in restrictions.items()},
        },
        "restrictions": {k: strata(df, trust, raw, y, m) for k, m in restrictions.items()},
        "attribution_pip_eq_1": pair_block_decomposition(trust, raw, y, raw == 1.0),
        "attribution_pip_ge_099": pair_block_decomposition(trust, raw, y, raw >= 0.99),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "saturation_restricted.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"-> {args.out_dir}/saturation_restricted.json")
    for k in restrictions:
        p = result["restrictions"][k]["pooled"]
        print(
            f"{k:18s} n={p['n']:>7,}  raw={p['auroc_raw_pip']:.4f}  trust={p['auroc_trust']:.4f}"
            f"  delta={p['delta']:+.4f}"
        )
    for k in ("attribution_pip_eq_1", "attribution_pip_ge_099"):
        a = result[k]
        print(
            f"{k}: total delta {a['total_difference']:+.4f}; complement-only "
            f"{a['contribution_complement_only']:+.4f}; saturated blocks "
            f"{a['contribution_saturated_blocks']:+.4f}; fraction "
            f"{a['fraction_attributable_to_saturated']:.4f}; recon err "
            f"{a['reconstruction_max_abs_error']:.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
