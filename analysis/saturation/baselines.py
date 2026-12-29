"""Compare saturation-aware scores on the same five development folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from concord.audit.frozen_split import development_table
from concord.audit.uncertainty import cluster_bootstrap_ci
from analysis.saturation.metrics import (
    N_SPLITS,
    TRUST_SEED,
    auroc,
    brier,
    chromosome_folds,
    ece,
    oof_isotonic_per_method,
    oof_trust,
)
from analysis.saturation.attribution import pair_block_decomposition
from concord.trust.concord_trust import build_design

#: The number of single effects each method declares. SuSiE-RSS and SuSiE-inf are both run at L = 10
#: (``methods/susie_rss.py:38``, ``methods/susie_inf.py:35``); RSparsePro emits a categorical
#: posterior normalized to one. Used only by ``pip_sum_prox``.
L_DECLARED = {"susie_inf": 10.0, "susie_rss": 10.0, "rsparsepro": 1.0}

JOIN_KEYS = ["ld_id", "ld_tier", "tau2_factor", "rep", "method"]
N_BOOT = 1000
BOOT_SEED = 0


def attach_pip_sum(df: pl.DataFrame, diagnostics: Path) -> pl.DataFrame:
    """Join the recorded total inclusion mass onto the development table, 1:1 and total.

    The diagnostics table is the same 160-locus partition read by ``analysis/saturation/diagnostics.py``
    straight from ``*.methods.parquet``; its ``ok`` rows are exactly the development population, so
    the join must be exhaustive. Anything else is a provenance failure and raises.
    """
    diag = (
        pl.read_parquet(diagnostics)
        .filter(pl.col("status") == "ok")
        .select(JOIN_KEYS + ["pip_sum", "status"])
    )
    if diag.select(JOIN_KEYS).is_duplicated().any():
        raise AssertionError("diagnostics table is not unique on the join keys")
    out = df.join(
        diag.drop("status"), on=JOIN_KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if out.height != df.height:
        raise AssertionError("join changed the row count")
    n_missing = int(out["pip_sum"].is_null().sum())
    if n_missing:
        raise AssertionError(f"{n_missing} development rows have no recorded pip_sum")
    return out


def oof_logistic(features: np.ndarray, y: np.ndarray, folds) -> np.ndarray:
    """Pooled out-of-fold weakly regularized logistic regression on standardized features.

    Standardization statistics come from the training fold only.
    """
    features = np.asarray(features, float)
    oof = np.full(y.size, np.nan)
    for tr, te in folds:
        mu = features[tr].mean(axis=0)
        sd = features[tr].std(axis=0)
        sd[sd == 0] = 1.0
        model = LogisticRegression(max_iter=2000, C=1e6, solver="lbfgs")
        model.fit((features[tr] - mu) / sd, y[tr])
        oof[te] = model.predict_proba((features[te] - mu) / sd)[:, 1]
    if np.isnan(oof).any():
        raise AssertionError("out-of-fold logistic vector has unscored rows")
    return oof


def build_scores(df: pl.DataFrame, y: np.ndarray, folds, trust: np.ndarray) -> dict:
    """Every score in the baseline table, keyed by name -> (values, is_probability_scale)."""
    pip = df["top_pip"].to_numpy().astype(float)
    zgap = df["z_gap"].to_numpy().astype(float)
    pip_sum = df["pip_sum"].to_numpy().astype(float)
    method = df["method"].to_numpy().astype(str)
    role = df["_split_role"].to_numpy().astype(str)

    sat = pip == 1.0
    flag = (~sat).astype(float)  # oriented so that larger == more trustworthy
    l_dec = np.array([L_DECLARED[m] for m in method], float)
    prox = -np.abs(pip_sum - l_dec)

    # Stratifier for the non-parametric combinations: isotonic fit inside each method x flag cell.
    meth_flag = np.char.add(method, np.where(sat, "|sat", "|unsat"))

    scores: dict[str, tuple[np.ndarray, bool]] = {
        "raw_top_pip": (pip, True),
        "z_gap_raw": (zgap, False),
        "iso_pip_fulltrain": (oof_isotonic_per_method(pip, y, method, folds), True),
        "iso_pip_caliso": (
            oof_isotonic_per_method(pip, y, method, folds, fit_mask=(role == "cal_iso")),
            True,
        ),
        "iso_zgap_fulltrain": (oof_isotonic_per_method(zgap, y, method, folds), True),
        "concord_trust_oof": (trust, True),
        "sat_flag_raw": (flag, False),
        "pip_sum_raw": (pip_sum, False),
        "pip_sum_prox_raw": (prox, False),
        "iso_sat_flag": (oof_isotonic_per_method(flag, y, method, folds), True),
        "iso_pip_sum": (oof_isotonic_per_method(pip_sum, y, method, folds), True),
        "iso_pip_sum_prox": (oof_isotonic_per_method(prox, y, method, folds), True),
        "iso_pip_by_satflag": (oof_isotonic_per_method(pip, y, meth_flag, folds), True),
        "iso_zgap_by_satflag": (oof_isotonic_per_method(zgap, y, meth_flag, folds), True),
    }

    onehot = np.column_stack([(method == m).astype(float) for m in sorted(set(method))])
    scores["logit_zgap_satflag"] = (
        oof_logistic(np.column_stack([zgap, flag, onehot]), y, folds),
        True,
    )
    scores["logit_zgap_satflag_pipsum"] = (
        oof_logistic(np.column_stack([zgap, flag, pip_sum, prox, onehot]), y, folds),
        True,
    )
    scores["logit_zgap_satflag_pipsum_pip"] = (
        oof_logistic(np.column_stack([zgap, flag, pip_sum, prox, pip, onehot]), y, folds),
        True,
    )
    return scores


def _row(s: np.ndarray, y: np.ndarray, is_prob: bool) -> dict:
    return {
        "auroc": auroc(s, y),
        "ece": ece(s, y) if is_prob else None,
        "brier": brier(s, y) if is_prob else None,
        "is_probability_scale": is_prob,
        "n_distinct_score_values": int(np.unique(s).size),
    }


def _by_method(s: np.ndarray, y: np.ndarray, method: np.ndarray, keep: np.ndarray) -> dict:
    out = {}
    for m in sorted(set(method.tolist())):
        mask = keep & (method == m)
        out[m] = {"n": int(mask.sum()), "auroc": auroc(s[mask], y[mask])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, default=Path("data/derived/trust_table.parquet"))
    ap.add_argument("--split", type=Path, default=Path("config/frozen_locus_split.json"))
    ap.add_argument(
        "--diagnostics", type=Path, default=Path("data/derived/per_run_diagnostics.parquet")
    )
    ap.add_argument("--out-dir", type=Path, default=Path("results/work"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    df, frozen = development_table(args.table, args.split)
    if df["ld_id"].n_unique() != 160:
        raise AssertionError("development table is not the frozen 160-locus partition")
    df = attach_pip_sum(df, args.diagnostics)

    methods = sorted(df["method"].unique().to_list())
    X, y, _cols, _marr = build_design(df, methods=methods)
    chrom = df["chrom"].to_numpy().astype(int)
    method = df["method"].to_numpy().astype(str)
    ld_id = df["ld_id"].to_numpy().astype(str)
    pip = df["top_pip"].to_numpy().astype(float)

    folds = chromosome_folds(chrom, n_splits=N_SPLITS)
    trust = oof_trust(X, y, chrom, folds, seed=TRUST_SEED)
    scores = build_scores(df, y, folds, trust)

    raw = scores["raw_top_pip"][0]
    a_raw = auroc(raw, y)
    a_trust = auroc(trust, y)
    trust_delta = a_trust - a_raw

    restrictions = {
        "unrestricted": np.ones(y.size, bool),
        "excl_pip_eq_1": pip != 1.0,
        "excl_pip_ge_099": pip < 0.99,
    }

    ladder, recovery, attribution, restricted = {}, {}, {}, {}
    for name, (s, is_prob) in scores.items():
        ladder[name] = _row(s, y, is_prob)
        d = ladder[name]["auroc"] - a_raw
        recovery[name] = {
            "delta_vs_raw_pip": d,
            "fraction_of_trust_delta_recovered": d / trust_delta if trust_delta else None,
        }
        if name != "raw_top_pip":
            attribution[name] = pair_block_decomposition(s, raw, y, pip == 1.0)
        restricted[name] = {}
        for rname, keep in restrictions.items():
            restricted[name][rname] = {
                "n": int(keep.sum()),
                "auroc": auroc(s[keep], y[keep]),
                "delta_vs_raw_pip": (
                    None
                    if auroc(s[keep], y[keep]) is None
                    else auroc(s[keep], y[keep]) - auroc(raw[keep], y[keep])
                ),
                "by_method": _by_method(s, y, method, keep),
            }

    # Use the same locus draws for both paired contrasts.
    contrasts = {}
    prob_names = [
        n for n, (_s, p) in scores.items() if p and n not in ("raw_top_pip", "concord_trust_oof")
    ]
    best_baseline = max(prob_names, key=lambda n: ladder[n]["auroc"])
    for rname, keep in restrictions.items():
        idx_keep = np.flatnonzero(keep)
        sub_ld = ld_id[idx_keep]

        def _delta(rows, _t=trust, _b=scores[best_baseline][0], _k=idx_keep):
            sel = _k[rows]
            at, ab = auroc(_t[sel], y[sel]), auroc(_b[sel], y[sel])
            return float("nan") if (at is None or ab is None) else at - ab

        def _delta_raw(rows, _t=trust, _b=raw, _k=idx_keep):
            sel = _k[rows]
            at, ab = auroc(_t[sel], y[sel]), auroc(_b[sel], y[sel])
            return float("nan") if (at is None or ab is None) else at - ab

        contrasts[rname] = {
            "trust_minus_best_flag_baseline": cluster_bootstrap_ci(
                _delta, sub_ld, n_boot=args.n_boot, seed=BOOT_SEED
            ),
            "trust_minus_raw_pip": cluster_bootstrap_ci(
                _delta_raw, sub_ld, n_boot=args.n_boot, seed=BOOT_SEED
            ),
        }

    result = {
        "scope": {
            "question": (
                "how much of the trust head's pooled AUROC advantage over raw top_pip is "
                "recoverable by a rule built on the saturation signal"
            ),
            "population": "frozen 160-locus development partition",
            "split_manifest_sha256": frozen["manifest_sha256"],
            "n_rows": int(df.height),
            "base_rate": float(y.mean()),
            "folds": "GroupKFold(n_splits=5) over chrom, deterministic",
            "trust_score": (
                "chromosome-disjoint OOF, head refit per fold on the full training chromosomes"
            ),
            "pip_sum_source": str(args.diagnostics),
            "L_declared": L_DECLARED,
            "saturation_definition": "top_pip == 1.0, exact float equality",
            "reference": {
                "auroc_raw_top_pip": a_raw,
                "auroc_concord_trust_oof": a_trust,
                "trust_delta": trust_delta,
            },
            "best_flag_baseline": best_baseline,
            "bootstrap": {"n_boot": args.n_boot, "seed": BOOT_SEED, "cluster": "ld_id"},
        },
        "ladder": ladder,
        "recovery_of_trust_advantage": recovery,
        "attribution_pip_eq_1": attribution,
        "restricted_populations": restricted,
        "locus_clustered_contrasts": contrasts,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "saturation_flag_baselines.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(f"-> {args.out_dir}/saturation_flag_baselines.json\n")

    print(
        f"{'score':<32} {'AUROC':>8} {'ECE':>8} {'d vs raw':>9} {'frac trust':>11} {'excl==1':>9}"
    )
    for name in scores:
        r, rec = ladder[name], recovery[name]
        e = f"{r['ece']:.4f}" if r["ece"] is not None else "  n/a  "
        f = (
            f"{rec['fraction_of_trust_delta_recovered']:+.3f}"
            if rec["fraction_of_trust_delta_recovered"] is not None
            else "   n/a"
        )
        x = restricted[name]["excl_pip_eq_1"]["delta_vs_raw_pip"]
        xs = f"{x:+.4f}" if x is not None else "   n/a"
        print(
            f"{name:<32} {r['auroc']:8.4f} {e:>8} {rec['delta_vs_raw_pip']:+9.4f} {f:>11} {xs:>9}"
        )

    print(f"\nbest flag-based baseline: {best_baseline}")
    for rname, c in contrasts.items():
        b = c["trust_minus_best_flag_baseline"]
        print(
            f"  {rname:<16} trust - {best_baseline}: {b['point']:+.4f} "
            f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] (locus-clustered, {b['n_clusters']} loci)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
