"""Compute pre-run diagnostics from aligned z-scores, allele frequencies and LD."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

# Two-sided genome-wide significance threshold at p = 5e-8.
GW_SIG_Z = 5.4513104
CHI2_1_MEDIAN = 0.4549363634837865          # median of chi-square_1 (for local lambda_GC)
DENTIST_LD_EXCLUDE = 0.95                    # |r| above which a variant is not DENTIST-S testable
DENTIST_P = 1e-4                             # outlier p-value threshold
_EPS = 1e-12


@dataclass(frozen=True)
class RFeatures:
    """R-only diagnostics for one (locus, tier), plus the per-variant LD-score vector for reuse."""
    values: dict          # {feature_name: float} subset of the allowlist that is R-only
    ldscore: np.ndarray   # per-variant LD-score (sum_k r_jk^2), reused by the τ² regression


def r_only_features(R: np.ndarray, locus_meta: dict, maf: np.ndarray) -> RFeatures:
    """Compute the R-only + block-level features for one (locus, tier).

    ``locus_meta`` supplies ``bp_start``/``bp_end`` for the span; ``maf`` is the fit-reference MAF
    (for ``frac_maf_lt_0_01``). The per-variant LD-score vector is returned for reuse by
    :func:`rep_features` (the S-LDSC τ² regression and ``ldscore_lead``).
    """
    R = np.asarray(R, dtype=float)
    p = int(R.shape[0])
    R2 = R * R
    ldscore = R2.sum(axis=1)                                   # includes self term r_jj^2 = 1

    # cond(R): symmetric PSD (build_R_used ridges it), so eigvalsh is real & ordered ascending.
    evals = np.linalg.eigvalsh(R)
    lam_max = float(evals[-1])
    lam_min = float(evals[0])
    cond = lam_max / lam_min if lam_min > _EPS else lam_max / _EPS

    # LD 4th moment: mean off-diagonal r^4 (diagonal r^4 == 1 is removed).
    if p > 1:
        r4_sum = float((R2 * R2).sum() - p)
        ld_4th = r4_sum / (p * (p - 1))
    else:
        ld_4th = float("nan")

    span_bp = float(locus_meta["bp_end"] - locus_meta["bp_start"])
    span_mb = max(span_bp / 1e6, _EPS)
    maf = np.asarray(maf, dtype=float)

    values = {
        "ld_condition_number": cond,
        "ld_4th_moment": ld_4th,
        "ldscore_mean": float(np.mean(ldscore)),
        "locus_span_bp": span_bp,
        "snp_density_per_mb": p / span_mb,
        "frac_maf_lt_0_01": float(np.mean(maf < 0.01)) if maf.size else float("nan"),
        "n_variants": float(p),
    }
    return RFeatures(values=values, ldscore=ldscore)


def _neglog10p_two_sided(absz: float) -> float:
    """-log10 of the two-sided normal p-value of |z|, robust for large |z| (uses log-sf)."""
    logsf = stats.norm.logsf(absz)                            # log Phi(-|z|)
    return float(-(math.log10(2.0) + logsf / math.log(10.0)))


def rep_features(
    z: np.ndarray,
    R: np.ndarray,
    maf: np.ndarray,
    n: float,
    rf: RFeatures,
    *,
    maf_sumstats: np.ndarray | None = None,
) -> dict:
    """Compute replicate diagnostics on the fitting panel, using aligned frequencies."""
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    p = z.size
    absz = np.abs(z)
    ldscore = rf.ldscore

    order = np.argsort(absz)[::-1]
    lead = int(order[0])
    lead_z = float(absz[lead])
    second_z = float(absz[order[1]]) if p > 1 else 0.0

    # S-LDSC-style proxy: regress z² on per-variant LD score.
    y = z * z
    x = ldscore
    xm, ym = float(np.mean(x)), float(np.mean(y))
    xvar = float(np.mean((x - xm) ** 2))
    if xvar > _EPS:
        slope = float(np.mean((x - xm) * (y - ym)) / xvar)
        intercept = ym - slope * xm
    else:
        slope, intercept = 0.0, ym
    h2_proxy = max(slope, 0.0) * p / max(n, _EPS)             # h² ≈ slope·M/N
    resid_var_scale = float(min(max(1.0 - h2_proxy, 0.0), 1.0))

    # DENTIST-S compares observed z with the lead-variant LD prediction.
    r_lead = R[:, lead]
    testable = np.abs(r_lead) <= DENTIST_LD_EXCLUDE
    testable[lead] = False
    if testable.any():
        rr = r_lead[testable]
        denom = np.sqrt(np.clip(1.0 - rr * rr, _EPS, None))
        resid = (z[testable] - rr * z[lead]) / denom
        dentist_max = float(np.max(np.abs(resid)))
        pvals = stats.chi2.sf(resid * resid, df=1)
        n_out = int(np.sum(pvals < DENTIST_P))
        frac_out = float(n_out / resid.size)
    else:
        dentist_max, n_out, frac_out = 0.0, 0, 0.0

    # Summarize off-diagonal |r| among the top 50 variants by |z|.
    k = min(50, p)
    top = order[:k]
    if k > 1:
        sub = np.abs(R[np.ix_(top, top)])
        iu = np.triu_indices(k, k=1)
        offd = sub[iu]
        purity_mean = float(np.mean(offd))
        purity_p90 = float(np.quantile(offd, 0.90))
    else:
        purity_mean, purity_p90 = float("nan"), float("nan")

    # Summarize |z| among variants with |r| >= 0.1 to the lead.
    in_ld = np.abs(r_lead) >= 0.1
    in_ld[lead] = False
    absz_ld = absz[in_ld]
    if absz_ld.size >= 3 and np.std(absz_ld) > _EPS:
        z_skew = float(stats.skew(absz_ld))
        z_kurt = float(stats.kurtosis(absz_ld))              # excess kurtosis
    else:
        z_skew, z_kurt = 0.0, 0.0

    # AF mismatch is computed only when a separate summary-statistics MAF is supplied.
    if maf_sumstats is not None:
        d = np.abs(np.asarray(maf_sumstats, float) - np.asarray(maf, float))
        af_max, af_med = float(np.max(d)), float(np.median(d))
        af_ks = float(stats.ks_2samp(np.asarray(maf_sumstats, float), np.asarray(maf, float)).statistic)
    else:
        af_max = af_med = af_ks = 0.0

    feats = {
        "lead_z": lead_z,
        "second_z": second_z,
        "z_gap": lead_z - second_z,
        "lead_neglog10p": _neglog10p_two_sided(lead_z),
        "n_gws": float(np.sum(absz > GW_SIG_Z)),
        "lambda_gc_local": float(np.median(y) / CHI2_1_MEDIAN),
        "z_abs_skew": z_skew,
        "z_abs_kurt": z_kurt,
        "tau2_inf_slope": slope,
        "ldsc_intercept": float(intercept),
        "resid_var_scale": resid_var_scale,
        "r_dentist_s_max": dentist_max,
        "n_dentist_outliers": float(n_out),
        "frac_dentist_outliers": frac_out,
        "ld_purity_mean_top50": purity_mean,
        "ld_purity_p90_top50": purity_p90,
        "ldscore_lead": float(ldscore[lead]),
        # degenerate-on-headline (retained for forward compat; see allowlist.DEGENERATE_ON_HEADLINE)
        "af_mismatch_max": af_max,
        "af_mismatch_median": af_med,
        "af_mismatch_ks": af_ks,
        "n_eff": float(n),
        "n_het": 0.0,
    }
    # merge the cached R-only + block features (constant across reps of this locus,tier)
    feats.update(rf.values)
    return feats
