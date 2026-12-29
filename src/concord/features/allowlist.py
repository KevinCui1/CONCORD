"""Specify which diagnostics may enter each model before and after fine-mapping."""

from __future__ import annotations

# Changes require a new version and updated feature-table provenance.
ALLOWLIST_VERSION = "m3.v1"

# Names are the exact model inputs. ``DEGENERATE_ON_HEADLINE`` marks computable features that are
# nearly constant on the 12-cell benchmark so evaluators can drop zero-variance columns explicitly.

# z-/p-based signal-strength features (sumstats only).
_Z_FEATURES = (
    "lead_z",              # max |z| in the locus
    "second_z",            # 2nd largest |z|
    "z_gap",               # lead_z - second_z
    "lead_neglog10p",      # -log10 two-sided p of the lead |z| (robust large-z asymptotic)
    "n_gws",               # # variants with |z| > genome-wide-significant threshold (p<5e-8)
    "lambda_gc_local",     # median(z^2)/0.4549 within the locus
    "z_abs_skew",          # skewness of |z| among variants in LD (|r_lead|>=0.1) with the lead
    "z_abs_kurt",          # excess kurtosis of |z| among the same in-LD set (SHAPE feature)
)

# Infinitesimal-background / heritability proxies (S-LDSC-style, computed independently of any
# fine-mapper. NOT any method's in-model τ²).
_TAU2_FEATURES = (
    "tau2_inf_slope",      # OLS slope of z^2 on per-variant LD-score (∝ N·h²/M; tracks the τ² axis)
    "ldsc_intercept",      # OLS intercept (confounding/inflation proxy)
    "resid_var_scale",     # 1 - local-h² proxy (Denault-style residual-variance scale check)
)

# DENTIST / SLALOM LD-outlier features (z vs the LD reference R_fit).
_DENTIST_FEATURES = (
    "r_dentist_s_max",        # max |z_j - r_{j,lead} z_lead| / sqrt(1 - r^2)   (DENTIST-S)
    "n_dentist_outliers",     # # variants with DENTIST-S p < 1e-4
    "frac_dentist_outliers",  # fraction of variants with DENTIST-S p < 1e-4
)

# LD-structure features (functions of the reference matrix R_fit).
_LD_FEATURES = (
    "ld_purity_mean_top50",   # mean off-diagonal |r| among the top-50 variants ranked by |z|
    "ld_purity_p90_top50",    # 90th-percentile off-diagonal |r| among the same top-50
    "ldscore_lead",           # LD-score (sum r^2) at the lead variant
    "ldscore_mean",           # mean per-variant LD-score
    "ld_condition_number",    # cond(R_fit) = lambda_max / lambda_min(+floor)
    "ld_4th_moment",          # mean off-diagonal r^4 (Yengo-style LD 4th moment)
)

# Block-level structural features.
_BLOCK_FEATURES = (
    "locus_span_bp",          # bp span of the locus window
    "snp_density_per_mb",     # n_variants / span(Mb)
    "frac_maf_lt_0_01",       # fraction of variants with MAF < 0.01
    "n_variants",             # locus size in SNPs
)

# Features that are degenerate (≈constant / undefined-by-design) on the M2 HEADLINE grid because
# the four binary stress factors were not run: AF mismatch was never induced
# (the OOS references store no MAF, so fit-MAF == gen-MAF) and N is homogeneous (single per-locus N).
# Retained for forward compatibility; the build flags them and analyses drop zero-variance columns.
_DEGENERATE_FEATURES = (
    "af_mismatch_max",        # max |MAF_sumstats - MAF_LDref|      (≈0 on headline grid)
    "af_mismatch_median",     # median |MAF_sumstats - MAF_LDref|   (≈0)
    "af_mismatch_ks",         # KS stat between the two MAF dists    (≈0)
    "n_eff",                  # effective N (constant on headline grid)
    "n_het",                  # IQR/median of per-SNP N (0; single N per locus)
)

DEGENERATE_ON_HEADLINE = frozenset(_DEGENERATE_FEATURES)

ALLOWLIST = frozenset(
    _Z_FEATURES + _TAU2_FEATURES + _DENTIST_FEATURES + _LD_FEATURES
    + _BLOCK_FEATURES + _DEGENERATE_FEATURES
)

# Substrings that mark a post-fine-mapping (leaky) quantity. No allowlisted feature name may contain
# any of these; the diagnostics module also structurally cannot see method output.
LEAKY_SUBSTRINGS = (
    "pip", "_cs", "cs_", "credible", "elbo", "posterior", "_lfsr", "alpha_lcs",
    "susie", "finemap", "carma", "rsparsepro", "sbayes", "h2d2",  # any method-output-derived name
)

# Exclude grouping and outcome columns to prevent label leakage.
METADATA_COLUMNS = frozenset({
    "ld_id", "chrom", "ld_tier", "tau2_factor", "cell_hash", "n_reps_used", "allowlist_version",
    "K", "placement", "regime", "dgp_version",
})

# Apply extra exclusions if a method contributes internal diagnostics.
PER_METHOD_MASK: dict[str, frozenset] = {
    "susie_rss": frozenset(),
    "susie_inf": frozenset(),
    "rsparsepro": frozenset(),
}


def features_for_method(method: str) -> list[str]:
    """Return the allowlisted feature names usable when scoring ``method`` (allowlist minus its mask).

    Deterministic (sorted) ordering so model inputs are reproducible. Raises on an unknown method so
    a typo cannot silently bypass the mask.
    """
    if method not in PER_METHOD_MASK:
        raise KeyError(f"unknown method {method!r}; known: {sorted(PER_METHOD_MASK)}")
    return sorted(ALLOWLIST - PER_METHOD_MASK[method])


def model_features() -> list[str]:
    """The full, deterministic model-feature ordering for the multiclass selector (whole allowlist)."""
    return sorted(ALLOWLIST)


def assert_no_leaky_names() -> None:
    """Assert no allowlisted feature name contains a leaky substring (CI guard)."""
    bad = {f for f in ALLOWLIST for s in LEAKY_SUBSTRINGS if s in f.lower()}
    if bad:
        raise AssertionError(f"allowlisted features contain leaky substrings: {sorted(bad)}")


# Fail fast at import if the allowlist is ever edited into an inconsistent state.
assert_no_leaky_names()
assert not (ALLOWLIST & METADATA_COLUMNS), "metadata columns must not appear in the feature allowlist"
