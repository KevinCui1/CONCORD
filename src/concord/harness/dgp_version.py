"""The single-causal simulation uses a fixed positive effect. Multi-causal effects have random signs and fixed total genetic variance."""

from __future__ import annotations

DGP_V1 = "v1"
DGP_V2 = "v2"
DGP_VERSIONS = (DGP_V1, DGP_V2)
DEFAULT_DGP_VERSION = DGP_V1

# Expected causal z of 8 at N = 100,000 sets the variance target for every K.
BETA_ANCHOR_K1 = 0.02529822128134703

# Constant total causal-signal variance bᵀ R_CC b that DGP_V2 holds fixed across K.
VG_TARGET = BETA_ANCHOR_K1 ** 2

# Limit effect inflation when opposing causal effects cancel in high LD.
DEFAULT_NORM_CAP = 4.0

# Name persisted in every v2 cell/replicate so future effect-model changes cannot collide with this
# campaign or be mistaken for the constant-total-variance random-sign model.
EFFECT_MODEL_V2 = "constant_total_variance_random_sign"


def validate_dgp_version(dgp_version: str) -> str:
    """Return ``dgp_version`` if recognized, else raise ``ValueError``."""
    if dgp_version not in DGP_VERSIONS:
        raise ValueError(f"unknown dgp_version {dgp_version!r}; expected one of {DGP_VERSIONS}")
    return dgp_version
