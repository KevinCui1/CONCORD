"""Generate summary statistics with R_gen and fit methods with R_fit. The matched tier shares one matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from concord.harness.cell import Cell
from concord.harness.dgp_version import (DEFAULT_NORM_CAP, DGP_V1, DGP_V2, EFFECT_MODEL_V2,
                                 VG_TARGET, validate_dgp_version)
from concord.harness.gates import CS_COVERAGE_LEVEL, cs_union_indices
from concord.harness.placement import NEUTRAL
from concord.harness.rss_simulate import SimResult, simulate_rss
from concord.harness.seeds import (BIT_GENERATOR, SEED_CONTRACT_VERSION, SUBSTREAMS, derive_seed,
                           logical_seed_string, substream_generators)
from concord.methods import rsparsepro, susie_inf, susie_rss
from concord.methods.base import STATUS_ERROR, FineMapResult

# Numerical-failure exception family: a fine-mapper breaking down under out-of-sample LD (e.g.
# susie_inf's method-of-moments solve hitting a non-finite system on a near-singular OOS reference)
# is recorded as STATUS_ERROR rather than aborting the harness. Structural programming errors are
# not caught here and propagate to the caller.
_NUMERICAL_FAILURES = (np.linalg.LinAlgError, ValueError, FloatingPointError,
                       ZeroDivisionError, OverflowError, RuntimeError)

METHODS = {"susie_rss": susie_rss, "susie_inf": susie_inf, "rsparsepro": rsparsepro}

# Genome-wide significance lead-|z| threshold for the winner's-curse factor (p<5e-8, two-sided).
GW_SIG_Z = 5.4513104

# LD-reference tiers. The two out-of-sample tiers require an external ``R_fit``.
LD_TIER_IN_SAMPLE = "in_sample"
LD_TIER_1000G_EUR = "1000g_eur"
LD_TIER_1000G_MIXED = "1000g_mixed"
LD_TIERS = (LD_TIER_IN_SAMPLE, LD_TIER_1000G_EUR, LD_TIER_1000G_MIXED)


@dataclass(frozen=True)
class StressSpec:
    """The non-default knobs of one headline stress cell (LD tier x tau2_factor).

    ``tau2_factor`` is one of {0, 0.5, 2, 5}; the per-locus tau2 passed to the
    generator is ``tau2_factor / M`` (M = n_variants), computed by :mod:`harness.stress_grid`.
    """

    ld_tier: str
    tau2_factor: float


def run_stress_replicate(
    cell: Cell,
    R_gen: np.ndarray,
    R_fit: np.ndarray,
    maf_gen: np.ndarray,
    maf_fit: np.ndarray,
    rep_id: int,
    *,
    sqrt_cov_gen=None,
    methods=METHODS,
    v2_r_validated: bool = False,
) -> tuple[SimResult, dict[str, FineMapResult]]:
    """Simulate with R_gen and fit all methods with R_fit. The v1 path retains the original single random stream."""
    man = cell.manifest()
    if cell.dgp_version == DGP_V2:
        seed_fields = dict(
            base_seed=cell.base_seed, dgp_version=cell.dgp_version,
            run_type=str(man["run_type"]), locus_id=cell.ld_id, K=cell.K,
            placement=cell.placement, ld_tier=str(man.get("ld_tier", "in_sample")),
            tau2=cell.tau2, rep=rep_id, purpose=str(man["purpose"]),
        )
        subs = substream_generators(**seed_fields)
        sim = simulate_rss(
            R_gen, maf_gen, cell.n_samples, cell.K, cell.beta, cell.tau2, subs["stress"],
            regime=cell.regime, dgp_version=DGP_V2, vg_target=float(man["vg_target"]),
            norm_cap=float(man["norm_cap"]),
            rng_placement=subs["placement"], rng_effects=subs["effects"],
            rng_noise=subs["noise"], rng_background=subs["background"],
            _sqrt_cov=sqrt_cov_gen,
            _v2_R_validated=v2_r_validated,
        )
        sim.diag.update({
            "effect_model": str(man["effect_model"]),
            "logical_seed": logical_seed_string(**seed_fields),
            "seed_contract_version": SEED_CONTRACT_VERSION,
            "bit_generator": BIT_GENERATOR,
            "named_substreams": list(SUBSTREAMS),
            "base_seed": int(cell.base_seed), "run_type": str(man["run_type"]),
            "run_namespace": str(man["run_type"]), "purpose": str(man["purpose"]),
            "locus_id": str(cell.ld_id), "placement": str(cell.placement),
            "ld_tier": str(man["ld_tier"]), "tau2": float(cell.tau2), "rep": int(rep_id),
        })
    else:
        seed = derive_seed(cell.base_seed, cell.hash, rep_id)
        rng = np.random.default_rng(seed)
        sim = simulate_rss(R_gen, maf_gen, cell.n_samples, cell.K, cell.beta, cell.tau2, rng,
                           regime=cell.regime, _sqrt_cov=sqrt_cov_gen)
    results: dict[str, FineMapResult] = {}
    for name, mod in methods.items():
        try:
            results[name] = mod.run(sim.z, R_fit, n=float(cell.n_samples), maf=maf_fit)
        except _NUMERICAL_FAILURES as e:
            results[name] = FineMapResult(
                method=name, pip=np.zeros(sim.z.shape[0]), credible_sets=[],
                converged=False, status=STATUS_ERROR,
                extra={"error": f"{type(e).__name__}: {e}"})
    return sim, results


def make_stress_cell(
    spec: StressSpec,
    locus_prefix: str,
    R_gen: np.ndarray,
    *,
    K: int,
    beta: float,
    n_samples: int,
    base_seed: int,
    r_fit_sha256: str,
    regime: str = NEUTRAL,
    dgp_version: str = DGP_V1,
    vg_target: float = VG_TARGET,
    norm_cap: float = DEFAULT_NORM_CAP,
    effect_model: str = EFFECT_MODEL_V2,
    run_type: str = "M2_multicausal",
    purpose: str = "core",
    campaign_sha256: str | None = None,
    bundle_sha256: str | None = None,
) -> Cell:
    """Build the content-addressed :class:`Cell` for one headline stress cell.

    The manifest carries the stress knobs (``ld_tier``, ``tau2_factor``) AND the fit-reference
    hash (``r_fit_sha256``) so two cells that differ only in the OOS reference are distinct
    content addresses.  ``tau2`` is the already-scaled per-locus value (= tau2_factor / M).

    ``dgp_version`` selects the effect model. ``DGP_V1`` (default) writes NO extra key, so legacy
    cells keep their exact content address; ``DGP_V2`` records ``dgp_version`` in ``extra`` so the
    multi-causal cells are a distinct, non-colliding stratum on disk.
    """
    validate_dgp_version(dgp_version)
    p = int(np.asarray(R_gen).shape[0])
    tau2 = float(spec.tau2_factor) / p
    from concord.harness.rused import r_used_hash
    extra = {
        "phase": "M2_stress",
        "ld_tier": spec.ld_tier,
        "tau2_factor": float(spec.tau2_factor),
        "r_gen_sha256": r_used_hash(R_gen),
        "r_fit_sha256": r_fit_sha256,
    }
    if dgp_version != DGP_V1:
        extra.update({
            "dgp_version": dgp_version,
            "effect_model": str(effect_model),
            "vg_target": float(vg_target),
            "norm_cap": float(norm_cap),
            "placement": str(regime),
            "run_type": str(run_type),
            "purpose": str(purpose),
        })
        if campaign_sha256 is not None:
            extra["campaign_sha256"] = str(campaign_sha256)
        if bundle_sha256 is not None:
            extra["bundle_sha256"] = str(bundle_sha256)
    return Cell(
        regime=regime, K=int(K), beta=float(beta), tau2=tau2,
        n_samples=int(n_samples), n_variants=p, base_seed=int(base_seed),
        ld_id=locus_prefix,
        extra=extra,
    )


def coverage_and_high_pip(result: FineMapResult, causal_idx, *, pip_level: float = 0.9):
    """Return credible-set coverage and counts of high-PIP calls and false calls."""
    causal = set(int(i) for i in np.asarray(causal_idx).ravel())
    covered = bool(cs_union_indices(result, CS_COVERAGE_LEVEL) & causal) if causal else False
    pip = np.asarray(result.pip, dtype=float)
    high = np.flatnonzero(pip >= pip_level)
    n_false = int(sum(1 for i in high.tolist() if i not in causal))
    return covered, int(high.size), n_false


def af_shifted_maf(maf: np.ndarray, rng: np.random.Generator, *, shift: float = 0.05) -> np.ndarray:
    """Shift fitting frequencies by random signs and clip them to [1e-4, 0.5]."""
    maf = np.asarray(maf, dtype=float)
    signs = rng.choice((-1.0, 1.0), size=maf.shape)
    return np.clip(maf + signs * float(shift), 1e-4, 0.5)


def apply_missingness(
    z: np.ndarray, R: np.ndarray, maf: np.ndarray, causal_idx,
    rng: np.random.Generator, *, drop_frac: float = 0.05, p_drop_causal: float = 0.2,
):
    """Drop variants from all inputs and remap causal indices into the retained order."""
    p = z.shape[0]
    causal = set(int(i) for i in np.asarray(causal_idx).ravel())
    drop = set()
    for c in causal:
        if rng.random() < p_drop_causal:
            drop.add(c)
    n_target = int(round(drop_frac * p))
    noncausal = [i for i in range(p) if i not in causal]
    rng.shuffle(noncausal)
    for i in noncausal:
        if len(drop) >= n_target:
            break
        drop.add(i)
    keep = np.array([i for i in range(p) if i not in drop], dtype=int)
    remap = {old: new for new, old in enumerate(keep.tolist())}
    causal2 = np.array(sorted(remap[c] for c in causal if c in remap), dtype=int)
    z2 = z[keep]
    R2 = R[np.ix_(keep, keep)]
    maf2 = maf[keep]
    return keep, z2, R2, maf2, causal2


def ascertain_winners_curse(
    sim_fn, rng: np.random.Generator, *, z_thresh: float = GW_SIG_Z, max_tries: int = 200,
):
    """ factor 5: keep only replicates whose lead |z| clears genome-wide significance.

    ``sim_fn(rng)`` must return a :class:`SimResult`.  Re-draws until ``max(|z|) >= z_thresh``
    (the winner's-curse ascertainment) or ``max_tries`` is reached; returns ``(SimResult, n_tries)``.
    Raising the count is itself information (a cell that rarely ascertains is a finding).
    """
    last = None
    for t in range(1, max_tries + 1):
        last = sim_fn(rng)
        if float(np.max(np.abs(last.z))) >= z_thresh:
            return last, t
    return last, max_tries


def n_heterogeneity_vector(
    p: int, base_n: float, rng: np.random.Generator, *, mix=(0.5, 1.0, 2.0),
) -> np.ndarray:
    """ factor 6: a per-variant N vector emulating mixed-N meta-analysis {0.5x,1x,2x}.

    Each variant is assigned one of the ``mix`` multiples of ``base_n`` uniformly at random.
    ``simulate_rss`` already accepts a length-p N vector, so this plugs in with no core change.
    """
    mult = rng.choice(np.asarray(mix, dtype=float), size=int(p))
    return mult * float(base_n)


def synthetic_oos_reference(R_gen: np.ndarray, rng: np.random.Generator, *,
 strength: float = 0.15) -> np.ndarray:
 """Create a synthetic mismatched reference for tests."""
 from concord.harness.rused import build_R_used
 p = R_gen.shape[0]
 A = rng.standard_normal((p, max(2, p // 2)))
 noise = A @ A.T
 noise /= np.median(np.diag(noise)) or 1.0
 mixed = (1.0 - strength) * np.asarray(R_gen, float) + strength * noise
 return build_R_used(mixed)
