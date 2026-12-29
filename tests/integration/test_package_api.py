from __future__ import annotations

import numpy as np
import pytest

concord = pytest.importorskip("concord")
from concord.features_api import compute_features, model_features  # noqa: E402
from concord.models import Estimate, load_resolve, load_trust  # noqa: E402

ARTIFACTS_PRESENT = concord.models.TRUST_ARTIFACT.exists() and concord.models.RESOLVE_ARTIFACT.exists()
needs_artifacts = pytest.mark.skipif(not ARTIFACTS_PRESENT,
                                     reason="run `python -m concord.train_artifacts` first")


def _synthetic_locus(seed: int, lead_z: float | None, p: int = 70):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(p, p))
    R = np.corrcoef(A @ A.T)
    maf = rng.uniform(0.05, 0.5, size=p)
    z = rng.normal(size=p)
    if lead_z is not None:
        z[p // 2] = lead_z
    return concord.Locus.from_arrays(z, R, maf, n=300_000, chrom=1,
                                     bp_start=1_000_000, bp_end=4_000_000)


def test_version_and_public_api():
    assert isinstance(concord.__version__, str) and concord.__version__
    for name in ("Locus", "run", "resolve_locus", "Estimate", "RunResult", "MethodRun"):
        assert hasattr(concord, name)


def test_cli_subcommand_help_renders():
    from concord.cli import main

    for command in ("run", "train", "verify"):
        with pytest.raises(SystemExit) as exc:
            main([command, "--help"])
        assert exc.value.code == 0


def test_locus_validates_shapes():
    p = 10
    R = np.eye(p)
    maf = np.full(p, 0.2)
    concord.Locus.from_arrays(np.zeros(p), R, maf, n=1000)            # ok
    with pytest.raises(ValueError):
        concord.Locus.from_arrays(np.zeros(p), np.eye(p + 1), maf, n=1000)   # R/z mismatch
    with pytest.raises(ValueError):
        concord.Locus.from_arrays(np.zeros(p), R, maf, n=0)           # bad N


def test_from_sumstats_estimates_n_and_folds_maf():
    p = 12
    rng = np.random.default_rng(3)
    beta = rng.normal(size=p) * 0.01
    se = np.full(p, 0.01)
    af = np.linspace(0.1, 0.9, p)                                    # >0.5 should fold to MAF
    R = np.eye(p)
    loc = concord.Locus.from_sumstats({"beta": beta, "se": se, "af": af}, R)
    assert loc.n_variants == p
    assert loc.n > 0 and np.isfinite(loc.n)
    assert np.all(loc.maf <= 0.5 + 1e-9)
    assert np.allclose(loc.z, beta / se)


def test_compute_features_is_version_pinned_and_finite():
    feats = compute_features(_synthetic_locus(0, lead_z=8.0))
    assert set(feats) == set(model_features())
    assert all(np.isfinite(v) for v in feats.values())


@needs_artifacts
def test_heads_load_and_match_manifest():
    import json
    tr, rv = load_trust(), load_resolve()
    assert set(tr.methods) == {"susie_rss", "susie_inf", "rsparsepro"}
    assert tr.methods == sorted(tr.methods)                          # design one-hot order is sorted
    assert len(rv.feature_names) == 17
    manifest = json.loads(concord.models.MANIFEST.read_text())
    assert manifest["allowlist_version"] == "m3.v1"
    assert manifest["concord_trust"]["n_design_columns"] == len(tr.columns)


@needs_artifacts
def test_estimate_band_and_range():
    feats = compute_features(_synthetic_locus(0, lead_z=8.0))
    est = load_resolve().score(feats)
    assert isinstance(est, Estimate)
    assert 0.0 <= est.value <= 1.0
    assert isinstance(est.contains_zero, bool) and isinstance(est.contains_one, bool)
    assert est.band in {"confident-yes", "confident-no", "ambiguous", "empty-set"}


def test_estimate_distinguishes_ambiguous_from_empty_set():
    ambiguous = Estimate(value=0.5, alpha=0.2, contains_zero=True, contains_one=True)
    empty = Estimate(value=0.5, alpha=0.2, contains_zero=False, contains_one=False)
    assert ambiguous.band == "ambiguous"
    assert empty.band == "empty-set"


@needs_artifacts
def test_trust_score_requires_known_method_and_is_calibrated():
    feats = compute_features(_synthetic_locus(0, lead_z=8.0))
    tr = load_trust()
    est = tr.score(feats, "susie_inf", top_pip=0.9)
    assert 0.0 <= est.value <= 1.0
    with pytest.raises(ValueError):
        tr.score(feats, "not_a_method", top_pip=0.5)


@needs_artifacts
def test_resolvability_orders_signal_above_null():
    null = concord.resolve_locus(_synthetic_locus(7, lead_z=None))
    sig = concord.resolve_locus(_synthetic_locus(7, lead_z=10.0))
    assert sig.value >= null.value                                   # a strong lead is more resolvable


@needs_artifacts
def test_run_pipeline_with_python_methods():
    pytest.importorskip("concord.methods.susie_inf")
    pytest.importorskip("concord.methods.rsparsepro")
    locus = _synthetic_locus(0, lead_z=9.0)
    result = concord.run(locus, methods=["susie_inf", "rsparsepro"])
    assert 0.0 <= result.resolvability.value <= 1.0
    for m in ("susie_inf", "rsparsepro"):
        mr = result.methods[m]
        if mr.ok:
            assert 0.0 <= result.trust_score(m).value <= 1.0
            assert 0.0 <= mr.top_pip <= 1.0
    # at least the resolvability path must always be populated
    assert result.calibrated_pips or any(not r.ok for r in result.methods.values())


def test_non_converged_fit_has_no_score(monkeypatch):
    from types import SimpleNamespace
    from concord.methods import susie_inf

    def nonconverged(*args, **kwargs):
        return SimpleNamespace(status="non_converged", pip=np.array([1.0]), credible_sets=[],
                               converged=False)

    monkeypatch.setattr(susie_inf, "run", nonconverged)
    run = concord.run(_synthetic_locus(0, lead_z=9), methods=["susie_inf"]).methods["susie_inf"]
    assert not run.ok
    assert "non_converged" in run.error
    assert run.trust is None and run.two_cell is None


def test_susie_inf_with_packaged_scores():
    from conftest_methods import make_locus, simulate, N
    R, maf, root = make_locus("easy")
    sim = simulate(R, maf, root, K=1, beta=0.20, rep=0)
    locus = concord.Locus.from_arrays(sim.z, R, maf, n=N, chrom=1, bp_start=100, bp_end=3000)
    result = concord.run(locus, methods=["susie_inf"])
    run = result.methods["susie_inf"]
    assert run.ok, run.error
    assert run.two_cell == concord.recalibrate("susie_inf", run.top_pip)
    assert 0 <= run.trust.value <= 1


def test_modified_model_is_rejected_before_deserialization(tmp_path):
    from concord.models import _require

    model = tmp_path / "concord_trust.joblib"
    model.write_bytes(b"incomplete download")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _require(model)
