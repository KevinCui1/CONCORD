"""concord-pick label logic: recorded utility, constraints, tie-break, abstain."""

from __future__ import annotations

from concord.selector import labels as L

UTIL = {"fdp_max": 0.05, "coverage_min": 0.90, "recovery_margin": 0.03014025803536778}


def _m(power, coverage, fdp, cs_size=10.0, runtime=1.0):
    return {"power": power, "coverage": coverage, "fdp": fdp, "cs_size": cs_size, "runtime": runtime}


def test_configured_utility_parses_constraint_bounds_not_incidental_numbers():
    u = L.configured_utility()
    assert u["fdp_max"] == 0.05            # NOT 0.9 (from "PIP >= 0.9") nor 95 (from "95%-CS")
    assert u["coverage_min"] == 0.90
    assert abs(u["recovery_margin"] - 0.03014025803536778) < 1e-12


def test_primary_label_picks_highest_power_among_qualifying():
    met = {"rsparsepro": _m(0.2, 0.95, 0.0),
           "susie_inf": _m(0.5, 0.95, 0.0),
           "susie_rss": _m(0.4, 0.95, 0.0)}
    assert L.primary_label(met, UTIL) == "susie_inf"


def test_abstain_when_no_method_meets_both_constraints():
    met = {"rsparsepro": _m(0.9, 0.80, 0.0),    # coverage too low
           "susie_inf": _m(0.9, 0.99, 0.20),    # fdp too high
           "susie_rss": _m(0.9, 0.85, 0.10)}    # both fail
    assert L.primary_label(met, UTIL) == L.ABSTAIN


def test_tiebreak_within_margin_prefers_smaller_cs_then_runtime_then_alpha():
    # powers within recovery_margin (0.0301) ⇒ decided by cs_size
    met = {"rsparsepro": _m(0.50, 0.95, 0.0, cs_size=30.0),
           "susie_inf": _m(0.49, 0.95, 0.0, cs_size=5.0),
           "susie_rss": _m(0.48, 0.95, 0.0, cs_size=50.0)}
    assert L.primary_label(met, UTIL) == "susie_inf"     # smallest CS despite not-highest power


def test_coverage_constrained_maximizes_coverage_under_fdp_ceiling():
    met = {"rsparsepro": _m(0.9, 0.92, 0.0),
           "susie_inf": _m(0.1, 0.999, 0.0),
           "susie_rss": _m(0.9, 0.95, 0.20)}             # excluded: fdp>0.05
    assert L.coverage_constrained_label(met, UTIL) == "susie_inf"


def test_fdp_constrained_minimizes_fdp_above_recovery_floor():
    met = {"rsparsepro": _m(0.50, 0.95, 0.04),
           "susie_inf": _m(0.50, 0.95, 0.01),
           "susie_rss": _m(0.001, 0.95, 0.0)}            # below recovery floor ⇒ excluded
    assert L.fdp_constrained_label(met, UTIL) == "susie_inf"


def test_pareto_front_excludes_dominated_methods():
    met = {"rsparsepro": _m(0.5, 0.95, 0.01, cs_size=10.0),   # best on all ⇒ dominates susie_rss
           "susie_inf": _m(0.4, 0.99, 0.02, cs_size=8.0),     # non-dominated (best coverage/cs)
           "susie_rss": _m(0.3, 0.90, 0.05, cs_size=20.0)}    # dominated by rsparsepro
    front = set(L.pareto_front(met))
    assert "rsparsepro" in front and "susie_inf" in front
    assert "susie_rss" not in front
