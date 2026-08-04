"""Verdict logic (docs/design.md §6) — the §3.1 inversion is the personality."""

from decisive.result import (
    AssumptionCheck,
    ExperimentResult,
    derive_recommendation,
    derive_trust,
)


def _check(passed, severity):
    return AssumptionCheck(name="x", passed=passed, severity=severity, detail="d")


def test_all_pass_is_strong():
    assert derive_trust([_check(True, "block"), _check(True, "warn")]) == "strong"


def test_soft_failure_drops_to_moderate():
    assert derive_trust([_check(True, "block"), _check(False, "warn")]) == "moderate"


def test_blocking_failure_is_unreliable():
    assert derive_trust([_check(False, "block"), _check(True, "warn")]) == "unreliable"


def test_significant_pvalue_cannot_launder_a_blocking_failure():
    """The core inversion: a clean effect + failing block check -> unreliable."""
    r = ExperimentResult.build(
        effect=5.0,
        ci=(4.0, 6.0),  # nowhere near zero — would look "significant"
        ci_level=0.95,
        p_value=0.0001,
        design="difference-in-differences",
        method="did",
        n_used=100,
        assumptions=[_check(False, "block")],
    )
    assert r.trust == "unreliable"
    assert r.recommendation == "inconclusive_run_a_real_test"
    assert "plan/holdout" in r.summary()


def test_unreliable_never_returns_ship_or_kill():
    assert derive_recommendation("unreliable", 5.0, (4.0, 6.0)) == (
        "inconclusive_run_a_real_test"
    )
    assert derive_recommendation("descriptive_only", 5.0, (4.0, 6.0)) == (
        "inconclusive_run_a_real_test"
    )


def test_ship_gate_uses_ci_and_threshold_not_pvalue():
    # strong trust, CI clears threshold -> ship
    assert derive_recommendation("strong", 4.0, (2.0, 6.0), min_effect=1.0) == "ship"
    # strong trust, CI straddles threshold -> inconclusive
    assert derive_recommendation("strong", 4.0, (0.5, 6.0), min_effect=1.0) == (
        "inconclusive_run_a_real_test"
    )
    # strong trust, CI below zero -> kill
    assert derive_recommendation("strong", -4.0, (-6.0, -2.0)) == "kill"


def test_descriptive_only_flag_forces_descriptive_trust():
    r = ExperimentResult.build(
        effect=1.0,
        ci=(0.5, 1.5),
        ci_level=0.95,
        p_value=None,
        design="clustering",
        method="kmeans",
        n_used=50,
        assumptions=[],
        descriptive_only=True,
    )
    assert r.trust == "descriptive_only"
    assert r.recommendation == "inconclusive_run_a_real_test"
