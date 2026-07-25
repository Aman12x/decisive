"""The diagnostic-plot layer (ROADMAP M1.2).

Smoke tests on a non-interactive backend: the figures must build without error,
carry the right structure, and reflect the verdict's color. We assert the plot
*renders*; visual quality is verified by eye, not asserted here.
"""

import matplotlib
matplotlib.use("Agg")  # headless: no display required
import matplotlib.pyplot as plt
import pytest

from decisive import analyze
from decisive.datasets import make_did
from decisive.plotting import _TRUST_COLOR
from decisive.result import AssumptionCheck, ExperimentResult


def _did_result(**kw):
    df = make_did(noise_sd=0.5, **kw)
    return analyze(df, treatment="treated", outcome="y", time="period",
                   unit="unit", post="post", min_effect=0.5)


def test_did_result_carries_plot_artifacts():
    r = _did_result(true_effect=3.0, parallel_trends=True, seed=1)
    art = r.artifacts
    assert art is not None and art["kind"] == "did"
    for key in ("treated_means", "control_means", "permutation_null",
                "intervention_time", "pre_trend", "ci"):
        assert key in art
    assert len(art["permutation_null"]) > 0


def test_did_plot_builds_three_panels():
    r = _did_result(true_effect=3.0, parallel_trends=True, seed=1)
    fig = r.plot()
    try:
        assert len(fig.axes) == 3
        # suptitle colored by trust (green for strong)
        assert fig._suptitle.get_color() == _TRUST_COLOR["strong"]
    finally:
        plt.close(fig)


def test_broken_plot_uses_unreliable_color():
    r = _did_result(true_effect=3.0, parallel_trends=False, trend_violation=0.6, seed=1)
    assert r.trust == "unreliable"
    fig = r.plot()
    try:
        assert fig._suptitle.get_color() == _TRUST_COLOR["unreliable"]
    finally:
        plt.close(fig)


def test_fallback_plot_for_result_without_artifacts():
    r = ExperimentResult.build(
        effect=1.0, ci=(0.5, 1.5), ci_level=0.95, p_value=0.01,
        design="synthetic-control", method="sc", n_used=10,
        assumptions=[AssumptionCheck(name="x", passed=True, severity="warn", detail="d")],
    )
    fig = r.plot()
    try:
        assert len(fig.axes) == 1  # single effect+CI panel
    finally:
        plt.close(fig)
