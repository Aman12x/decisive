"""Interrupted time series end-to-end (ROADMAP M2).

Guards: the router reaches ITS with no treatment column, the estimator is
unbiased with near-nominal Prais-Winsten coverage, the pre-trend-curvature
block fires (the ITS teaching loop), and ITS never claims more than moderate
trust (no control group).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from decisive import analyze
from decisive.datasets import make_its
from decisive.design import detect
from decisive.plotting import _TRUST_COLOR
from decisive.tier1_observational import its as its_mod


# --------------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------------- #
def test_detect_reaches_its_without_treatment():
    df = make_its(seed=0)
    assert detect.detect_design(df, outcome="y", time="period") == "its"


def test_router_dispatches_single_series_to_its():
    df = make_its(true_effect=2.0, seed=0)
    r = analyze(df, outcome="y", time="period", post="post")
    assert r.design == "interrupted-time-series"
    assert r.method == "its_segmented_prais_winsten"


# --------------------------------------------------------------------------- #
# the ITS teaching loop
# --------------------------------------------------------------------------- #
def test_clean_its_is_moderate_never_strong():
    df = make_its(true_effect=2.0, curvature=0.0, ar1=0.3, noise_sd=0.6, seed=1)
    r = its_mod.its(df, outcome="y", time="period", post="post", min_effect=0.3)
    pt = next(a for a in r.assumptions if a.name == "pretrend_linearity")
    assert pt.passed
    # no control group caps trust: ITS is never "strong"
    assert r.trust == "moderate"


def test_curvature_blocks_and_routes_back():
    df = make_its(true_effect=2.0, curvature=0.06, ar1=0.3, seed=1)
    r = its_mod.its(df, outcome="y", time="period", post="post", min_effect=0.3)
    pt = next(a for a in r.assumptions if a.name == "pretrend_linearity")
    assert not pt.passed and pt.severity == "block"
    assert r.trust == "unreliable"
    assert r.recommendation == "inconclusive_run_a_real_test"
    assert "plan/holdout" in r.summary()


def test_no_control_group_is_a_standing_soft_failure():
    df = make_its(true_effect=2.0, noise_sd=0.5, seed=2)
    r = its_mod.its(df, outcome="y", time="period", post="post")
    nc = next(a for a in r.assumptions if a.name == "no_control_group")
    assert not nc.passed and nc.severity == "warn"
    assert r.trust != "strong"


# --------------------------------------------------------------------------- #
# statistical properties (Prais-Winsten)
# --------------------------------------------------------------------------- #
def test_its_unbiased_small_mc():
    ests = []
    for s in range(150):
        df = make_its(true_effect=2.0, curvature=0.0, ar1=0.3, seed=s)
        ests.append(its_mod.its(df, outcome="y", time="period", post="post").effect)
    assert abs(np.mean(ests) - 2.0) < 0.15


def test_its_coverage_reasonable_small_mc():
    """Prais-Winsten CI coverage near nominal under serial correlation.

    ITS is a single-series design — its intervals are wider and coverage is
    looser than DiD's. We guard against a real regression (drop below ~0.85),
    not against the inherent single-series noise.
    """
    covered = 0
    reps = 250
    for s in range(reps):
        df = make_its(true_effect=2.0, curvature=0.0, ar1=0.3, noise_sd=1.0, seed=s)
        r = its_mod.its(df, outcome="y", time="period", post="post")
        if r.ci[0] <= 2.0 <= r.ci[1]:
            covered += 1
    assert 0.85 <= covered / reps <= 0.98


def test_prais_winsten_recovers_slope_change():
    # a pure slope change with no level jump -> level shift ~ 0
    df = make_its(true_effect=0.0, slope_change=0.2, curvature=0.0, noise_sd=0.4, seed=3)
    r = its_mod.its(df, outcome="y", time="period", post="post")
    assert abs(r.effect) < 0.8


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def test_its_plot_builds_three_panels():
    df = make_its(true_effect=2.0, noise_sd=0.6, seed=1)
    r = its_mod.its(df, outcome="y", time="period", post="post", min_effect=0.3)
    fig = r.plot()
    try:
        assert len(fig.axes) == 3
        assert fig._suptitle.get_color() == _TRUST_COLOR[r.trust]
    finally:
        plt.close(fig)
