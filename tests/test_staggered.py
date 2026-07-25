"""Staggered adoption — Callaway-Sant'Anna (ROADMAP M3).

Guards: the router distinguishes staggered from common-timing DiD, the clean
comparisons recover the true ATT where naive 2x2 is biased, dynamic effects
don't fool it, and the pre-period-ATT parallel-trends check blocks a violation.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from decisive import analyze
from decisive.datasets import make_did, make_staggered
from decisive.design import detect
from decisive.tier1_observational import did as did_mod
from decisive.tier1_observational import staggered as st


def _cs(df, **kw):
    return st.callaway_santanna(df, treatment="treated", outcome="y", time="period",
                                unit="unit", post="post", n_boot=200, seed=0, **kw)


# --------------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------------- #
def test_router_sends_varying_onsets_to_staggered():
    df = make_staggered(seed=0)
    r = analyze(df, treatment="treated", outcome="y", time="period", unit="unit", post="post")
    assert r.design == "staggered-adoption"
    assert r.method == "callaway_santanna"


def test_common_timing_still_routes_to_did():
    df = make_did(n_treated=6, n_control=18, seed=0)
    r = analyze(df, treatment="treated", outcome="y", time="period", unit="unit", post="post")
    assert r.design == "difference-in-differences"


# --------------------------------------------------------------------------- #
# the payoff: bias-free under dynamic effects (where 2x2 fails)
# --------------------------------------------------------------------------- #
def test_recovers_true_att_under_dynamic_effects():
    ests = []
    for s in range(12):
        df = make_staggered(base_effect=2.0, dynamic=0.4, noise_sd=0.5, seed=s)
        ests.append(_cs(df).effect)
    truth = make_staggered(base_effect=2.0, dynamic=0.4, seed=0).attrs["true_effect"]
    assert abs(np.mean(ests) - truth) < 0.4


def test_callaway_santanna_beats_naive_2x2_under_dynamics():
    # the Goodman-Bacon lesson: naive 2x2 is biased away from the truth
    df = make_staggered(base_effect=2.0, dynamic=0.6, noise_sd=0.3, seed=1)
    truth = df.attrs["true_effect"]
    cs = _cs(df).effect
    naive = did_mod.did(df, treatment="treated", outcome="y", time="period",
                        unit="unit", post="post", n_permutations=50).effect
    assert abs(cs - truth) < abs(naive - truth)


# --------------------------------------------------------------------------- #
# identification: pre-period ATTs test parallel trends
# --------------------------------------------------------------------------- #
def test_clean_staggered_is_actionable():
    df = make_staggered(base_effect=2.0, dynamic=0.3, noise_sd=0.5, seed=1)
    r = _cs(df, min_effect=0.5)
    pt = next(a for a in r.assumptions if a.name == "parallel_trends")
    assert pt.passed
    assert r.trust in ("strong", "moderate")


def test_trend_violation_blocks_and_routes_back():
    df = make_staggered(base_effect=2.0, parallel_trends=False, trend_violation=0.5,
                        noise_sd=0.5, seed=1)
    r = _cs(df, min_effect=0.5)
    pt = next(a for a in r.assumptions if a.name == "parallel_trends")
    assert not pt.passed and pt.severity == "block"
    assert r.trust == "unreliable"
    assert "plan/holdout" in r.summary()


def test_single_onset_rejected():
    # all treated units adopt at the same time -> not a staggered design
    df = make_staggered(cohort_onsets=(8,), n_per_cohort=6, seed=0)
    with pytest.raises(ValueError):
        _cs(df)


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def test_staggered_plot_builds():
    df = make_staggered(base_effect=2.0, dynamic=0.3, seed=1)
    r = _cs(df, min_effect=0.5)
    fig = r.plot()
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)
