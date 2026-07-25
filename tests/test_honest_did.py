"""HonestDiD relative-magnitudes sensitivity (ROADMAP M3).

Guards: the event study recovers the effect, the breakdown value shrinks
monotonically as the pre-trend grows, it is integrated into the DiD verdict, and
it degrades gracefully when the panel can't support an event study.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from decisive import analyze, honest_did_sensitivity
from decisive.datasets import make_did
from decisive.tier1_observational import honest_did as H


def _hd(**kw):
    df = make_did(noise_sd=0.5, **kw)
    return honest_did_sensitivity(df, treatment="treated", outcome="y",
                                  time="period", unit="unit", post="post")


def test_event_study_recovers_effect_and_flat_pretrend():
    hr = _hd(true_effect=3.0, parallel_trends=True, seed=1)
    assert abs(hr.post_effect - 3.0) < 0.5
    # clean pre-period: the largest violation is small
    assert hr.max_pre_violation < 0.8


def test_breakdown_large_when_no_pretrend():
    hr = _hd(true_effect=3.0, parallel_trends=True, seed=1)
    assert hr.breakdown_M > 3.0  # robust: survives many multiples of the pre-trend


def test_breakdown_shrinks_as_pretrend_grows():
    def mean_M(tv, pt):
        Ms = []
        for s in range(5):
            hr = _hd(true_effect=3.0, parallel_trends=pt, trend_violation=tv, seed=s)
            Ms.append(hr.breakdown_M)
        return np.mean(Ms)

    clean = mean_M(0.0, True)
    trended = mean_M(0.4, False)
    assert clean > trended  # a larger pre-trend makes the effect less robust


def test_breakdown_integrated_into_did_verdict():
    df = make_did(true_effect=3.0, parallel_trends=True, noise_sd=0.5, seed=1)
    r = analyze(df, treatment="treated", outcome="y", time="period",
                unit="unit", post="post", min_effect=0.5)
    assert "honest_breakdown_M" in r.robustness
    assert "HonestDiD" in r.summary()


def test_breakdown_only_returns_none_when_too_few_periods():
    # n_periods=4 -> only one usable pre-period after dropping the base
    df = make_did(true_effect=3.0, n_periods=4, seed=0)
    m = H.breakdown_only(df, treatment="treated", outcome="y", time="period",
                         unit="unit", post="post")
    assert m is None


def test_summary_wording_robust_vs_fragile():
    robust = H.HonestDiDResult(
        rel_periods=np.array([-2., 0.]), coefs=np.array([0.0, 3.0]),
        ses=np.array([0.1, 0.1]), post_effect=3.0, post_se=0.1,
        max_pre_violation=0.2, breakdown_M=5.0, ci_level=0.95,
    )
    assert "robust" in robust.summary()
    fragile = H.HonestDiDResult(
        rel_periods=np.array([-2., 0.]), coefs=np.array([0.0, 3.0]),
        ses=np.array([0.1, 0.1]), post_effect=3.0, post_se=0.1,
        max_pre_violation=5.0, breakdown_M=0.4, ci_level=0.95,
    )
    assert "fragile" in fragile.summary()


def test_honest_plot_builds():
    hr = _hd(true_effect=3.0, parallel_trends=True, seed=1)
    fig = hr.plot()
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)
