"""Synthetic control end-to-end (ROADMAP M2).

Guards: the router sends a single treated unit to SC (and several treated to
DiD), the simplex solver is correct, the estimator recovers the truth, and the
pre-fit-quality block fires when the donor pool cannot span the treated unit.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from decisive import analyze
from decisive.datasets import make_did, make_synthetic_control
from decisive.design import detect
from decisive.plotting import _TRUST_COLOR
from decisive.tier1_observational import synthetic_control as sc


# --------------------------------------------------------------------------- #
# routing boundary: 1 treated -> SC, several -> DiD
# --------------------------------------------------------------------------- #
def test_detect_single_treated_is_synthetic_control():
    df = make_synthetic_control(seed=0)
    assert detect.detect_design(
        df, treatment="treated", outcome="y", time="period", unit="unit"
    ) == "synthetic_control"


def test_detect_several_treated_stays_did():
    df = make_did(n_treated=6, n_control=18, seed=0)
    assert detect.detect_design(
        df, treatment="treated", outcome="y", time="period", unit="unit"
    ) == "difference_in_differences"


def test_router_dispatches_to_synthetic_control():
    df = make_synthetic_control(true_effect=3.0, seed=0)
    r = analyze(df, treatment="treated", outcome="y", time="period", unit="unit", post="post")
    assert r.design == "synthetic-control"
    assert r.method == "synthetic_control_simplex"


# --------------------------------------------------------------------------- #
# the SC teaching loop
# --------------------------------------------------------------------------- #
def test_clean_sc_recovers_and_is_actionable():
    df = make_synthetic_control(true_effect=4.0, spanned=True, seed=1)
    r = sc.synthetic_control(df, treatment="treated", outcome="y", time="period",
                             unit="unit", post="post", min_effect=1.0)
    pf = next(a for a in r.assumptions if a.name == "pre_fit_quality")
    assert pf.passed
    assert r.trust in ("strong", "moderate")
    assert r.recommendation == "ship"
    assert abs(r.effect - 4.0) < 1.0


def test_broken_prefit_blocks_and_routes_back():
    df = make_synthetic_control(true_effect=4.0, spanned=False, seed=1)
    r = sc.synthetic_control(df, treatment="treated", outcome="y", time="period",
                             unit="unit", post="post", min_effect=1.0)
    pf = next(a for a in r.assumptions if a.name == "pre_fit_quality")
    assert not pf.passed and pf.severity == "block"
    assert r.trust == "unreliable"
    assert r.recommendation == "inconclusive_run_a_real_test"
    assert "plan/holdout" in r.summary()


def test_sc_unbiased_small_mc():
    ests = []
    for s in range(25):
        df = make_synthetic_control(true_effect=4.0, spanned=True, seed=s)
        ests.append(sc.synthetic_control(df, treatment="treated", outcome="y",
                                         time="period", unit="unit", post="post").effect)
    assert abs(np.mean(ests) - 4.0) < 0.4


def test_sc_null_not_decisive():
    decisive_calls = 0
    for s in range(20):
        df = make_synthetic_control(true_effect=0.0, spanned=True, seed=s)
        r = sc.synthetic_control(df, treatment="treated", outcome="y", time="period",
                                 unit="unit", post="post", min_effect=0.0)
        decisive_calls += r.recommendation in ("ship", "kill")
    assert decisive_calls / 20 <= 0.15


# --------------------------------------------------------------------------- #
# the simplex solver
# --------------------------------------------------------------------------- #
def test_project_simplex_returns_valid_weights():
    w = sc._project_simplex(np.array([3.0, -1.0, 0.5, 2.0]))
    assert w.min() >= 0 and abs(w.sum() - 1.0) < 1e-9


def test_simplex_lstsq_recovers_known_weights():
    rng = np.random.default_rng(0)
    D = rng.normal(size=(30, 4))
    true_w = np.array([0.5, 0.5, 0.0, 0.0])
    b = D @ true_w
    w = sc._simplex_lstsq(D, b)
    assert np.allclose(w, true_w, atol=0.05)


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def test_sc_plot_builds_three_panels():
    df = make_synthetic_control(true_effect=4.0, seed=1)
    r = sc.synthetic_control(df, treatment="treated", outcome="y", time="period",
                             unit="unit", post="post", min_effect=1.0)
    fig = r.plot()
    try:
        assert len(fig.axes) == 3
        assert fig._suptitle.get_color() == _TRUST_COLOR[r.trust]
    finally:
        plt.close(fig)
