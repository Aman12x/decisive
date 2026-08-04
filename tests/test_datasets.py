"""Ground-truth DGP + the teaching loop (docs/design.md §12).

The wedge: a learner generates data with a known effect, watches analyze()
return a trustworthy verdict when parallel trends hold, then breaks the
assumption and watches the verdict flip to unreliable.
"""

import numpy as np
import pytest

from decisive import analyze
from decisive.datasets import (
    make_confounded,
    make_did,
    make_its,
    make_rdd,
    make_staggered,
)
from decisive.design import detect
from decisive.tier1_observational import did as did_mod


def test_make_did_shape_and_ground_truth():
    df = make_did(true_effect=2.5, seed=0)
    assert set(df.columns) == {"unit", "period", "treated", "post", "y"}
    assert df.attrs["true_effect"] == 2.5
    assert df.attrs["dgp"]["kind"] == "did"


def test_make_did_validates_inputs():
    with pytest.raises(ValueError):
        make_did(n_periods=3)          # too few periods
    with pytest.raises(ValueError):
        make_did(ar1=1.0)              # out of range
    with pytest.raises(ValueError):
        make_did(n_treated=0)          # need a treated unit


def test_teaching_loop_clean_recovers_and_is_actionable():
    df = make_did(true_effect=3.0, parallel_trends=True, noise_sd=0.5, seed=7)
    r = did_mod.did(
        df, treatment="treated", outcome="y", time="period", unit="unit",
        post="post", min_effect=0.5, n_permutations=200,
    )
    # recovers the known effect inside its CI
    assert r.ci[0] <= df.attrs["true_effect"] <= r.ci[1]
    assert r.trust in ("strong", "moderate")
    assert r.recommendation in ("ship", "kill", "inconclusive_run_a_real_test")


def test_teaching_loop_broken_trends_flip_to_unreliable():
    df = make_did(
        true_effect=3.0, parallel_trends=False, trend_violation=0.6,
        noise_sd=0.5, seed=7,
    )
    r = did_mod.did(
        df, treatment="treated", outcome="y", time="period", unit="unit",
        post="post", min_effect=0.5, n_permutations=200,
    )
    pt = next(a for a in r.assumptions if a.name == "parallel_trends")
    assert not pt.passed
    assert r.trust == "unreliable"
    assert r.recommendation == "inconclusive_run_a_real_test"
    assert "plan/holdout" in r.summary()


def test_router_runs_the_loop_end_to_end():
    df = make_did(true_effect=2.0, parallel_trends=True, noise_sd=0.5, seed=3)
    r = analyze(df, treatment="treated", outcome="y", time="period", unit="unit",
                post="post")
    assert r.method == "did_ols_interaction"


# --------------------------------------------------------------------------- #
# extended DGP catalog: each generator is unbiased in expectation and its
# break-knob measurably corrupts the estimate.
# --------------------------------------------------------------------------- #
def _ols_coef(X, y, j):
    return np.linalg.lstsq(X, y, rcond=None)[0][j]


def test_confounded_naive_biased_adjusted_recovers():
    df = make_confounded(true_effect=1.0, confounding=1.5, unobserved=0.0, seed=0)
    assert set(df.columns) == {"id", "treated", "x", "y"}
    assert df.attrs["true_effect"] == 1.0
    naive = df.loc[df.treated == 1, "y"].mean() - df.loc[df.treated == 0, "y"].mean()
    X = np.column_stack([np.ones(len(df)), df.treated, df.x])
    adj = _ols_coef(X, df.y.to_numpy(), 1)
    assert abs(naive - 1.0) > 1.0          # confounding biases the naive estimate
    assert abs(adj - 1.0) < 0.3            # adjusting for x recovers the truth


def test_confounded_unobserved_leaves_residual_bias():
    clean = make_confounded(true_effect=1.0, confounding=1.5, unobserved=0.0, seed=1)
    hidden = make_confounded(true_effect=1.0, confounding=1.5, unobserved=0.6, seed=1)

    def adj(df):
        X = np.column_stack([np.ones(len(df)), df.treated, df.x])
        return _ols_coef(X, df.y.to_numpy(), 1)

    # you cannot adjust away a confounder you don't observe
    assert abs(adj(hidden) - 1.0) > abs(adj(clean) - 1.0)


def test_rdd_recovers_and_manipulation_inflates():
    def jump(manip):
        vals = []
        for s in range(20):
            df = make_rdd(true_effect=0.5, manipulation=manip, seed=s)
            h = 0.3
            near = df[(df.running > -h) & (df.running < h)]
            a, b = near[near.treated == 1], near[near.treated == 0]
            vals.append(np.polyfit(a.running, a.y, 1)[1] - np.polyfit(b.running, b.y, 1)[1])
        return np.mean(vals)

    clean, manip = jump(0.0), jump(0.6)
    assert abs(clean - 0.5) < 0.15         # unbiased in expectation
    assert manip > clean + 0.1             # sorting inflates the estimated jump


def test_its_recovers_and_curvature_inflates():
    def shift(curv):
        vals = []
        for s in range(30):
            df = make_its(true_effect=2.0, curvature=curv, seed=s)
            t, post = df.period.to_numpy(), df.post.to_numpy()
            X = np.column_stack([np.ones(len(df)), t, post, post * (t - t[post.argmax()])])
            vals.append(_ols_coef(X, df.y.to_numpy(), 2))
        return np.mean(vals)

    clean, curved = shift(0.0), shift(0.05)
    assert abs(clean - 2.0) < 0.25         # unbiased over realizations
    assert curved > clean + 0.5            # curvature misread as a bigger jump


def test_staggered_true_att_and_routing():
    df = make_staggered(base_effect=2.0, dynamic=0.0, seed=0)
    assert set(df.columns) == {"unit", "period", "treated", "post", "cohort", "y"}
    # constant effect: the true ATT equals the base effect
    assert df.attrs["true_effect"] == pytest.approx(2.0)
    # dynamic effects raise the average ATT
    dyn = make_staggered(base_effect=2.0, dynamic=0.3, seed=0)
    assert dyn.attrs["true_effect"] > 2.0
    # with the per-unit onset (post), the router recognizes staggered adoption
    assert detect.detect_design(
        df, treatment="treated", outcome="y", time="period", unit="unit", post="post"
    ) == "staggered_did"
    # without timing info it falls back to ordinary DiD (common-timing assumption)
    assert detect.detect_design(
        df, treatment="treated", outcome="y", time="period", unit="unit"
    ) == "difference_in_differences"


@pytest.mark.parametrize("fn,kw", [
    (make_staggered, dict(n_periods=3)),
    (make_staggered, dict(ar1=1.0)),
    (make_confounded, dict(n=5)),
    (make_confounded, dict(unobserved=1.0)),
    (make_rdd, dict(n=5)),
    (make_rdd, dict(manipulation=1.0)),
    (make_its, dict(n_periods=4)),
    (make_its, dict(ar1=1.0)),
])
def test_new_generators_validate_inputs(fn, kw):
    with pytest.raises(ValueError):
        fn(**kw)
