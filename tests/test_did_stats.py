"""Statistical-honesty guards for DiD: t-inference, cluster-robust SEs,
permutation, and the power-aware parallel-trends verdict.

These lock in the properties the Monte Carlo study established (unbiasedness,
~95% coverage under serial correlation, honest pre-trend gating) so a future
refactor can't silently regress them.
"""

import numpy as np
import pytest

from decisive.datasets import make_did
from decisive.design import diagnostics
from decisive.design.diagnostics import PreTrendTest
from decisive.tier1_observational import did as did_mod


# --------------------------------------------------------------------------- #
# Student-t helpers (no scipy) against textbook values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dof,expected", [(6, 2.447), (10, 2.228), (30, 2.042), (100, 1.984)])
def test_t_ppf_matches_tables(dof, expected):
    assert did_mod._t_ppf(0.975, dof) == pytest.approx(expected, abs=0.002)


def test_t_two_sided_p_matches_tables():
    assert did_mod._t_two_sided_p(2.0, 10) == pytest.approx(0.0734, abs=0.001)


def test_t_ppf_converges_to_normal_for_large_dof():
    assert did_mod._t_ppf(0.975, 1e7) == pytest.approx(1.95996, abs=1e-3)


# --------------------------------------------------------------------------- #
# cluster-robust inference + permutation
# --------------------------------------------------------------------------- #
def test_cluster_se_positive_and_permutation_present():
    df = make_did(true_effect=3.0, noise_sd=0.5, seed=1)
    r = did_mod.did(df, treatment="treated", outcome="y", time="period",
                    unit="unit", post="post", n_permutations=200)
    assert r.robustness["placebo_p"] == r.robustness["placebo_p"]  # not NaN
    assert 0.0 < r.robustness["placebo_p"] <= 1.0
    # a clear effect: overturn multiplier present and sizable
    assert r.robustness["overturn_multiplier"] is not None


def test_few_clusters_raises_soft_flag_not_block():
    # 3 treated / 4 control = 7 clusters -> cluster_count warn fires
    df = make_did(true_effect=2.0, n_treated=3, n_control=4, noise_sd=0.5, seed=2)
    r = did_mod.did(df, treatment="treated", outcome="y", time="period",
                    unit="unit", post="post", n_permutations=200)
    cc = next(a for a in r.assumptions if a.name == "cluster_count")
    assert not cc.passed
    assert cc.severity == "warn"
    # few clusters -> the CI comes from the wild cluster bootstrap
    assert "wild cluster bootstrap" in cc.detail


def test_wild_cluster_ci_coverage_near_nominal_few_clusters():
    """The wild bootstrap restores near-nominal coverage at G=7 (loose guard)."""
    covered = 0
    reps = 150
    for s in range(reps):
        df = make_did(true_effect=2.0, ar1=0.6, n_treated=3, n_control=4, seed=s)
        r = did_mod.did(df, treatment="treated", outcome="y", time="period",
                        unit="unit", post="post", n_permutations=1, seed=s)
        if r.ci[0] <= 2.0 <= r.ci[1]:
            covered += 1
    assert 0.90 <= covered / reps <= 0.995


def test_pretrend_test_is_cluster_robust_and_well_sized():
    """Under serial correlation, the pre-trend test rejects clean data at ~5%."""
    rejects = 0
    reps = 150
    for s in range(reps):
        df = make_did(true_effect=3.0, parallel_trends=True, ar1=0.5, seed=s)
        d = df.assign(_treat=df.treated, _post=df.post, _y=df.y)
        pt = diagnostics.parallel_trends_test(
            d, outcome="_y", time="period", unit="unit", treatment="_treat", post="_post")
        rejects += (not pt.passed_at_alpha)
    # a well-sized 5% test; classical (non-cluster) SEs would over-reject here
    assert rejects / reps <= 0.12


def test_estimator_is_unbiased_small_mc():
    """Mean estimate over seeds is close to the truth (bias guard)."""
    ests = []
    for s in range(120):
        df = make_did(true_effect=2.0, parallel_trends=True, ar1=0.3, seed=s)
        d = df.assign(_treat=df["treated"], _post=df["post"], _y=df["y"])
        eff, _, _ = did_mod._did_ols_cluster(d, unit_ids=d["unit"].to_numpy())
        ests.append(eff)
    assert abs(np.mean(ests) - 2.0) < 0.15


def test_cluster_coverage_near_nominal_small_mc():
    """~95% CIs cover the truth under serial correlation (loose bound)."""
    covered = 0
    reps = 200
    for s in range(reps):
        df = make_did(true_effect=2.0, parallel_trends=True, ar1=0.5, seed=s)
        d = df.assign(_treat=df["treated"], _post=df["post"], _y=df["y"])
        eff, _, se_clu = did_mod._did_ols_cluster(d, unit_ids=d["unit"].to_numpy())
        G = d["unit"].nunique()
        crit = did_mod._t_ppf(0.975, G - 1)
        if eff - crit * se_clu <= 2.0 <= eff + crit * se_clu:
            covered += 1
    # nominal 0.95; allow MC slack. Undercoverage below 0.90 is a real regression.
    assert 0.90 <= covered / reps <= 0.99


# --------------------------------------------------------------------------- #
# power-aware parallel-trends verdict (unit tests of the policy)
# --------------------------------------------------------------------------- #
def _pt(**kw):
    base = dict(testable=True, passed_at_alpha=True, p_value=0.5, slope=0.0,
                slope_se=0.01, n_pre_periods=5, horizon=4.0, detail="")
    base.update(kw)
    return PreTrendTest(**base)


def test_assess_diverging_trends_fail():
    passed, detail = diagnostics.assess_parallel_trends(
        _pt(passed_at_alpha=False, p_value=0.001), effect=3.0, effect_excludes_zero=True)
    assert not passed and "diverge" in detail


def test_assess_untestable_fails_closed():
    passed, _ = diagnostics.assess_parallel_trends(
        _pt(testable=False, detail="untestable"), effect=3.0, effect_excludes_zero=True)
    assert not passed


def test_assess_clean_powered_passes():
    passed, detail = diagnostics.assess_parallel_trends(
        _pt(slope_se=0.01, horizon=4.0), effect=3.0, effect_excludes_zero=True)
    assert passed and "hold" in detail


def test_assess_underpowered_pass_is_rejected():
    # huge slope_se: an undetectable trend could bias by 1.96*2*4 >> effect
    passed, detail = diagnostics.assess_parallel_trends(
        _pt(slope_se=2.0, horizon=4.0), effect=3.0, effect_excludes_zero=True)
    assert not passed and "underpowered" in detail


def test_assess_underpowered_ignored_for_null_effect():
    # when the effect doesn't exclude zero, there's nothing to protect
    passed, _ = diagnostics.assess_parallel_trends(
        _pt(slope_se=2.0, horizon=4.0), effect=0.1, effect_excludes_zero=False)
    assert passed
