"""Design diagnostics — balance, overlap/positivity, pre-period trends.

These are the checks that feed :class:`~decisive.result.AssumptionCheck`
objects. Kept as focused, reusable functions so every method shares one
implementation of "are the pre-trends parallel?" rather than each rolling its
own. Only the pieces DiD needs are filled in for this build.

The parallel-trends logic here is deliberately *honest about power*
(docs/design.md §3.2): failing to reject a pre-trend is not the same as establishing
one is absent. A test too weak to detect a trend large enough to explain the
effect does not get to clear the assumption just because ``p >= 0.05``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreTrendTest:
    """Raw output of the pre-trend regression, before any verdict is applied.

    ``slope`` is the estimated *differential* trend between treated and control
    in the pre-period (treated×time interaction, per unit-time). Its standard
    error drives the power-aware interpretation in :func:`assess_parallel_trends`.
    """

    testable: bool
    passed_at_alpha: bool
    p_value: float
    slope: float
    slope_se: float
    n_pre_periods: int
    horizon: float  # mean(post time) - mean(pre time): DiD's trend lever arm
    detail: str


def parallel_trends_test(
    data: pd.DataFrame,
    *,
    outcome: str,
    time: str,
    unit: str,
    treatment: str,
    post: str,
) -> PreTrendTest:
    """Fit the pre-period treated×time interaction (parallel-trends footprint).

    Within the pre-treatment periods, regress the outcome on unit fixed effects,
    a linear time trend, and a treated×time interaction. A non-zero interaction
    means treated and control groups were already diverging before treatment —
    the core DiD assumption is violated. Unit fixed effects absorb level
    heterogeneity so the test isolates a *difference in slopes*, not levels.

    Returns a :class:`PreTrendTest` carrying the slope, its SE, and the p-value.
    The pass/fail *verdict* (which is power-aware) is applied separately by
    :func:`assess_parallel_trends`, because whether a "pass" is credible depends
    on the size of the effect being defended.
    """
    pre = data[_as_int(data[post]) == 0].copy()
    if pre.empty:
        return PreTrendTest(
            testable=False, passed_at_alpha=False, p_value=0.0, slope=float("nan"),
            slope_se=float("nan"), n_pre_periods=0, horizon=0.0,
            detail="no pre-treatment periods — parallel trends untestable",
        )

    times_all = pd.to_numeric(data[time], errors="coerce")
    pre_times = pd.to_numeric(pre[time], errors="coerce")
    treat = _as_int(pre[treatment]).astype(float)
    y = pd.to_numeric(pre[outcome], errors="coerce")

    n_pre = int(pre_times.nunique())
    if n_pre < 2 or treat.nunique() < 2:
        return PreTrendTest(
            testable=False, passed_at_alpha=False, p_value=0.0, slope=float("nan"),
            slope_se=float("nan"), n_pre_periods=n_pre, horizon=0.0,
            detail="too few pre-periods or groups to test parallel trends",
        )

    # DiD's trend lever arm: a differential slope biases the estimate in
    # proportion to how much later the post window sits than the pre window.
    post_mask = _as_int(data[post]) == 1
    if post_mask.any():
        horizon = float(times_all[post_mask].mean() - times_all[~post_mask].mean())
    else:
        horizon = 0.0

    t = (pre_times - pre_times.mean()).to_numpy()
    interaction = treat.to_numpy() * t
    unit_dummies = pd.get_dummies(pre[unit], drop_first=False).to_numpy(dtype=float)

    # unit dummies span the intercept and absorb the (unit-invariant) treat main
    # effect, so we add only the time trend and the treated×time interaction.
    X = np.column_stack([unit_dummies, t, interaction])
    yv = y.to_numpy()

    interaction_col = X.shape[1] - 1
    # Cluster-robust by unit: the pre-period has repeated observations per unit,
    # so the slope's errors are serially correlated within unit. Classical SEs
    # understate that and make the power-aware gate optimistic. Cluster by unit
    # with a t(G-1) reference so the honest gate uses honest uncertainty.
    clusters = pre[unit].to_numpy()
    slope, slope_se, p_value = _ols_coef_cluster_p(
        X, yv, coef_index=interaction_col, clusters=clusters
    )
    passed_at_alpha = p_value >= 0.05

    return PreTrendTest(
        testable=True,
        passed_at_alpha=passed_at_alpha,
        p_value=p_value,
        slope=slope,
        slope_se=slope_se,
        n_pre_periods=n_pre,
        horizon=abs(horizon),
        detail="",
    )


def assess_parallel_trends(
    pt: PreTrendTest, *, effect: float, effect_excludes_zero: bool
) -> tuple[bool, str]:
    """Turn the raw pre-trend test into a power-aware (passed, detail).

    The honest inversion (docs/design.md §3.1/§3.2):

    * If the interaction is significant, trends diverge → **fail**.
    * If we *fail to reject* but the test could not have detected a differential
      trend large enough to fabricate the effect being claimed, the pass is not
      credible → **fail** ("underpowered to clear it"). This is only enforced
      when the effect actually makes a positive claim (its CI excludes zero);
      there is nothing to protect for a null effect.
    * Untestable (no/too-few pre-periods) → **fail**: an unverifiable
      identifying assumption cannot be assumed to hold.
    * Otherwise → **pass**.

    The "minimum detectable slope" is ``1.96 * slope_se``; sustained over the
    DiD horizon it could bias the estimate by ``mds * horizon``. If that
    undetectable bias reaches the effect's own magnitude, a clean p-value is
    meaningless.
    """
    if not pt.testable:
        return False, pt.detail or "parallel trends untestable — DiD not identified"

    if not pt.passed_at_alpha:
        return False, (
            f"pre-trends diverge before treatment (interaction p={pt.p_value:.2f}) "
            "— difference-in-differences is not identified"
        )

    mds = 1.96 * pt.slope_se  # smallest differential slope we could resolve
    undetectable_bias = mds * pt.horizon
    if effect_excludes_zero and abs(effect) > 0 and undetectable_bias >= abs(effect):
        return False, (
            f"parallel pre-trends not rejected (p={pt.p_value:.2f}), but the test "
            f"is underpowered: an undetectable pre-trend could bias the estimate "
            f"by ~{undetectable_bias:.2g}, as large as the effect itself "
            f"({effect:.2g}) — the assumption cannot be cleared here"
        )

    return True, f"parallel pre-trends hold (p={pt.p_value:.2f})"


def count_control_units(
    data: pd.DataFrame, *, unit: str, treatment: str
) -> int:
    """Number of distinct never-treated units available as controls."""
    treated_units = set(
        data.loc[_as_int(data[treatment]) == 1, unit].unique()
    )
    all_units = set(data[unit].unique())
    return len(all_units - treated_units)


def _ols_coef_se_p(
    X: np.ndarray, y: np.ndarray, *, coef_index: int
) -> tuple[float, float, float]:
    """Minimal OLS: return (coef, se, two-sided p) for one coefficient."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    dof = max(n - k, 1)
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 1e-300))
    coef = float(beta[coef_index])
    se_coef = float(se[coef_index])
    t_stat = coef / se_coef if se_coef > 0 else 0.0
    return coef, se_coef, _two_sided_p(t_stat, dof)


def _ols_coef_cluster_p(
    X: np.ndarray, y: np.ndarray, *, coef_index: int, clusters: np.ndarray
) -> tuple[float, float, float]:
    """OLS with a cluster-robust (CR1) SE and t(G-1) p-value for one coef."""
    from ..inference.tdist import t_two_sided_p

    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    uniq = np.unique(clusters)
    G = len(uniq)
    meat = np.zeros((k, k))
    for g in uniq:
        Xg = X[clusters == g]
        s = Xg.T @ resid[clusters == g]
        meat += np.outer(s, s)
    corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    V = corr * (XtX_inv @ meat @ XtX_inv)
    coef = float(beta[coef_index])
    se = float(np.sqrt(max(V[coef_index, coef_index], 1e-300)))
    t_stat = coef / se if se > 0 else 0.0
    return coef, se, t_two_sided_p(t_stat, max(G - 1, 1))


def _two_sided_p(t_stat: float, dof: int) -> float:
    """Two-sided p-value for a t statistic via a normal approximation."""
    from math import erf, sqrt

    z = abs(t_stat)
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(z / sqrt(2.0))))
    return float(min(max(p, 0.0), 1.0))


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
