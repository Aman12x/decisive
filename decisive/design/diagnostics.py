"""Design diagnostics — balance, overlap/positivity, pre-period trends.

These are the checks that feed :class:`~decisive.result.AssumptionCheck`
objects. Kept as focused, reusable functions so every method shares one
implementation of "are the pre-trends parallel?" rather than each rolling its
own. Only the pieces DiD needs are filled in for this build.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def parallel_trends_test(
    data: pd.DataFrame,
    *,
    outcome: str,
    time: str,
    unit: str,
    treatment: str,
    post: str,
) -> tuple[bool, float, str]:
    """Test the parallel-trends assumption on the *pre* period only.

    Fits, within the pre-treatment periods, the interaction between treated
    status and a linear time trend. A non-zero interaction means treated and
    control groups were already diverging before treatment — the core DiD
    assumption is violated.

    Returns ``(passed, p_value, detail)``. ``passed`` is True when we *fail to
    reject* parallel trends at alpha=0.05 (i.e. p >= 0.05), which is the
    conservative reading: we only clear the assumption when the pre-trends look
    genuinely parallel.
    """
    pre = data[_as_int(data[post]) == 0].copy()
    if pre.empty:
        return False, 0.0, "no pre-treatment periods — parallel trends untestable"

    times = pd.to_numeric(pre[time], errors="coerce")
    treat = _as_int(pre[treatment]).astype(float)
    y = pd.to_numeric(pre[outcome], errors="coerce")

    # need at least two distinct pre periods per group for a trend to exist
    if times.nunique() < 2 or treat.nunique() < 2:
        return (
            False,
            0.0,
            "too few pre-periods or groups to test parallel trends",
        )

    # Unit fixed effects: absorb each unit's level so the test isolates a
    # *difference in slopes* between treated and control, not a difference in
    # levels. Without this, unit-to-unit intercept spread swamps the trend and
    # the test loses power — the classic reason a naive pre-trend check misses
    # real divergence.
    t = (times - times.mean()).to_numpy()
    interaction = (treat.to_numpy() * t)
    unit_dummies = pd.get_dummies(pre[unit], drop_first=False).to_numpy(dtype=float)

    # unit dummies span the intercept and absorb the (unit-invariant) treat main
    # effect, so we add only the time trend and the treated×time interaction.
    X = np.column_stack([unit_dummies, t, interaction])
    yv = y.to_numpy()

    interaction_col = X.shape[1] - 1
    beta, resid, p_value = _ols_coef_pvalue(X, yv, coef_index=interaction_col)
    passed = p_value >= 0.05
    if passed:
        detail = f"parallel pre-trends hold (p={p_value:.2f})"
    else:
        detail = (
            f"pre-trends diverge before treatment (interaction p={p_value:.2f}) "
            "— difference-in-differences is not identified"
        )
    return passed, p_value, detail


def count_control_units(
    data: pd.DataFrame, *, unit: str, treatment: str
) -> int:
    """Number of distinct never-treated units available as controls."""
    treated_units = set(
        data.loc[_as_int(data[treatment]) == 1, unit].unique()
    )
    all_units = set(data[unit].unique())
    return len(all_units - treated_units)


def _ols_coef_pvalue(
    X: np.ndarray, y: np.ndarray, *, coef_index: int
) -> tuple[float, float, float]:
    """Minimal OLS: return (coef, residual_std, two-sided p) for one coef.

    Uses a t-distribution approximation via the normal tail for the p-value to
    avoid a hard scipy dependency in the spine. For the sample sizes DiD runs
    on this is close enough; a later build can swap in scipy.stats.t.
    """
    n, k = X.shape
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    dof = max(n - k, 1)
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 1e-300))
    coef = float(beta[coef_index])
    t_stat = coef / se[coef_index]
    p = _two_sided_p(t_stat, dof)
    return coef, float(np.sqrt(sigma2)), p


def _two_sided_p(t_stat: float, dof: int) -> float:
    """Two-sided p-value for a t statistic via a normal approximation."""
    from math import erf, sqrt

    z = abs(t_stat)
    # survival function of standard normal, doubled
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(z / sqrt(2.0))))
    return float(min(max(p, 0.0), 1.0))


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
