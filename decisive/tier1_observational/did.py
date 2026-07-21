"""Difference-in-differences — the sharpest Tier-1 wedge (CLAUDE.md §10.2).

The most common "I shipped to some regions" case, and it exercises the full
path this library is built around:

    estimate → assumption checks (parallel trends can BLOCK) → sensitivity
    → derived trust → recommendation → route back to plan/ on failure.

The estimator is the canonical 2x2 (generalizable to panel) DiD via OLS with a
treated×post interaction. The coefficient on that interaction is the effect;
its standard error gives the CI. Everything interesting is in the guardrails
around that number, not the number itself.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..design import diagnostics
from ..result import AssumptionCheck, ExperimentResult
from . import sensitivity


def did(
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    time: str,
    unit: str,
    post: Optional[str] = None,
    min_effect: float = 0.0,
    ci_level: float = 0.95,
) -> ExperimentResult:
    """Estimate a difference-in-differences effect and return a verdict.

    Parameters mirror :func:`decisive.analyze.analyze`. ``post`` flags the
    post-treatment period (0/1); if omitted it is derived as "any period at or
    after the first period in which a treated unit is treated".
    """
    if time is None or unit is None:
        raise ValueError("difference-in-differences requires both `time` and `unit`")

    df = data.copy()
    # `treatment` identifies the treated *group*; the DiD dummy is group×post.
    # Build a stable ever-treated group indicator so pre-period rows still carry
    # group membership (the active treatment dummy is 0 pre-period for everyone).
    df["_treat"] = _group_indicator(df, unit=unit, treatment=treatment)
    if post is not None:
        df["_post"] = _as_int(df[post])
    else:
        df["_post"] = _derive_post(df, time=time, unit=unit, treatment=treatment)
    df["_y"] = pd.to_numeric(df[outcome], errors="coerce")
    df = df.dropna(subset=["_y"])

    n_used = len(df)

    # --- estimate: interaction coefficient in OLS -------------------------- #
    effect, se = _did_ols(df)
    z = _z_for_level(ci_level)
    ci = (effect - z * se, effect + z * se)
    p_value = diagnostics._two_sided_p(effect / se if se > 0 else 0.0, dof=max(n_used - 4, 1))

    # --- assumption checks ------------------------------------------------- #
    checks: list[AssumptionCheck] = []

    pt_passed, pt_p, pt_detail = diagnostics.parallel_trends_test(
        df, outcome="_y", time=time, unit=unit, treatment="_treat", post="_post"
    )
    checks.append(
        AssumptionCheck(
            name="parallel_trends",
            passed=pt_passed,
            severity="block",  # the identifying assumption — its failure blocks
            detail=pt_detail,
        )
    )

    n_controls = diagnostics.count_control_units(df, unit=unit, treatment="_treat")
    checks.append(
        AssumptionCheck(
            name="control_group_size",
            passed=n_controls >= 5,
            severity="warn",
            detail=(
                f"{n_controls} control unit(s) — CI may be optimistic"
                if n_controls < 5
                else f"{n_controls} control units available"
            ),
        )
    )

    # --- sensitivity / robustness ----------------------------------------- #
    robustness = sensitivity.confounder_to_overturn(effect=effect, se=se, ci=ci)

    caveats: list[str] = []
    if n_controls < 5 and n_controls > 0:
        caveats.append(
            "Few control units — consider a placebo/permutation check before "
            "trusting the magnitude."
        )

    return ExperimentResult.build(
        effect=effect,
        ci=ci,
        ci_level=ci_level,
        p_value=p_value,
        design="difference-in-differences",
        method="did_ols_interaction",
        n_used=n_used,
        assumptions=checks,
        caveats=caveats,
        robustness=robustness,
        min_effect=min_effect,
    )


def _did_ols(df: pd.DataFrame) -> tuple[float, float]:
    """OLS DiD: y ~ treat + post + treat*post. Returns (effect, se)."""
    treat = df["_treat"].to_numpy(dtype=float)
    post = df["_post"].to_numpy(dtype=float)
    y = df["_y"].to_numpy(dtype=float)
    inter = treat * post

    X = np.column_stack([np.ones(len(df)), treat, post, inter])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    dof = max(len(df) - X.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    se = float(np.sqrt(max(XtX_inv[3, 3] * sigma2, 0.0)))
    return float(beta[3]), se


def _group_indicator(
    df: pd.DataFrame, *, unit: str, treatment: str
) -> pd.Series:
    """Ever-treated indicator per unit (time-invariant group membership).

    A unit belongs to the treated group if its treatment flag is ever active.
    This keeps pre-period rows tagged with their group even when the raw
    treatment column is the active dummy (on only in the post period).
    """
    active = _as_int(df[treatment])
    ever = active.groupby(df[unit]).transform("max")
    return ever.astype(int)


def _derive_post(
    df: pd.DataFrame, *, time: str, unit: str, treatment: str
) -> pd.Series:
    """Post = periods at/after treatment onset, derived from the data.

    Only works when the treatment column *varies over time* within treated
    units (i.e. it is the active dummy, off pre-period and on post). If the
    treatment column is a time-invariant group indicator, onset is undefined
    and we refuse rather than guess — DiD needs a real post period.
    """
    times = pd.to_numeric(df[time], errors="coerce")
    active = _as_int(df[treatment])
    onset_times = times[active == 1]
    group = _group_indicator(df, unit=unit, treatment=treatment)

    # If treatment never turns off within treated units, it carries no timing.
    treated_rows = active[group == 1]
    if treated_rows.empty or treated_rows.nunique() < 2:
        raise ValueError(
            "cannot derive `post`: the treatment column does not vary over "
            "time within treated units, so treatment onset is undefined. "
            "Pass an explicit `post` column (0 = pre-period, 1 = post-period)."
        )

    intervention = onset_times.min()
    return (times >= intervention).astype(int)


def _z_for_level(ci_level: float) -> float:
    """Normal quantile for a two-sided interval at ``ci_level``."""
    common = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}
    if ci_level in common:
        return common[ci_level]
    # inverse-erf fallback for uncommon levels
    from math import sqrt

    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + ci_level / 2.0)


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
