"""Interrupted time series — a single series with an intervention over time.

The no-control-group design. There is no counterfactual unit, so the
counterfactual is the *extrapolated pre-intervention trend*. That makes ITS
structurally weaker than DiD, and this module is built to say so loudly:

    segmented estimate → identification checks (pre-trend curvature can BLOCK)
    → Prais-Winsten AR(1) GLS inference → placebo-in-time → trust → verdict.

The model is a segmented regression::

    y_t = b0 + b1 * t + b2 * post_t + b3 * post_t * (t - t0) + e_t

``b2`` is the immediate **level shift** at the intervention (the effect); ``b3``
is the change in slope. ITS residuals are serially correlated — the classic
pitfall that makes naive OLS SEs too small — so inference uses Prais-Winsten
AR(1) GLS (with a small-sample bias correction on the autocorrelation), which
models that structure directly. Even so, on a single short series the interval
can be optimistic; the residual-autocorrelation check says so out loud.

Two honest guardrails set ITS apart from a bare segmented regression:

* **Pre-trend curvature is a BLOCKING check** — the analog of parallel trends.
  If the pre-period is not well described by the straight line we extrapolate,
  the counterfactual is not credible and no level-shift claim is defensible.
* **No control group is a standing soft failure** — ITS caps at ``moderate``
  trust by construction; a concurrent event at the intervention can never be
  ruled out from one series.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..inference.tdist import t_ppf, t_two_sided_p
from ..result import AssumptionCheck, ExperimentResult
from . import sensitivity

_MIN_PRE_FOR_TREND = 3       # below this, no trend to extrapolate → block
_MIN_PRE_COMFORTABLE = 8     # below this, extrapolation is shaky → warn
_AUTOCORR_WARN = 0.35        # |lag-1 residual autocorrelation| worth flagging


def its(
    data: pd.DataFrame,
    *,
    outcome: str,
    time: str,
    post: Optional[str] = None,
    treatment: Optional[str] = None,
    min_effect: float = 0.0,
    ci_level: float = 0.95,
) -> ExperimentResult:
    """Estimate an interrupted-time-series level shift and return a verdict.

    The intervention is given by ``post`` (0 pre / 1 post); if omitted it is
    derived from ``treatment`` timing (the period at/after which ``treatment``
    is first active). Exactly one of ``post`` / ``treatment`` must let us locate
    the intervention.
    """
    if time is None:
        raise ValueError("interrupted time series requires a `time` column")

    df = data.copy()
    df["_t"] = pd.to_numeric(df[time], errors="coerce")
    df["_y"] = pd.to_numeric(df[outcome], errors="coerce")
    df["_post"] = _resolve_post(df, post=post, treatment=treatment, time="_t")
    df = df.dropna(subset=["_t", "_y"]).sort_values("_t")

    t = df["_t"].to_numpy(dtype=float)
    y = df["_y"].to_numpy(dtype=float)
    post = df["_post"].to_numpy(dtype=float)
    n_used = len(df)

    post_times = t[post == 1]
    if post_times.size == 0 or (post == 0).sum() == 0:
        raise ValueError("ITS needs both pre- and post-intervention periods")
    t0 = float(post_times.min())

    # --- segmented regression + Prais-Winsten AR(1) GLS inference --------- #
    # ITS residuals are serially correlated; model that structure directly (GLS)
    # rather than lean on OLS SEs that would be badly optimistic. rho is
    # bias-corrected for the small-sample downward bias of the AR(1) estimate.
    X = _segmented_design(t, post, t0)
    beta, se, rho_used, rho_raw = _prais_winsten(X, y)
    effect = float(beta[2])  # level shift at the intervention
    dof = max(n_used - X.shape[1], 1)
    crit = t_ppf(0.5 + ci_level / 2.0, dof)
    ci = (effect - crit * se, effect + crit * se)
    p_value = t_two_sided_p(effect / se if se > 0 else 0.0, dof)

    # --- assumption checks ------------------------------------------------- #
    checks: list[AssumptionCheck] = []
    caveats: list[str] = []

    n_pre = int((post == 0).sum())
    curv_passed, curv_p, curv_detail, curv_testable = _pretrend_curvature(
        t[post == 0], y[post == 0]
    )
    checks.append(
        AssumptionCheck(
            name="pretrend_linearity",
            passed=curv_passed,
            severity="block",  # the extrapolated counterfactual's identifying assumption
            detail=curv_detail,
        )
    )

    checks.append(
        AssumptionCheck(
            name="pre_period_length",
            passed=n_pre >= _MIN_PRE_COMFORTABLE,
            severity="warn" if n_pre >= _MIN_PRE_FOR_TREND else "block",
            detail=(
                f"{n_pre} pre-intervention periods — the extrapolated trend is "
                "shaky" if n_pre < _MIN_PRE_COMFORTABLE
                else f"{n_pre} pre-intervention periods available"
            ),
        )
    )

    # no control group: a standing soft failure. ITS caps at moderate.
    checks.append(
        AssumptionCheck(
            name="no_control_group",
            passed=False,
            severity="warn",
            detail=(
                "no control group — a concurrent event at the intervention cannot "
                "be ruled out; treat as moderate at best"
            ),
        )
    )

    checks.append(
        AssumptionCheck(
            name="residual_autocorrelation",
            passed=abs(rho_raw) < _AUTOCORR_WARN,
            severity="warn",
            detail=(
                f"serial correlation rho1={rho_raw:.2f} — modeled via Prais-Winsten "
                "AR(1) GLS; on a short series the CI can still be optimistic"
                if abs(rho_raw) >= _AUTOCORR_WARN
                else f"low serial correlation (rho1={rho_raw:.2f})"
            ),
        )
    )

    if n_pre < _MIN_PRE_COMFORTABLE:
        caveats.append(
            "Short pre-period: the counterfactual rests on extrapolating few "
            "points — consider a placebo-in-time check before trusting the size."
        )

    # --- robustness: placebo-in-time -------------------------------------- #
    placebo = _placebo_in_time(t, y, post, t0)
    robustness = sensitivity.robustness_report(
        effect=effect, se=se, ci=ci,
        permutation_p=placebo["placebo_p"],
    )
    robustness["placebo_max_pre_effect"] = placebo["max_abs"]

    artifacts = _build_its_artifacts(
        t=t, y=y, post=post, beta=beta, t0=t0, effect=effect, ci=ci,
        min_effect=min_effect, placebo=placebo,
        pretrend={"passed": curv_passed, "p_value": curv_p, "testable": curv_testable},
    )

    return ExperimentResult.build(
        effect=effect,
        ci=ci,
        ci_level=ci_level,
        p_value=p_value,
        design="interrupted-time-series",
        method="its_segmented_prais_winsten",
        n_used=n_used,
        assumptions=checks,
        caveats=caveats,
        robustness=robustness,
        artifacts=artifacts,
        min_effect=min_effect,
    )


# ---------------------------------------------------------------------------- #
# estimation
# ---------------------------------------------------------------------------- #
def _segmented_design(t: np.ndarray, post: np.ndarray, t0: float) -> np.ndarray:
    """[1, t, post, post*(t - t0)] — b2 is the level shift exactly at t0."""
    return np.column_stack([np.ones(len(t)), t, post, post * (t - t0)])


def _ols(X: np.ndarray, y: np.ndarray):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    return beta, resid, XtX_inv


def _prais_winsten(X: np.ndarray, y: np.ndarray):
    """Prais-Winsten AR(1) GLS for a segmented model.

    Estimate rho from the OLS residuals, bias-correct it for the small-sample
    downward bias of the AR(1) coefficient (~ ``(1 + 3*rho)/n``), quasi-difference
    the data (with the ``sqrt(1 - rho^2)`` scaling on the first observation), and
    refit by OLS on the transformed data. Returns
    ``(beta_gls, se_of_level_shift, rho_used, rho_raw)`` where ``rho_raw`` is the
    uncorrected residual autocorrelation (for the diagnostic check).
    """
    n, k = X.shape
    b = np.linalg.pinv(X.T @ X) @ X.T @ y
    u = y - X @ b
    denom = float(u[:-1] @ u[:-1])
    rho_raw = float(u[1:] @ u[:-1] / denom) if denom > 0 else 0.0
    rho = rho_raw + (1.0 + 3.0 * rho_raw) / n            # small-sample bias correction
    rho = max(min(rho, 0.99), -0.99)

    yt = y.astype(float).copy()
    Xt = X.astype(float).copy()
    yt[1:] = y[1:] - rho * y[:-1]
    Xt[1:] = X[1:] - rho * X[:-1]
    f = np.sqrt(max(1.0 - rho * rho, 1e-8))              # Prais-Winsten first-obs scaling
    yt[0] = f * y[0]
    Xt[0] = f * X[0]

    XtXi = np.linalg.pinv(Xt.T @ Xt)
    bg = XtXi @ Xt.T @ yt
    res = yt - Xt @ bg
    s2 = float(res @ res) / max(n - k, 1)
    se_eff = float(np.sqrt(max(XtXi[2, 2] * s2, 0.0)))
    return bg, se_eff, rho, rho_raw


# ---------------------------------------------------------------------------- #
# identification: pre-trend curvature (the blocking check)
# ---------------------------------------------------------------------------- #
def _pretrend_curvature(
    t_pre: np.ndarray, y_pre: np.ndarray
) -> tuple[bool, float, str, bool]:
    """Test whether the pre-period is linear (safe to extrapolate).

    Fit ``y ~ 1 + t + t^2`` on the pre-period and test the quadratic term. A
    significant curvature means the straight line we extrapolate as the
    counterfactual is misspecified — the level-shift estimate would absorb the
    bend as a spurious jump. Returns ``(passed, p, detail, testable)``.
    """
    n = len(t_pre)
    if n < 4:
        return (
            False, 0.0,
            "too few pre-periods to check the trend is linear — ITS not identified",
            False,
        )
    tc = t_pre - t_pre.mean()
    X = np.column_stack([np.ones(n), tc, tc**2])
    beta, resid, XtX_inv = _ols(X, y_pre)
    dof = max(n - 3, 1)
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(max(XtX_inv[2, 2] * sigma2, 1e-300))
    p = t_two_sided_p(beta[2] / se if se > 0 else 0.0, dof)
    passed = p >= 0.05
    if passed:
        detail = f"pre-trend is linear (curvature p={p:.2f}) — safe to extrapolate"
    else:
        detail = (
            f"pre-trend is curved (quadratic p={p:.2f}) — the extrapolated "
            "counterfactual is misspecified; the 'jump' may be the bend"
        )
    return passed, p, detail, True


def _placebo_in_time(
    t: np.ndarray, y: np.ndarray, post: np.ndarray, t0: float
) -> dict:
    """Fit fake interventions across the pre-period and collect their level shifts.

    If placing the intervention at an arbitrary pre-period point yields a jump
    as large as the real one, the real jump is not credible. Returns the placebo
    effects, their max magnitude, and a permutation-style p (fraction of placebo
    |effects| >= the real |effect|).
    """
    pre_mask = post == 0
    t_pre, y_pre = t[pre_mask], y[pre_mask]
    real = abs(float(_ols(_segmented_design(t, post, t0), y)[0][2]))
    effects = []
    uniq = np.unique(t_pre)
    # interior fake cutoffs with at least 3 points on each side
    for c in uniq:
        left = (t_pre < c).sum()
        right = (t_pre >= c).sum()
        if left >= 3 and right >= 3:
            fake_post = (t_pre >= c).astype(float)
            b = _ols(_segmented_design(t_pre, fake_post, float(c)), y_pre)[0]
            effects.append(float(b[2]))
    effects = np.asarray(effects, dtype=float)
    if effects.size == 0:
        return {"effects": effects, "max_abs": float("nan"), "placebo_p": float("nan")}
    max_abs = float(np.max(np.abs(effects)))
    placebo_p = (np.sum(np.abs(effects) >= real) + 1) / (effects.size + 1)
    return {"effects": effects, "max_abs": max_abs, "placebo_p": float(placebo_p)}


# ---------------------------------------------------------------------------- #
# plumbing
# ---------------------------------------------------------------------------- #
def _build_its_artifacts(
    *, t, y, post, beta, t0, effect, ci, min_effect, placebo, pretrend
) -> dict:
    """Payload for result.plot(): the series, the segmented fit, the
    extrapolated counterfactual, the placebo distribution."""
    X = _segmented_design(t, post, t0)
    fitted = X @ beta
    counterfactual = beta[0] + beta[1] * t  # pre-trend extended through the post period
    return {
        "kind": "its",
        "times": t,
        "y": y,
        "fitted": fitted,
        "counterfactual": counterfactual,
        "intervention_time": t0,
        "effect": effect,
        "ci": ci,
        "min_effect": min_effect,
        "placebo_effects": placebo["effects"],
        "pre_trend": pretrend,
    }


def _resolve_post(
    df: pd.DataFrame, *, post: Optional[str], treatment: Optional[str], time: str
) -> pd.Series:
    """Locate the intervention: use ``post`` if given, else derive from
    ``treatment`` timing (first period at which treatment is active)."""
    if post is not None:
        return _as_int(df[post])
    if treatment is not None:
        active = _as_int(df[treatment])
        if active.sum() == 0:
            raise ValueError("`treatment` is never active — cannot locate the intervention")
        onset = pd.to_numeric(df.loc[active == 1, time], errors="coerce").min()
        return (pd.to_numeric(df[time], errors="coerce") >= onset).astype(int)
    raise ValueError("interrupted time series needs `post` (or `treatment`) to mark the intervention")


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
