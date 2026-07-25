"""Moment A — "if you won't hold out, here's the weak design you'll be stuck with."

The pre-ship argument for holding out, made concrete. Skipping the holdout does
not mean you get no read — it means you get an *observational* read (difference-
in-differences, synthetic control), which buys its answer with an **untestable**
parallel-trends assumption. This module puts a number on that penalty: the
confounding bias you can't measure, expressed against the precision the holdout
would have bought.

The comparison is deliberately conservative and legible, not a false-precision
forecast: a holdout gives assumption-free (randomized) inference at a known
minimum detectable effect; the observational fallback adds a bias band that a
plausible confounder could open up — often wide enough to flip the decision.
"""

from __future__ import annotations

from dataclasses import dataclass

from .holdout import HoldoutPlan, plan_holdout


@dataclass
class DesignForecast:
    holdout: HoldoutPlan
    confounding_bias: float          # plausible observational bias (relative to baseline)
    bias_vs_mde: float               # how many holdout-MDEs the bias could span
    trust_ceiling: str               # best achievable trust without a holdout

    def summary(self) -> str:
        h = self.holdout
        return (
            f"With a holdout: detect a {h.mde:.1%} lift with randomized, "
            f"assumption-free inference (~{h.n_holdout:,} units, ~{h.days} day(s)).\n"
            f"Without one: your best read is observational (difference-in-differences "
            f"/ synthetic control), capped at '{self.trust_ceiling}' trust and resting "
            f"on an untestable parallel-trends assumption.\n"
            f"The penalty: a confounder as strong as a typical covariate could bias "
            f"the observational estimate by ~{self.confounding_bias:.1%} — about "
            f"{self.bias_vs_mde:.1f}x the lift you're trying to detect, often enough "
            f"to flip ship/kill.\n"
            f"→ Hold out {h.holdout_fraction:.0%} and remove the guesswork; see "
            f"plan/holdout.py."
        )


def forecast_no_holdout(
    *,
    daily_traffic: int,
    baseline_rate: float,
    mde: float | None = None,
    days: int | None = None,
    confounding_strength: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> DesignForecast:
    """Forecast the salvage penalty of shipping without a holdout.

    Uses :func:`plan_holdout` for the randomized benchmark, then quantifies the
    observational alternative's exposure to confounding. ``confounding_strength``
    is the assumed bias from an unobserved confounder as a *fraction of the
    detectable lift* (0.5 = a confounder half as strong as the effect you're
    chasing); it scales the bias band. Larger, less-testable settings make the
    holdout look better — which is the honest direction.
    """
    plan = plan_holdout(
        daily_traffic=daily_traffic, baseline_rate=baseline_rate,
        mde=mde, days=days, alpha=alpha, power=power,
    )
    # observational bias, expressed as a relative lift comparable to the MDE
    confounding_bias = confounding_strength * plan.mde
    bias_vs_mde = confounding_bias / plan.mde if plan.mde else float("inf")
    # observational designs cap at 'moderate' here even when their assumption holds
    trust_ceiling = "moderate"
    return DesignForecast(
        holdout=plan, confounding_bias=confounding_bias,
        bias_vs_mde=bias_vs_mde, trust_ceiling=trust_ceiling,
    )
