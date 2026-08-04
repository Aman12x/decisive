"""Business-cost-gated decisions — Moment C economics (docs/design.md §2, ROADMAP M4).

The market gap no incumbent fills: turn a causal read into ship / don't-ship
against a **dollar cost of being wrong**, not a p-value and not a metric-unit
threshold. The caller supplies what a unit of effect is worth and what shipping
costs; this converts that into a *breakeven effect*, then decides — gated on the
trust layer, never on significance alone (the §3.1 inversion still rules).

The output is decision-ready and honest about risk: the expected value of
shipping, the probability it is net-positive, and the expected downside if you
ship and the effect comes in below breakeven (the classic Bayesian expected
loss). An ``unreliable`` design gets no dollar answer — it routes back to
``plan/`` like every other dead end in this library.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

from .result import ExperimentResult, Recommendation


@dataclass
class CostModel:
    """What a unit of effect is worth, and what shipping costs.

    ``value_per_unit`` — dollars gained per one unit of the outcome effect, per
    exposed unit (often 1.0 when the outcome is already in dollars).
    ``scale`` — how many units the decision rolls out to.
    ``ship_cost`` — fixed dollar cost of shipping (build, maintenance, risk).
    """

    value_per_unit: float
    scale: float = 1.0
    ship_cost: float = 0.0
    unit_label: str = "unit"
    currency: str = "$"

    def __post_init__(self) -> None:
        # The ship/kill geometry (CI vs breakeven) assumes more effect = more
        # dollars. A negative value would silently invert the verdict, so
        # refuse: when an increase in the outcome is *bad*, negate the outcome
        # before analysis instead.
        if self.value_per_unit <= 0:
            raise ValueError(
                "value_per_unit must be positive. If an increase in the "
                "outcome costs money (churn, latency), negate the outcome "
                "column before calling analyze() so effect and dollars point "
                "the same way."
            )
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    @property
    def value_per_unit_of_effect(self) -> float:
        """Total dollars per one unit of effect across the whole rollout."""
        return self.value_per_unit * self.scale

    @property
    def breakeven_effect(self) -> float:
        """The effect at which the rollout exactly pays for its ship cost."""
        denom = self.value_per_unit_of_effect
        if denom == 0:
            raise ValueError("value_per_unit * scale must be non-zero")
        return self.ship_cost / denom


@dataclass
class BusinessDecision:
    decision: Recommendation
    breakeven_effect: float
    expected_value: float
    p_net_positive: float
    expected_loss: float
    trust: str
    effect: float
    ci: tuple[float, float]
    se: float
    cost: CostModel

    def _money(self, x: float) -> str:
        return f"{self.cost.currency}{x:,.0f}"

    def summary(self) -> str:
        c = self.cost
        be = self.breakeven_effect
        lines = [
            f"Business decision: {self.decision.replace('_', ' ').upper()}",
            f"  Breakeven effect: {be:+.3g}  (covers the {self._money(c.ship_cost)} "
            f"ship cost across {c.scale:,.0f} {c.unit_label}s).",
            f"  Effect {self.effect:+.3g}  ·  expected value of shipping: "
            f"{self._money(self.expected_value)}.",
            f"  P(net-positive): {self.p_net_positive:.1%}  ·  expected downside "
            f"if you ship: {self._money(self.expected_loss)}.",
            "",
            self._verdict_line(),
        ]
        return "\n".join(lines)

    def _verdict_line(self) -> str:
        if self.decision == "ship":
            return (
                "→ Ship: the effect covers its cost with room to spare "
                f"(trust: {self.trust.upper()})."
            )
        if self.decision == "kill":
            return (
                "→ Don't ship: the effect is reliably below what it would cost "
                f"(trust: {self.trust.upper()})."
            )
        if self.trust in ("unreliable", "descriptive_only"):
            return (
                "→ This design can't support a dollar decision. See plan/holdout.py "
                "for the holdout that would."
            )
        return (
            "→ Inconclusive: the effect can't be told apart from 'not worth it'. "
            "A tighter read (longer or larger holdout) would decide it."
        )

    def plot(self):  # pragma: no cover - thin delegation
        from . import plotting

        return plotting.plot_decision(self)


def decide(
    result: ExperimentResult,
    *,
    value_per_unit: float,
    scale: float = 1.0,
    ship_cost: float = 0.0,
    unit_label: str = "unit",
    currency: str = "$",
) -> BusinessDecision:
    """Turn a causal read into a ship / don't-ship decision against a cost model.

    The recommendation is gated on trust: an ``unreliable`` or
    ``descriptive_only`` read never returns ship/kill, no matter how large the
    expected value looks. Otherwise the decision is one-sided around the
    breakeven effect — ship when the CI clears breakeven, don't-ship when it is
    reliably below, inconclusive when it straddles.
    """
    cost = CostModel(value_per_unit=value_per_unit, scale=scale, ship_cost=ship_cost,
                     unit_label=unit_label, currency=currency)
    breakeven = cost.breakeven_effect
    denom = cost.value_per_unit_of_effect

    lo, hi = result.ci
    z = NormalDist().inv_cdf(0.5 + result.ci_level / 2.0)
    se = (hi - lo) / (2.0 * z) if z > 0 else float("nan")

    if se and se > 0:
        d = (breakeven - result.effect) / se
        p_net_positive = 1.0 - NormalDist().cdf(d)
        # E[max(0, breakeven - effect)] for effect ~ N(mu, se): se*(d*Phi(d)+phi(d))
        shortfall = se * (d * NormalDist().cdf(d) + NormalDist().pdf(d))
    else:  # degenerate CI
        p_net_positive = 1.0 if result.effect > breakeven else 0.0
        shortfall = max(0.0, breakeven - result.effect)

    expected_value = denom * result.effect - cost.ship_cost
    expected_loss = abs(denom) * shortfall

    # trust gate first (the §3.1 inversion), then the one-sided breakeven logic
    if result.trust in ("unreliable", "descriptive_only"):
        decision: Recommendation = "inconclusive_run_a_real_test"
    elif lo > breakeven:
        decision = "ship"
    elif hi < breakeven:
        decision = "kill"
    else:
        decision = "inconclusive_run_a_real_test"

    return BusinessDecision(
        decision=decision, breakeven_effect=breakeven, expected_value=expected_value,
        p_net_positive=p_net_positive, expected_loss=expected_loss, trust=result.trust,
        effect=result.effect, ci=result.ci, se=se, cost=cost,
    )
