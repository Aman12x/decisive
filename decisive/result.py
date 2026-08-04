"""The result object and verdict logic — Moment C (the decision handoff).

This module is the spine of the library. Every method plugs into the trust
layer defined here. The central inversion (docs/design.md §3.1) lives in
`derive_trust`: statistical significance can never override a design failure.
A blocking assumption failure caps trust at ``unreliable`` regardless of the
p-value, and an unreliable result never returns a ship/kill answer — it routes
back to ``plan/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

Severity = Literal["info", "warn", "block"]
Trust = Literal["strong", "moderate", "descriptive_only", "unreliable"]
Recommendation = Literal["ship", "kill", "inconclusive_run_a_real_test"]


@dataclass
class AssumptionCheck:
    """One assumption the design was tested against.

    ``severity`` is the *weight* of the check, not its result:

    * ``block`` — if this fails, no causal claim is defensible. Caps trust at
      ``unreliable`` and forces the effect to be reported descriptively.
    * ``warn`` — a soft caveat; erodes trust from ``strong`` to ``moderate``
      but does not invalidate the read.
    * ``info`` — reported for transparency; does not move trust.
    """

    name: str
    passed: bool
    severity: Severity
    detail: str

    def __post_init__(self) -> None:
        if self.severity not in ("info", "warn", "block"):
            raise ValueError(f"unknown severity: {self.severity!r}")

    @property
    def blocking_failure(self) -> bool:
        return self.severity == "block" and not self.passed

    @property
    def soft_failure(self) -> bool:
        return self.severity == "warn" and not self.passed


def derive_trust(assumptions: list[AssumptionCheck]) -> Trust:
    """Derive the trust level from the assumption checks — never asserted.

    Rules (docs/design.md §6):

    * Any failing ``block`` check → ``unreliable`` (design failure dominates).
    * Otherwise, each failing ``warn`` check knocks trust down one notch from
      ``strong`` → ``moderate``. We do not drop below ``moderate`` on soft
      failures alone; a pile of warnings is still a caveated read, not a
      broken design.
    * No soft failures → ``strong``.

    ``descriptive_only`` is not produced here — it is set by a method that
    explicitly declines to make a causal claim (e.g. clustering output).
    """
    if any(a.blocking_failure for a in assumptions):
        return "unreliable"
    if any(a.soft_failure for a in assumptions):
        return "moderate"
    return "strong"


def derive_recommendation(
    trust: Trust,
    effect: float,
    ci: tuple[float, float],
    *,
    min_effect: float = 0.0,
) -> Optional[Recommendation]:
    """Turn a read into ship / kill / inconclusive — gated on trust, never on
    the p-value alone (docs/design.md §3, §11).

    * ``unreliable`` / ``descriptive_only`` → ``inconclusive_run_a_real_test``.
      The design cannot support a decision; ``summary()`` routes back to plan/.
    * ``strong`` / ``moderate`` → decided by whether the confidence interval
      clears the user's cost threshold ``min_effect``:
        - CI entirely above +min_effect → ``ship``
        - CI entirely below -min_effect (or below 0 when min_effect == 0)
          → ``kill``
        - CI straddles the threshold → ``inconclusive_run_a_real_test``
          (the effect is not distinguishable from "not worth it").

    ``min_effect`` is the practically-meaningful effect size the user supplies.
    Its default of 0 means "any real directional move counts", which is the
    weakest possible bar — callers with a real cost model should pass their own.
    """
    if trust in ("unreliable", "descriptive_only"):
        return "inconclusive_run_a_real_test"

    lo, hi = ci
    threshold = abs(min_effect)
    if lo > threshold:
        return "ship"
    if hi < -threshold:
        return "kill"
    return "inconclusive_run_a_real_test"


@dataclass
class ExperimentResult:
    """The verdict carried back to the caller.

    Construct via :meth:`build` so trust and recommendation are *derived* from
    the assumption checks rather than passed in — that keeps the §3.1 inversion
    impossible to bypass by accident.
    """

    # the estimate
    effect: float
    ci: tuple[float, float]
    ci_level: float
    p_value: Optional[float]

    # what produced it
    design: str
    method: str
    n_used: int
    variance_reduction: Optional[float] = None

    # the trust layer
    trust: Trust = "unreliable"
    assumptions: list[AssumptionCheck] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    robustness: Optional[dict] = None

    # decision handoff
    recommendation: Optional[Recommendation] = None

    # plot-ready diagnostic payload (trajectories, permutation null, etc.).
    # Methods populate this so ``result.plot()`` can render design-specific
    # diagnostics without re-reading the data. Never feeds trust or the verdict.
    artifacts: Optional[dict] = None

    @classmethod
    def build(
        cls,
        *,
        effect: float,
        ci: tuple[float, float],
        ci_level: float,
        p_value: Optional[float],
        design: str,
        method: str,
        n_used: int,
        assumptions: list[AssumptionCheck],
        variance_reduction: Optional[float] = None,
        caveats: Optional[list[str]] = None,
        robustness: Optional[dict] = None,
        artifacts: Optional[dict] = None,
        min_effect: float = 0.0,
        descriptive_only: bool = False,
    ) -> "ExperimentResult":
        """Assemble a result with trust + recommendation derived, not asserted.

        Pass ``descriptive_only=True`` for methods that decline a causal claim
        (clustering, raw description). That forces trust to ``descriptive_only``
        and the recommendation to ``inconclusive_run_a_real_test`` no matter how
        clean the numbers look.
        """
        caveats = list(caveats or [])

        if descriptive_only:
            trust: Trust = "descriptive_only"
        else:
            trust = derive_trust(assumptions)

        # When a blocking check fails, the effect stands only as a description.
        if trust == "unreliable":
            caveats.insert(
                0,
                "A blocking design assumption failed — the number below is "
                "descriptive, not a causal estimate.",
            )

        recommendation = derive_recommendation(
            trust, effect, ci, min_effect=min_effect
        )

        return cls(
            effect=effect,
            ci=ci,
            ci_level=ci_level,
            p_value=p_value,
            design=design,
            method=method,
            n_used=n_used,
            variance_reduction=variance_reduction,
            trust=trust,
            assumptions=assumptions,
            caveats=caveats,
            robustness=robustness,
            recommendation=recommendation,
            artifacts=artifacts,
        )

    # ------------------------------------------------------------------ #
    # presentation
    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        """An analyst-readable verdict, not a table dump (docs/design.md §6)."""
        pct = int(round(self.ci_level * 100))
        lo, hi = self.ci
        lines = [
            f"Effect: {_fmt(self.effect)} "
            f"({pct}% CI: {_fmt(lo)} to {_fmt(hi)})  ·  design: {self.design}",
            f"Trust: {self.trust.upper()}",
        ]

        for a in self.assumptions:
            mark = "✓" if a.passed else ("⚠" if a.severity == "warn" else "✗")
            lines.append(f"  {mark} {a.detail}")

        if self.variance_reduction is not None:
            lines.append(
                f"  variance reduced {self.variance_reduction:.0%} vs. naive"
            )

        if self.robustness:
            m = self.robustness.get("overturn_multiplier")
            if m is not None and m != float("inf"):
                lines.append(
                    f"  Robustness: ~{m:.1f} standard errors of systematic bias "
                    "would be needed to erase this."
                )
            pp = self.robustness.get("placebo_p")
            if pp is not None and pp == pp:  # not NaN
                lines.append(f"  Placebo test: permutation p={pp:.3f}.")
            hm = self.robustness.get("honest_breakdown_M")
            if hm is not None:
                if hm != hm or hm == float("inf"):  # NaN/inf: no pre-trend to scale
                    lines.append(
                        "  HonestDiD: no pre-trend violation to scale against "
                        "(effectively robust)."
                    )
                else:
                    tag = "robust" if hm >= 1 else "fragile"
                    lines.append(
                        f"  HonestDiD ({tag}): survives a post-period trend "
                        f"violation up to ~{hm:.1f}× the largest pre-trend."
                    )

        for c in self.caveats:
            lines.append(f"  · {c}")

        lines.append("")
        lines.append(self._verdict_line())
        return "\n".join(lines)

    def _verdict_line(self) -> str:
        rec = self.recommendation
        if rec == "ship":
            return "→ Ship: the effect clears your threshold with room to spare."
        if rec == "kill":
            return "→ Kill: the effect is reliably below your threshold."
        # inconclusive / None
        if self.trust in ("unreliable", "descriptive_only"):
            return (
                "→ This design can't answer the question. See plan/holdout.py "
                "for the holdout that would — hold out a slice next cycle and "
                "re-run analyze()."
            )
        return (
            "→ Inconclusive: the interval straddles your threshold. Actionable "
            "signal is not there yet; consider a longer or larger holdout."
        )

    def plot(self):  # pragma: no cover - thin delegation
        from . import plotting

        return plotting.plot_result(self)

    def decide(self, **cost_kwargs):
        """Turn this read into a business-cost-gated decision (Moment C).

        Keyword arguments are passed to :func:`decisive.decision.decide`
        (``value_per_unit``, ``scale``, ``ship_cost``, ...).
        """
        from .decision import decide

        return decide(self, **cost_kwargs)

    def to_dict(self) -> dict:
        """A JSON-safe view of the verdict (excludes plot artifacts)."""
        def _num(x):
            return None if x is None else float(x)

        robustness = None
        if self.robustness is not None:
            robustness = {
                k: (_num(v) if isinstance(v, (int, float)) else v)
                for k, v in self.robustness.items()
                if not hasattr(v, "__len__") or isinstance(v, str)
            }
        return {
            "effect": _num(self.effect),
            "ci": [_num(self.ci[0]), _num(self.ci[1])],
            "ci_level": _num(self.ci_level),
            "p_value": _num(self.p_value),
            "design": self.design,
            "method": self.method,
            "n_used": int(self.n_used),
            "trust": self.trust,
            "recommendation": self.recommendation,
            "assumptions": [
                {"name": a.name, "passed": bool(a.passed), "severity": a.severity,
                 "detail": a.detail}
                for a in self.assumptions
            ],
            "caveats": list(self.caveats),
            "robustness": robustness,
        }


def _fmt(x: float) -> str:
    """Format an effect as a signed percentage-ish number for the summary."""
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:.3g}"
