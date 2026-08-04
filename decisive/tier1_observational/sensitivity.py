"""Sensitivity / robustness — "what would it take to overturn this?"

Surfaced in ``ExperimentResult.robustness`` (docs/design.md §8). For a
non-statistician the useful robustness statement is not a p-value but a
concrete "how much would have to be wrong to erase this result." For DiD
without covariates we give three grounded, honest numbers rather than a fake
E-value:

* ``overturn_multiplier`` — how many standard errors of systematic bias it
  would take to push the point estimate to zero (``|effect| / se``). This is a
  legitimate, unit-free robustness proxy: bigger means more room before a bias
  erases the effect.
* ``breakdown_bias`` — the same thing in the outcome's own units: the smallest
  systematic bias (distance from the nearer CI edge to zero) that would make the
  result no longer clear.
* ``placebo_p`` — the design-based permutation p-value, carried through so the
  robustness story does not rest on the analytic CI alone.

We deliberately do **not** dress this up as a Rosenbaum bound / E-value, which
would require a covariate model this path does not have. Overstating precision
is exactly the "confident wrong answer" footgun the library exists to avoid.
"""

from __future__ import annotations

from typing import Optional


def robustness_report(
    *,
    effect: float,
    se: float,
    ci: tuple[float, float],
    permutation_p: Optional[float] = None,
    se_inflation: Optional[float] = None,
) -> dict:
    """Build the robustness dict for an ``ExperimentResult``.

    ``overturn_multiplier`` is ``None`` when the CI already includes zero (no
    bias is needed to overturn a result that isn't clear in the first place).
    """
    lo, hi = ci
    report: dict = {}
    if permutation_p is not None:
        report["placebo_p"] = permutation_p
    if se_inflation is not None:
        report["se_inflation_vs_classical"] = se_inflation

    if lo <= 0.0 <= hi:
        report["overturn_multiplier"] = None
        report["note"] = "CI already includes zero — the effect is not clear on its own"
        return report

    if se <= 0:
        report["overturn_multiplier"] = float("inf")
        report["note"] = "degenerate zero standard error"
        return report

    report["overturn_multiplier"] = abs(effect) / se
    report["breakdown_bias"] = min(abs(lo), abs(hi))
    report["note"] = (
        "standard errors of systematic bias required to move the estimate to zero"
    )
    return report


# Backwards-compatible thin wrapper (older callers / docs referenced this name).
def confounder_to_overturn(
    *, effect: float, se: float, ci: tuple[float, float]
) -> dict:
    """Deprecated alias — use :func:`robustness_report`."""
    return robustness_report(effect=effect, se=se, ci=ci)
