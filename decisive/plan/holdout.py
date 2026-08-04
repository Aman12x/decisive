"""Moment A — before the ship. Make a holdout cheap and costed.

This is the highest-leverage insertion point in the whole library (docs/design.md
§2): the expensive mistake is shipping to everyone because holding out "feels
like leaving money on the table". This module reframes that instinct by
putting a number on it — hold out this small slice, for about this long, and
you can detect an effect this size. An ``unreliable`` result from analyze()
routes back here.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

from statistics import NormalDist


@dataclass
class HoldoutPlan:
    holdout_fraction: float
    n_holdout: int
    n_treated: int
    days: int
    mde: float
    baseline_rate: float
    note: str

    def summary(self) -> str:
        return (
            f"Hold out {self.holdout_fraction:.0%} "
            f"(~{self.n_holdout:,} units) and run ~{self.days} day(s): "
            f"you can detect a lift of {self.mde:.1%} or larger "
            f"(baseline {self.baseline_rate:.1%}). {self.note}"
        )


def plan_holdout(
    *,
    daily_traffic: int,
    baseline_rate: float,
    holdout_fraction: float = 0.05,
    mde: float | None = None,
    days: int | None = None,
    alpha: float = 0.05,
    power: float = 0.80,
) -> HoldoutPlan:
    """Size a holdout for a proportion metric.

    Exactly one of ``mde`` or ``days`` should be pinned; the other is solved
    for. Pinning ``mde`` answers "how long must I hold out to catch a lift this
    small?"; pinning ``days`` answers "if I can only wait N days, what's the
    smallest lift I could catch?".

    The math is a standard two-proportion test with an unequal split: a small
    ``holdout_fraction`` control against the remaining treated majority. Small
    holdouts cost little exposure but need more time — which is exactly the
    tradeoff this surfaces.
    """
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in (0, 1)")
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be a proportion in (0, 1)")
    if (mde is None) == (days is None):
        raise ValueError("pin exactly one of `mde` or `days`; the other is solved")

    z_a = NormalDist().inv_cdf(1 - alpha / 2)
    z_b = NormalDist().inv_cdf(power)
    p = baseline_rate
    var = p * (1 - p)
    # allocation factor for unequal split: 1/f_ctrl + 1/f_treat
    f_ctrl = holdout_fraction
    f_treat = 1 - holdout_fraction
    alloc = (1 / f_ctrl) + (1 / f_treat)

    if mde is not None:
        # required total sample, then days from traffic
        delta = mde * p  # absolute effect from relative lift
        n_total = ceil((z_a + z_b) ** 2 * var * alloc / (delta ** 2))
        need_days = ceil(n_total / daily_traffic)
        resolved_days = need_days
        resolved_mde = mde
        note = "duration solved from your minimum detectable effect."
    else:
        n_total = daily_traffic * days
        delta = (z_a + z_b) * sqrt(var * alloc / n_total)
        resolved_mde = delta / p  # back to a relative lift
        resolved_days = days
        note = "minimum detectable effect solved from your time budget."

    n_holdout = int(round(n_total * holdout_fraction))
    n_treated = int(round(n_total * (1 - holdout_fraction)))

    return HoldoutPlan(
        holdout_fraction=holdout_fraction,
        n_holdout=n_holdout,
        n_treated=n_treated,
        days=resolved_days,
        mde=resolved_mde,
        baseline_rate=baseline_rate,
        note=note,
    )
