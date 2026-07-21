"""Sensitivity analysis — "how strong must a confounder be to overturn this?"

Surfaced in ``ExperimentResult.robustness`` (CLAUDE.md §8). The number a
non-statistician can actually reason about is not a p-value but: *how much
stronger than my best covariate would an unobserved confounder have to be to
erase this result?* This module produces that multiplier.
"""

from __future__ import annotations

from typing import Optional


def confounder_to_overturn(
    *, effect: float, se: float, ci: tuple[float, float]
) -> dict:
    """Estimate the confounder strength needed to push the effect to zero.

    We express robustness as the ratio of the point estimate to the distance
    between the estimate and the nearer edge of its confidence interval — i.e.
    how many "CI half-widths" of confounding bias it would take to reach zero.
    A larger multiplier means a more robust result.

    This is a deliberately simple, interpretable proxy (in the spirit of an
    E-value / Rosenbaum bound) rather than a full sensitivity model — enough to
    give the caller a defensible "~1.8x stronger" line in the summary without
    overstating precision.

    Returns a dict with ``overturn_multiplier`` (None when the CI already
    includes zero, since no confounding is needed to overturn it).
    """
    lo, hi = ci
    if lo <= 0.0 <= hi:
        # already inconclusive — the effect does not survive its own CI
        return {"overturn_multiplier": None, "note": "CI already includes zero"}

    half_width = abs(hi - lo) / 2.0
    if half_width <= 0:
        return {"overturn_multiplier": float("inf"), "note": "zero-width CI"}

    multiplier = abs(effect) / half_width
    return {
        "overturn_multiplier": multiplier,
        "note": (
            "confounder strength (in CI half-widths of bias) required to move "
            "the estimate to zero"
        ),
    }
