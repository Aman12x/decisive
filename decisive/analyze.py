"""Moment B — the router / front door for post-ship reads.

``analyze()`` inspects the shape of the data, decides which design it can
support, dispatches to the matching method, and returns an
:class:`~decisive.result.ExperimentResult`. The caller describes what they
have and what they want; the router picks the method (docs/design.md §3.3).

FIREWALL (docs/design.md §5.1): this module must never import descriptive
clustering. ``segmentation.descriptive`` is causally inert and cannot feed a
verdict. A test asserts this module does not import it.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .design import detect
from .result import ExperimentResult
from .tier1_observational import did as _did
from .tier1_observational import its as _its
from .tier1_observational import staggered as _staggered
from .tier1_observational import synthetic_control as _sc


def analyze(
    data: pd.DataFrame,
    *,
    treatment: Optional[str] = None,
    outcome: str,
    time: Optional[str] = None,
    unit: Optional[str] = None,
    post: Optional[str] = None,
    min_effect: float = 0.0,
    ci_level: float = 0.95,
) -> ExperimentResult:
    """Route a post-ship read to the right causal method and return a verdict.

    Parameters
    ----------
    data:
        Long-format observations.
    treatment:
        Column flagging treated units/rows (0/1 or boolean).
    outcome:
        The metric column.
    time:
        Optional time column. Presence of a time dimension unlocks panel
        designs (DiD, ITS, synthetic control).
    unit:
        Optional unit identifier (region, user, store). Needed for panel
        designs so pre/post can be aligned within a unit.
    post:
        Optional column (0/1) flagging the post-treatment period. If omitted
        for a panel design, the router derives it from ``treatment`` timing
        where possible.
    min_effect:
        Practically-meaningful effect size for the ship/kill gate. Passed
        through to the verdict layer; never used to relax an assumption.
    ci_level:
        Confidence level for the reported interval.

    Notes
    -----
    Four designs are wired end-to-end: difference-in-differences, staggered
    adoption (Callaway–Sant'Anna), synthetic control, and interrupted time
    series. Cross-sectional data (no time dimension) is refused with guidance
    rather than silently mis-dispatched.
    """
    if treatment is not None:
        detect._require_columns(data, [treatment])
        normalized = detect.normalize_treatment(data[treatment])
        if not normalized.equals(data[treatment]):
            data = data.assign(**{treatment: normalized})

    design = detect.detect_design(
        data, treatment=treatment, outcome=outcome, time=time, unit=unit, post=post
    )

    if design == "staggered_did":
        if treatment is None:
            raise ValueError("staggered adoption requires a `treatment` column")
        return _staggered.callaway_santanna(
            data,
            treatment=treatment,
            outcome=outcome,
            time=time,
            unit=unit,
            post=post,
            min_effect=min_effect,
            ci_level=ci_level,
        )

    if design == "difference_in_differences":
        if treatment is None:
            raise ValueError("difference-in-differences requires a `treatment` column")
        return _did.did(
            data,
            treatment=treatment,
            outcome=outcome,
            time=time,
            unit=unit,
            post=post,
            min_effect=min_effect,
            ci_level=ci_level,
        )

    if design == "synthetic_control":
        if treatment is None:
            raise ValueError("synthetic control requires a `treatment` column")
        return _sc.synthetic_control(
            data,
            treatment=treatment,
            outcome=outcome,
            time=time,
            unit=unit,
            post=post,
            min_effect=min_effect,
            ci_level=ci_level,
        )

    if design == "its":
        return _its.its(
            data,
            outcome=outcome,
            time=time,
            post=post,
            treatment=treatment,
            min_effect=min_effect,
            ci_level=ci_level,
        )

    # The only remaining design is cross-sectional ("prepost"): with no time
    # dimension the comparison rests on selection-on-observables, which this
    # release does not yet include. Refuse with guidance rather than mis-dispatch.
    raise NotImplementedError(
        "No time dimension was found, so this reduces to a cross-sectional "
        "comparison. A credible causal read then needs selection-on-observables "
        "(matching / inverse-propensity weighting), which this release does not "
        "yet include. To get a verdict now, add a time dimension — pre- and "
        "post-intervention periods, and ideally an untreated comparison group — "
        "so a difference-in-differences, interrupted-time-series, staggered, or "
        "synthetic-control design applies. See plan/holdout.py to set one up."
    )
