"""Moment B — the router / front door for post-ship reads.

``analyze()`` inspects the shape of the data, decides which design it can
support, dispatches to the matching method, and returns an
:class:`~decisive.result.ExperimentResult`. The caller describes what they
have and what they want; the router picks the method (CLAUDE.md §3.3).

FIREWALL (CLAUDE.md §5.1): this module must never import descriptive
clustering. ``segmentation.descriptive`` is causally inert and cannot feed a
verdict. A test asserts this module does not import it.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .design import detect
from .result import ExperimentResult
from .tier1_observational import did as _did


def analyze(
    data: pd.DataFrame,
    *,
    treatment: str,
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
    Only the difference-in-differences path is wired end-to-end in this build
    (the sharpest Tier-1 wedge, CLAUDE.md §10.2). Other designs are detected
    and reported as not-yet-available rather than silently mis-dispatched.
    """
    design = detect.detect_design(
        data, treatment=treatment, outcome=outcome, time=time, unit=unit
    )

    if design == "difference_in_differences":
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

    raise NotImplementedError(
        f"Detected design {design!r}, which is not wired in this build. "
        "Only difference-in-differences is available end-to-end so far; "
        "the router refuses to mis-dispatch to a method it can't stand behind."
    )
