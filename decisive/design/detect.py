"""Design detection — "what do I even have?" (CLAUDE.md §4, design/).

Inspects the columns the caller pointed at and decides which family of design
the data can support. This is deliberately conservative: when in doubt it
returns the *weaker* design so the router never over-claims.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

Design = str  # "randomized" | "difference_in_differences" | "its" | ...


def detect_design(
    data: pd.DataFrame,
    *,
    treatment: Optional[str] = None,
    outcome: str,
    time: Optional[str] = None,
    unit: Optional[str] = None,
    post: Optional[str] = None,
) -> Design:
    """Classify the available design from the data shape.

    Current logic (kept intentionally small for this build):

    * time + unit + one treated unit + controls → ``synthetic_control``
    * time + unit + several treated, varying adoption times → ``staggered_did``
    * time + unit + several treated, common timing → ``difference_in_differences``
    * time + unit + only treated units → ``its`` (no control group)
    * time, no unit → ``its`` (single interrupted series)
    * no time → ``prepost`` (cross-sectional, weakest)

    ``treatment`` is optional: a single interrupted series identifies its
    intervention through ``post`` timing, not a treated/control split, so ITS is
    reachable with no treatment column at all.

    Randomization detection (balance tests → ``randomized``) is a design/
    diagnostics concern and is left to a later build; this router assumes
    observational data, matching the no-infra default customer (CLAUDE.md §2).
    """
    _require_columns(data, [outcome])

    has_control = False
    if treatment is not None:
        _require_columns(data, [treatment])
        has_control = _as_binary(data[treatment]).nunique(dropna=True) > 1

    if time is not None and unit is not None:
        _require_columns(data, [time, unit])
        if has_control:
            # a single treated unit against many donors is synthetic control's
            # home turf; DiD is for several treated units.
            if treatment is not None and _n_treated_units(data, treatment, unit) == 1:
                return "synthetic_control"
            # several treated units adopting at different times → staggered.
            if treatment is not None and _adoption_times_vary(
                data, treatment=treatment, unit=unit, time=time, post=post
            ):
                return "staggered_did"
            return "difference_in_differences"
        return "its"

    if time is not None:
        _require_columns(data, [time])
        return "its"

    return "prepost"


def _n_treated_units(data: pd.DataFrame, treatment: str, unit: str) -> int:
    """Count distinct units that are ever treated."""
    tv = pd.to_numeric(data[treatment], errors="coerce").fillna(0)
    return int(data.loc[tv == 1, unit].nunique())


def _adoption_times_vary(
    data: pd.DataFrame, *, treatment: str, unit: str,
    time: Optional[str], post: Optional[str],
) -> bool:
    """True when treated units adopt at more than one distinct time.

    Onset comes from ``post`` (first post period per unit) if given, else from a
    time-varying treatment column. A time-invariant treatment with no ``post``
    carries no timing, so we report common timing (ordinary DiD).
    """
    if time is None:
        return False
    marker = post if post is not None else treatment
    if marker not in data.columns:
        return False
    active = pd.to_numeric(data[marker], errors="coerce").fillna(0)
    treated_active = data.loc[active == 1]
    if treated_active.empty:
        return False
    onsets = treated_active.groupby(unit)[time].min()
    return int(onsets.nunique()) > 1


def _require_columns(data: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KeyError(f"columns not found in data: {missing}")


def _as_binary(s: pd.Series) -> pd.Series:
    """Coerce a treatment flag to {0, 1}, accepting bool/int/str encodings."""
    if s.dtype == bool:
        return s.astype(int)
    return s
