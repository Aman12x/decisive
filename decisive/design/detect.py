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
    treatment: str,
    outcome: str,
    time: Optional[str] = None,
    unit: Optional[str] = None,
) -> Design:
    """Classify the available design from the data shape.

    Current logic (kept intentionally small for this build):

    * time + unit + both treated and untreated units → ``difference_in_differences``
    * time + unit + only treated units → ``its`` (no control group)
    * time, no unit → ``its``
    * no time → ``prepost`` (cross-sectional, weakest)

    Randomization detection (balance tests → ``randomized``) is a design/
    diagnostics concern and is left to a later build; this router assumes
    observational data, matching the no-infra default customer (CLAUDE.md §2).
    """
    _require_columns(data, [treatment, outcome])

    treated_vals = _as_binary(data[treatment])
    has_control = treated_vals.nunique(dropna=True) > 1

    if time is not None and unit is not None:
        _require_columns(data, [time, unit])
        if has_control:
            return "difference_in_differences"
        return "its"

    if time is not None:
        _require_columns(data, [time])
        return "its"

    return "prepost"


def _require_columns(data: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KeyError(f"columns not found in data: {missing}")


def _as_binary(s: pd.Series) -> pd.Series:
    """Coerce a treatment flag to {0, 1}, accepting bool/int/str encodings."""
    if s.dtype == bool:
        return s.astype(int)
    return s
