"""Design detection — "what do I even have?" (docs/design.md §4, design/).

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
    observational data, matching the no-infra default customer (docs/design.md §2).
    """
    _require_columns(data, [outcome])

    tv = None
    if treatment is not None:
        _require_columns(data, [treatment])
        tv = normalize_treatment(data[treatment])

    if time is not None and unit is not None:
        _require_columns(data, [time, unit])
        if tv is not None:
            # A control group means *never-treated donor units* — a treatment
            # flag that merely varies over time within one unit is an
            # interrupted series, not a comparison group.
            treated_units = set(data.loc[tv == 1, unit].dropna().unique())
            donor_units = set(data[unit].dropna().unique()) - treated_units
            if treated_units and donor_units:
                # a single treated unit against many donors is synthetic
                # control's home turf; DiD is for several treated units.
                if len(treated_units) == 1:
                    return "synthetic_control"
                # several treated units adopting at different times → staggered.
                if _adoption_times_vary(
                    data, treatment=treatment, unit=unit, time=time, post=post
                ):
                    return "staggered_did"
                return "difference_in_differences"
        return "its"

    if time is not None:
        _require_columns(data, [time])
        return "its"

    return "prepost"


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


_TRUTHY = {"1", "true", "t", "yes", "y", "treated", "treatment", "test"}
_FALSY = {"0", "false", "f", "no", "n", "control", "untreated", "placebo", "holdout"}


def normalize_treatment(s: pd.Series) -> pd.Series:
    """Coerce a treatment flag to {0, 1} ints — or refuse loudly.

    Accepts bool, numeric {0, 1}, and unambiguous two-level string encodings
    ("treated"/"control", "yes"/"no", …). Anything else raises: a silently
    miscoded treatment column turns a good dataset into a confident wrong
    answer, which is the one failure mode this library exists to prevent.
    """
    if s.dtype == bool:
        return s.astype(int)

    num = pd.to_numeric(s, errors="coerce")
    if not num.isna().all():
        values = set(num.dropna().unique())
        if values <= {0, 1}:
            return num.fillna(0).astype(int)
        raise ValueError(
            f"treatment column {s.name!r} must be coded 0/1 (or boolean); got "
            f"numeric values {sorted(values)[:6]}. Recode so 1 = treated, "
            f"0 = control."
        )

    lowered = s.astype(str).str.strip().str.lower()
    values = set(lowered.dropna().unique())
    truthy, falsy = values & _TRUTHY, values & _FALSY
    if values == truthy | falsy and len(truthy) <= 1 and len(falsy) <= 1:
        return lowered.isin(_TRUTHY).astype(int)
    raise ValueError(
        f"treatment column {s.name!r} has values {sorted(values)[:6]} that "
        f"cannot be safely mapped to treated/control. Recode it as 0/1 "
        f"(1 = treated) or use a recognized pair like 'treated'/'control'."
    )
