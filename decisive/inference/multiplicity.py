"""Multiplicity correction — guards HTE and every subgroup analysis.

docs/design.md §5.2: there is no code path that returns a CATE or subgroup effect
without correction applied. §3.6: correction is not opt-in wherever subgroups
or heterogeneous effects are involved. This module is a hard dependency of
``segmentation/hte.py``.
"""

from __future__ import annotations

from typing import Literal, Sequence

Method = Literal["bonferroni", "benjamini_hochberg"]


def correct(
    p_values: Sequence[float], *, method: Method = "benjamini_hochberg"
) -> list[float]:
    """Return adjusted p-values across a family of tests.

    * ``bonferroni`` — controls family-wise error; conservative.
    * ``benjamini_hochberg`` — controls false discovery rate; the sensible
      default when scanning many subgroups.

    Adjusted values are clipped to ``[0, 1]``.
    """
    p = list(p_values)
    m = len(p)
    if m == 0:
        return []

    if method == "bonferroni":
        return [min(1.0, pv * m) for pv in p]

    if method == "benjamini_hochberg":
        order = sorted(range(m), key=lambda i: p[i])
        adjusted = [0.0] * m
        prev = 1.0
        # step-up from the largest p-value, enforcing monotonicity
        for rank in range(m, 0, -1):
            i = order[rank - 1]
            val = min(prev, p[i] * m / rank)
            adjusted[i] = val
            prev = val
        return [min(1.0, max(0.0, v)) for v in adjusted]

    raise ValueError(f"unknown correction method: {method!r}")
