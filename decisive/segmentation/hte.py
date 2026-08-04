"""Heterogeneous treatment effects — "who did this work for?" (docs/design.md §7.2).

Requires an established effect and a valid design first. HARD-DEPENDS on
``inference/multiplicity`` (docs/design.md §5.2): there is no code path here that
returns a CATE or subgroup effect without multiplicity correction applied.
Each subgroup is reported with its own uncertainty — never a single
cherry-picked winner.

Stub — scaffolded per docs/design.md §4/§10; the estimators (causal forest, S/T/X
learners) land in a later build, but the multiplicity dependency is wired now
so the firewall test passes and the correction can never be bypassed later.
"""

from __future__ import annotations

from ..inference import multiplicity


def estimate_cate(*_args, **_kwargs):  # pragma: no cover
    raise NotImplementedError(
        "HTE estimators are scaffolded but not implemented in this build. "
        "When implemented, every returned subgroup effect passes through "
        "multiplicity.correct (docs/design.md §5.2)."
    )


# reference the dependency so it cannot be tree-shaken / forgotten
_REQUIRED_CORRECTION = multiplicity.correct
