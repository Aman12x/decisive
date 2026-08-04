"""Descriptive clustering — "what groups exist?" (docs/design.md §7.1).

Causally inert. This module is FIREWALLED (docs/design.md §5.1): it must never be
imported by the router's causal path (`analyze.py`), because clustering output
can never feed an ``ExperimentResult`` or a verdict. Its job is targeting and
persona-building only, and it labels itself loudly as such.

A test asserts that `decisive.analyze` does not import this module.
"""

from __future__ import annotations


def describe_segments(*_args, **_kwargs):  # pragma: no cover
    """Produce targeting segments. NOT a causal method.

    Intentionally returns targeting-only descriptions and can never return an
    ExperimentResult. Scaffolded but not implemented in this build.
    """
    raise NotImplementedError(
        "descriptive clustering is scaffolded but not implemented; it is "
        "targeting-only and firewalled from the verdict path (docs/design.md §5.1)."
    )
