"""Ground-truth datasets for learning and method validation (docs/design.md §12).

Parameterizable data-generating processes with a *known* causal effect, so a
method can be watched recovering the truth when its assumptions hold and failing
when they don't — the pedagogical device the Python causal ecosystem lacks.

* :func:`make_did`              — 2×2 difference-in-differences (routes to a verdict)
* :func:`make_synthetic_control`— one treated unit + a donor pool (routes to a verdict)
* :func:`make_staggered`        — staggered adoption (fixture for the staggered method)
* :func:`make_confounded`       — cross-sectional selection-on-observables
* :func:`make_rdd`              — sharp regression discontinuity
* :func:`make_its`              — single-series interrupted time series
"""

from .dgp import (
    make_confounded,
    make_did,
    make_its,
    make_rdd,
    make_staggered,
    make_synthetic_control,
)

__all__ = [
    "make_did", "make_synthetic_control", "make_staggered",
    "make_confounded", "make_rdd", "make_its",
]
