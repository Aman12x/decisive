"""Plotting attached to results (CLAUDE.md §4).

Kept dependency-light: matplotlib is imported lazily inside the function so the
core library has no hard plotting dependency. Stub-level for this build — draws
the effect and its confidence interval.
"""

from __future__ import annotations


def plot_result(result):  # pragma: no cover - visualization
    """Render an effect + CI forest-style point for an ExperimentResult."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "plotting requires matplotlib; install it or use result.summary()"
        ) from e

    fig, ax = plt.subplots(figsize=(6, 1.6))
    lo, hi = result.ci
    ax.plot([lo, hi], [0, 0], color="tab:blue", lw=2)
    ax.plot(result.effect, 0, "o", color="tab:blue")
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_yticks([])
    ax.set_title(f"{result.design} · trust: {result.trust}")
    ax.set_xlabel("effect")
    fig.tight_layout()
    return fig
