"""decisive — a causal-read and cheap-experimentation toolkit.

Package name is a placeholder (CLAUDE.md §4). The documented entry point is
``plan/`` (Moment A), not ``analyze()`` — onboarding leads with the thing that
prevents the pre-ship mistake, not the thing that cleans up after it.
"""

from .analyze import analyze
from .result import AssumptionCheck, ExperimentResult

__all__ = ["analyze", "ExperimentResult", "AssumptionCheck"]
__version__ = "0.0.1"
