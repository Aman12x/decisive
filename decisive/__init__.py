"""decisive — a causal-read and cheap-experimentation toolkit.

Package name is a placeholder (CLAUDE.md §4). The documented entry point is
``plan/`` (Moment A), not ``analyze()`` — onboarding leads with the thing that
prevents the pre-ship mistake, not the thing that cleans up after it.
"""

from .analyze import analyze
from .decision import CostModel, decide
from .result import AssumptionCheck, ExperimentResult
from .tier1_observational.honest_did import honest_did_sensitivity

__all__ = [
    "analyze", "ExperimentResult", "AssumptionCheck", "honest_did_sensitivity",
    "decide", "CostModel",
]
__version__ = "0.0.1"
