"""DiD end-to-end (docs/design.md §10.2) — estimate -> checks -> verdict -> routing."""

import numpy as np
import pandas as pd
import pytest

from decisive import analyze
from decisive.tier1_observational import did as did_mod


def _panel(effect, *, n_units=8, n_periods=8, treat_frac=0.5, diverging=False, seed=0):
    """Build a synthetic panel with a known DiD effect.

    ``diverging=True`` injects a pre-treatment trend divergence between treated
    and control (breaks parallel trends).
    """
    rng = np.random.default_rng(seed)
    rows = []
    intervention = n_periods // 2
    treated_units = set(range(int(n_units * treat_frac)))
    for u in range(n_units):
        base = rng.normal(10, 1)
        treated = u in treated_units
        for t in range(n_periods):
            post = 1 if t >= intervention else 0
            y = base + 0.2 * t + rng.normal(0, 0.3)
            if diverging and treated:
                y += 0.6 * t  # pre-existing divergence
            if treated and post:
                y += effect
            rows.append(
                dict(unit=u, period=t, treat=int(treated), post=post, y=y)
            )
    return pd.DataFrame(rows)


def test_did_recovers_known_effect():
    df = _panel(effect=3.0, seed=1)
    r = did_mod.did(df, treatment="treat", outcome="y", time="period", unit="unit", post="post")
    assert r.design == "difference-in-differences"
    assert r.effect == pytest.approx(3.0, abs=0.6)
    assert r.ci[0] < r.effect < r.ci[1]


def test_parallel_trends_pass_yields_actionable_trust():
    df = _panel(effect=3.0, seed=2)
    r = did_mod.did(df, treatment="treat", outcome="y", time="period", unit="unit", post="post")
    pt = next(a for a in r.assumptions if a.name == "parallel_trends")
    assert pt.passed
    assert r.trust in ("strong", "moderate")
    assert r.recommendation in ("ship", "kill", "inconclusive_run_a_real_test")


def test_broken_parallel_trends_blocks_and_routes_back_to_plan():
    df = _panel(effect=3.0, diverging=True, seed=3)
    r = did_mod.did(df, treatment="treat", outcome="y", time="period", unit="unit", post="post")
    pt = next(a for a in r.assumptions if a.name == "parallel_trends")
    assert not pt.passed
    assert pt.severity == "block"
    assert r.trust == "unreliable"
    assert r.recommendation == "inconclusive_run_a_real_test"
    assert "plan/holdout" in r.summary()


def test_few_controls_warns_but_does_not_block():
    # only 1 treated unit, rest controls -> plenty of controls; flip it:
    df = _panel(effect=2.0, n_units=6, treat_frac=5 / 6, seed=4)  # 1 control
    r = did_mod.did(df, treatment="treat", outcome="y", time="period", unit="unit", post="post")
    warn = next(a for a in r.assumptions if a.name == "control_group_size")
    assert not warn.passed
    assert warn.severity == "warn"
    # a warn failure alone must not push trust to unreliable
    assert r.trust != "unreliable" or any(
        a.blocking_failure for a in r.assumptions
    )


def test_router_dispatches_panel_to_did():
    df = _panel(effect=2.5, seed=5)
    r = analyze(df, treatment="treat", outcome="y", time="period", unit="unit", post="post")
    assert r.method == "did_ols_interaction"


def test_robustness_multiplier_present_for_clear_effect():
    df = _panel(effect=4.0, seed=6)
    r = did_mod.did(df, treatment="treat", outcome="y", time="period", unit="unit", post="post")
    assert r.robustness is not None
    assert r.robustness.get("overturn_multiplier") is not None
