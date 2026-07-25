"""Business-cost-gated decisions (ROADMAP M4).

The white space: ship / don't-ship against a dollar cost of being wrong, still
gated on the trust layer (the §3.1 inversion), never on the expected value alone.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from decisive import CostModel, decide
from decisive.result import AssumptionCheck, ExperimentResult


def _result(effect, ci, *, trust_block_passes=True):
    return ExperimentResult.build(
        effect=effect, ci=ci, ci_level=0.95, p_value=0.01,
        design="difference-in-differences", method="did", n_used=100,
        assumptions=[AssumptionCheck(name="pt", passed=trust_block_passes,
                                     severity="block", detail="d")],
    )


# --------------------------------------------------------------------------- #
# the breakeven logic (one-sided around the cost threshold)
# --------------------------------------------------------------------------- #
def test_ship_when_ci_clears_breakeven():
    r = _result(3.0, (2.0, 4.0))
    bd = decide(r, value_per_unit=1.0, scale=1.0, ship_cost=1.0)  # breakeven 1.0
    assert bd.breakeven_effect == pytest.approx(1.0)
    assert bd.decision == "ship"
    assert bd.expected_value == pytest.approx(2.0)  # 1*3 - 1


def test_dont_ship_when_ci_below_breakeven():
    r = _result(3.0, (2.0, 4.0))
    bd = decide(r, value_per_unit=1.0, scale=1.0, ship_cost=5.0)  # breakeven 5.0
    assert bd.decision == "kill"  # positive effect, but reliably below its cost


def test_inconclusive_when_straddling_breakeven():
    r = _result(3.0, (1.0, 5.0))
    bd = decide(r, value_per_unit=1.0, scale=1.0, ship_cost=3.0)  # breakeven 3.0
    assert bd.decision == "inconclusive_run_a_real_test"


# --------------------------------------------------------------------------- #
# the trust gate survives the dollar layer (§3.1)
# --------------------------------------------------------------------------- #
def test_unreliable_never_ships_however_large_the_value():
    r = _result(50.0, (40.0, 60.0), trust_block_passes=False)  # huge, but broken design
    assert r.trust == "unreliable"
    bd = decide(r, value_per_unit=1000.0, scale=1_000_000, ship_cost=0.0)
    assert bd.decision == "inconclusive_run_a_real_test"
    assert "plan/holdout" in bd.summary()


# --------------------------------------------------------------------------- #
# risk quantities
# --------------------------------------------------------------------------- #
def test_expected_loss_nonnegative_and_probability_bounded():
    r = _result(3.0, (1.0, 5.0))
    bd = decide(r, value_per_unit=2.0, scale=10.0, ship_cost=40.0)  # breakeven 2.0
    assert bd.expected_loss >= 0.0
    assert 0.0 <= bd.p_net_positive <= 1.0


def test_costmodel_rejects_zero_denominator():
    with pytest.raises(ValueError):
        CostModel(value_per_unit=0.0, scale=1.0).breakeven_effect


def test_result_decide_method_matches_free_function():
    r = _result(3.0, (2.0, 4.0))
    a = r.decide(value_per_unit=1.0, ship_cost=1.0)
    b = decide(r, value_per_unit=1.0, ship_cost=1.0)
    assert a.decision == b.decision and a.breakeven_effect == b.breakeven_effect


# --------------------------------------------------------------------------- #
# serialization + plotting
# --------------------------------------------------------------------------- #
def test_to_dict_is_json_serializable():
    r = _result(3.0, (2.0, 4.0))
    d = r.to_dict()
    s = json.dumps(d)  # must not raise
    assert json.loads(s)["design"] == "difference-in-differences"
    assert d["trust"] == "strong"


def test_decision_plot_builds():
    r = _result(3.0, (1.5, 4.5))
    bd = decide(r, value_per_unit=1.0, ship_cost=3.0)
    fig = bd.plot()
    try:
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)
