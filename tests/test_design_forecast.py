"""Moment A design forecast — the salvage penalty of skipping the holdout."""

import pytest

from decisive.plan.design_forecast import forecast_no_holdout


def test_forecast_quantifies_the_penalty():
    f = forecast_no_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05)
    assert f.holdout.mde == pytest.approx(0.05)
    assert f.confounding_bias > 0
    assert f.trust_ceiling == "moderate"
    s = f.summary()
    assert "Hold out" in s and "untestable" in s


def test_stronger_confounding_widens_the_penalty():
    weak = forecast_no_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05,
                               confounding_strength=0.3)
    strong = forecast_no_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05,
                                 confounding_strength=1.0)
    assert strong.confounding_bias > weak.confounding_bias
    assert strong.bias_vs_mde > weak.bias_vs_mde
