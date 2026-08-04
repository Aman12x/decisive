"""Treatment-column encodings must route correctly or refuse loudly.

Regression tests for the pre-release fixes: a "treated"/"control" string
column used to pass the control-group check but coerce to all-zeros downstream,
returning a confident effect=0.0 / unreliable verdict on perfectly good data —
the exact silent failure this library exists to prevent.
"""

import numpy as np
import pandas as pd
import pytest

from decisive import analyze
from decisive.datasets import make_did
from decisive.decision import CostModel
from decisive.design.detect import detect_design, normalize_treatment

KW = dict(treatment="treated", outcome="y", time="period", unit="unit", post="post")


def test_string_treatment_matches_numeric_result():
    clean = make_did(true_effect=3.0, parallel_trends=True, seed=11)
    numeric = analyze(clean, **KW)

    as_str = clean.assign(treated=clean["treated"].map({1: "treated", 0: "control"}))
    stringy = analyze(as_str, **KW)

    assert stringy.design == numeric.design
    assert stringy.trust == numeric.trust == "strong"
    assert stringy.effect == pytest.approx(numeric.effect)


def test_boolean_treatment_matches_numeric_result():
    clean = make_did(true_effect=3.0, parallel_trends=True, seed=11)
    numeric = analyze(clean, **KW)
    boolean = analyze(clean.assign(treated=clean["treated"].astype(bool)), **KW)
    assert boolean.effect == pytest.approx(numeric.effect)
    assert boolean.trust == numeric.trust


def test_unmappable_string_treatment_refuses_loudly():
    clean = make_did(true_effect=3.0, parallel_trends=True, seed=11)
    bad = clean.assign(treated=clean["treated"].map({1: "arm_b", 0: "arm_a"}))
    with pytest.raises(ValueError, match="cannot be safely mapped"):
        analyze(bad, **KW)


def test_one_two_numeric_coding_refuses_loudly():
    clean = make_did(true_effect=3.0, parallel_trends=True, seed=11)
    bad = clean.assign(treated=clean["treated"] + 1)  # 1/2 coding
    with pytest.raises(ValueError, match="must be coded 0/1"):
        analyze(bad, **KW)


def test_normalize_treatment_values():
    s = pd.Series(["Treated", " control ", "treated", "control"])
    assert normalize_treatment(s).tolist() == [1, 0, 1, 0]


def test_single_unit_time_varying_treatment_routes_to_its():
    # One unit whose treatment switches on over time has no donor pool: this
    # used to classify as synthetic control and crash with ZeroDivisionError.
    t = np.arange(20)
    df = pd.DataFrame(
        {
            "unit": "only",
            "t": t,
            "treat": (t >= 10).astype(int),
            "y": 1.0 + 0.1 * t + 2.0 * (t >= 10) + np.random.default_rng(0).normal(0, 0.1, 20),
        }
    )
    assert (
        detect_design(df, treatment="treat", outcome="y", time="t", unit="unit")
        == "its"
    )
    result = analyze(df, treatment="treat", outcome="y", time="t", unit="unit", post="treat")
    assert result.design == "interrupted-time-series"


def test_cost_model_rejects_non_positive_value_per_unit():
    # A negative value silently inverted ship/kill before the guard existed.
    with pytest.raises(ValueError, match="must be positive"):
        CostModel(value_per_unit=-10.0)
    with pytest.raises(ValueError, match="must be positive"):
        CostModel(value_per_unit=0.0)
