# decisive

[![Tests](https://github.com/Aman12x/decisive/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Aman12x/decisive/actions/workflows/tests.yml)
[![PyPI Version](https://img.shields.io/pypi/v/decisive.svg)](https://pypi.org/project/decisive/)
[![Python Versions](https://img.shields.io/pypi/pyversions/decisive.svg)](https://pypi.org/project/decisive/)
[![License](https://img.shields.io/pypi/l/decisive.svg)](https://github.com/Aman12x/decisive/blob/main/LICENSE)

**A causal-read toolkit that returns a verdict, not a number — and tells you when *not* to trust it.**

`decisive` is a Python library for causal inference on observational data, built for
teams without experimentation infrastructure. You describe the data you have; it selects
the appropriate quasi-experimental design, tests the identifying assumptions, and returns
an effect estimate with a **trust level** and a **ship / don't-ship recommendation** — or
refuses, with guidance toward a design that could answer the question.

Where most causal libraries are estimation engines that assume you have already chosen a
design and can read a coefficient table, `decisive` covers the steps around estimation:
design selection, assumption checking, robustness, and the final decision. Its core rule:
**statistical significance never overrides a design failure.** A confounded estimate with
`p < 0.001` still comes back `unreliable`.

## Key features

- **Automatic design selection** — the router classifies your data's shape and dispatches
  to difference-in-differences, staggered adoption (Callaway–Sant'Anna), synthetic
  control, or interrupted time series.
- **Blocking assumption checks** — a failed identifying assumption (e.g. diverging
  pre-trends) invalidates the causal claim rather than appearing as a footnote.
- **A uniform result object** — every method returns the same `ExperimentResult` with
  `summary()`, `plot()`, `to_dict()`, and `decide()`.
- **Interpretable robustness** — confounder-to-overturn bounds, placebo tests, and a
  HonestDiD-style (Rambachan–Roth) breakdown value, not just p-values.
- **Cost-based decisions** — `decide()` gates ship / don't-ship on the dollar cost of
  being wrong, while still respecting the trust layer.
- **Experiment planning** — holdout sizing and a forecast of the inferential penalty of
  *not* holding out.
- **Ground-truth teaching datasets** — data generators with a known true effect and a
  knob that breaks each design's identifying assumption.
- **Lightweight** — runtime dependencies are NumPy and pandas only; matplotlib is
  optional for plots.

## Installation

```bash
pip install decisive             # runtime deps: numpy + pandas
pip install "decisive[plot]"     # + matplotlib, for result.plot() / decision.plot()
```

Python 3.10+ is supported.

## Quick start

Generate data with a known effect, then watch the verdict track it — or refuse it:

```python
from decisive.datasets import make_did
from decisive import analyze

# same true effect (+3.0) both times; the second injects a pre-existing trend
clean  = make_did(true_effect=3.0, parallel_trends=True,  seed=11)
broken = make_did(true_effect=3.0, parallel_trends=False, seed=11)

analyze(clean,  treatment="treated", outcome="y", time="period", unit="unit", post="post").trust
# 'strong'      → the effect is trustworthy

analyze(broken, treatment="treated", outcome="y", time="period", unit="unit", post="post").trust
# 'unreliable'  → the estimate is biased (~+5.7, p≈0.000) and decisive refuses it
```

The broken read looks maximally significant. It is refused because the treated group was
already diverging from control before treatment — significance cannot launder a broken
design.

A full read returns an interpretable verdict:

```python
result = analyze(data, treatment="region_treated", outcome="revenue",
                 time="week", unit="region", post="post", min_effect=0.01)
print(result.summary())
```

```
Effect: +3.08 (95% CI: +2.71 to +3.44)  ·  design: difference-in-differences
Trust: STRONG
  ✓ parallel pre-trends hold (p=0.80)
  ✓ 18 control units available
  ✓ 24 clusters — cluster-robust inference is sound
  Robustness: ~17.5 standard errors of systematic bias would be needed to erase this.
  Placebo test: permutation p=0.000.
  HonestDiD (robust): survives a post-period trend violation up to ~7.9× the largest pre-trend.

→ Ship: the effect clears your threshold with room to spare.
```

And converts into a business decision against a cost model:

```python
decision = result.decide(value_per_unit=2.0, scale=50_000, ship_cost=40_000, unit_label="user")
print(decision.summary())
```

```
Business decision: SHIP
  Breakeven effect: +0.4  (covers the $40,000 ship cost across 50,000 users).
  Effect +3.08  ·  expected value of shipping: $267,669.
  P(net-positive): 100.0%  ·  expected downside if you ship: $0.

→ Ship: the effect covers its cost with room to spare (trust: STRONG).
```

An `unreliable` read returns `inconclusive` regardless of the expected value — the trust
gate survives the dollar layer.

## Supported designs

`analyze()` selects the design from the data's shape:

| Data shape | Design | Estimator | Identifying check (can **block**) |
|---|---|---|---|
| Several treated units, common treatment timing, with controls | Difference-in-differences | 2×2 OLS interaction | parallel pre-trends |
| Several treated units, varying adoption times, with controls | Staggered adoption (Callaway–Sant'Anna) | group-time ATT(g,t) | pre-period ATT(g,t) |
| One treated unit + a donor pool | Synthetic control | simplex-weighted donors | pre-period fit quality |
| A single interrupted series (no control group) | Interrupted time series | segmented regression | pre-trend curvature |
| No time dimension | *refused, with guidance* | — | — |

Method details:

- **Difference-in-differences** — cluster-robust standard errors with a Student-t(G−1)
  critical value, a wild cluster bootstrap CI when clusters are few, and a
  permutation/placebo cross-check. The pre-trends test is power-aware: `p ≥ 0.05` is not
  a pass if the test was too weak to rule out a trend large enough to fabricate the
  effect.
- **Staggered adoption** — Callaway–Sant'Anna group-time ATT(g,t) with not-yet-treated
  comparisons and cluster-bootstrap inference; avoids the two-way-fixed-effects bias
  under dynamic effects (Goodman-Bacon).
- **Synthetic control** — simplex-constrained donor weights with placebo-in-space
  permutation inference; blocks when the donor pool cannot reconstruct the treated
  unit's pre-period.
- **Interrupted time series** — segmented regression with Prais-Winsten AR(1) GLS
  inference and placebo-in-time robustness; capped at `moderate` trust by construction,
  as a single series has no control group.

## Experiment planning

Size a holdout before shipping, and quantify the cost of not running one:

```python
from decisive.plan import plan_holdout

print(plan_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05).summary())
# Hold out 5% (~79,315 units) and run ~80 day(s): you can detect a lift of 5.0%
# or larger (baseline 4.0%).
```

```python
from decisive.plan.design_forecast import forecast_no_holdout

print(forecast_no_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05).summary())
# With a holdout: detect a 5.0% lift with randomized, assumption-free inference ...
# Without one: your best read is observational ... capped at 'moderate' trust ...
```

## The trust model

`trust` is derived from the assumption checks, never asserted:

- Any failing check with `severity="block"` → `trust = "unreliable"`; the effect is
  reported descriptively and the recommendation becomes
  `inconclusive_run_a_real_test`, regardless of the p-value.
- Each failing `severity="warn"` check erodes `strong` → `moderate`.
- A method that declines a causal claim reports `descriptive_only`.

The recommendation is then gated on trust and your `min_effect` (or, via `decide()`, your
dollar breakeven) — never on significance alone.

## Teaching datasets and example gallery

Each data generator carries a `true_effect` and a knob that breaks its identifying
assumption, so you can watch a method succeed and fail on data whose truth you set:

```python
from decisive.datasets import (
    make_did, make_staggered, make_synthetic_control, make_its,   # route to a live verdict
    make_confounded, make_rdd,                                    # teaching data + fixtures
)
```

Ten runnable lessons live in
[`notebooks/`](https://github.com/Aman12x/decisive/tree/main/notebooks) — cluster-robust
standard errors, honest pre-trends, design routing, synthetic control, HonestDiD,
staggered adoption, and the cost-based decision. Every notebook cell runs in CI, so the
gallery cannot go stale. Start with
[01 — the teaching loop](https://github.com/Aman12x/decisive/blob/main/notebooks/01_the_teaching_loop.ipynb).

Results are JSON-serializable for programmatic use:

```python
result.to_dict()   # effect, ci, trust, recommendation, assumptions, robustness, ...
```

## Scope and limitations

This release covers observational causal reads plus the planning and decision layers.
Known edges:

- Randomized-experiment tooling (CUPED, sequential testing, stratification) is stubbed
  and on the [roadmap](https://github.com/Aman12x/decisive/blob/main/ROADMAP.md).
- Cross-sectional data (no time dimension) is refused with guidance;
  selection-on-observables (matching / IPW) is planned.
- ITS single-series CI coverage is ~0.88–0.93 under strong serial correlation
  (disclosed via a warning); synthetic-control placebo inference is coarse with few
  donors.

## Development

```bash
git clone https://github.com/Aman12x/decisive && cd decisive
pip install -e ".[dev,plot]"
pytest
```

Every estimator ships with its ground-truth data-generating process and a Monte-Carlo
test of unbiasedness, coverage, and verdict behavior. Two structural firewalls are
enforced in CI: the causal router cannot import descriptive clustering, and
heterogeneous-treatment-effect analysis hard-depends on multiplicity correction. See
[`docs/design.md`](https://github.com/Aman12x/decisive/blob/main/docs/design.md) for the
full design rationale before adding methods.

## License

[MIT](https://github.com/Aman12x/decisive/blob/main/LICENSE)
