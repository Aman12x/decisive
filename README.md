# decisive

*(package name is a placeholder — see CLAUDE.md §4)*

A causal-read and cheap-experimentation toolkit for teams **without**
experimentation infrastructure. It does two jobs: get a trustworthy causal
answer from the data you already have, and make holding out cheap enough to say
yes to.

This is **not** another A/B testing package and not a thin wrapper over
`statsmodels` / `EconML`. The methods are commodities. The value is **routing to
the right method, checking assumptions loudly, and returning a verdict you can
act on** — at the three moments where expensive mistakes actually happen
(CLAUDE.md §2):

- **Moment A — before the ship** (`plan/`): make a holdout cheap and costed.
- **Moment B — after the ship** (`analyze()`): read what happened honestly.
- **Moment C — the decision handoff** (`result.py`): ship / kill / inconclusive.

The core personality (CLAUDE.md §3.1): **statistical significance never
overrides a design failure.** A confounded estimate with `p < 0.001` still comes
back `unreliable`.

## Start at Moment A (the documented entry point)

```python
from decisive.plan import plan_holdout

plan = plan_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05)
print(plan.summary())
# Hold out 5% (~79,315 units) and run ~80 day(s): you can detect a lift of
# 5.0% or larger (baseline 4.0%). duration solved from your minimum detectable effect.
```

## Moment B — read a post-ship result

```python
from decisive import analyze

result = analyze(
    data, treatment="region_treated", outcome="revenue",
    time="week", unit="region", post="post", min_effect=0.01,
)
print(result.summary())
```

A clean difference-in-differences read:

```
Effect: +3.14 (95% CI: +2.39 to +3.88)  ·  design: difference-in-differences
Trust: STRONG
  ✓ parallel pre-trends hold (p=0.49)
  ✓ 5 control units available
  Robustness: a confounder ~4.2x stronger than your best covariate would erase this.
→ Ship: the effect clears your threshold with room to spare.
```

When the design can't support the claim, the verdict says so and routes you
**back to Moment A** instead of laundering a broken design into a number:

```
Trust: UNRELIABLE
  ✗ pre-trends diverge before treatment (interaction p=0.00) — difference-in-differences is not identified
→ This design can't answer the question. See plan/holdout.py for the holdout that would.
```

## What's built in this pass

- **The spine** — `result.py` (`ExperimentResult` + derived trust/verdict) and
  `analyze.py` (the router). Every method plugs into this trust layer.
- **Difference-in-differences, end-to-end** — the sharpest Tier-1 wedge
  (CLAUDE.md §10.2): estimate → parallel-trends check (can `block`) → sensitivity
  → derived trust → recommendation → route back to `plan/` on failure. The
  pre-trend test uses unit fixed effects so unit-level heterogeneity can't hide
  real divergence.
- **`plan/holdout.py`** — Moment A exists (build-order step 3).
- **The two structural firewalls** (CLAUDE.md §5), enforced in CI:
  1. the causal router cannot import descriptive clustering;
  2. HTE hard-depends on multiplicity correction.
- Everything else in the §4 tree is scaffolded as stubs to fill in next.

## Develop

```bash
pip install -e ".[dev,plot]"
pytest
```

See `CLAUDE.md` for the full design rationale, the verdict rules, and the build
order. Read it before adding methods — the strategic framing drives concrete
architectural rules.
