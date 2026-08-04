# docs/design.md

Guidance for any Claude session (or contributor) working on this library. Read this
fully before writing code. The strategic framing below is not decoration — it drives
concrete architectural rules, and violating it produces a footgun rather than a bug.

---

## 1. What this library is

A **causal-read and cheap-experimentation toolkit for teams without experimentation
infrastructure.**

It does two jobs:

1. **Get a trustworthy causal answer from the data a team already has** — observational
   and quasi-experimental data, where no clean A/B split exists.
2. **Make the experiments a team *can* run cheap enough to say yes to** — variance
   reduction and sequential testing that shrink the cost of holding out, so randomizing
   stops feeling unaffordable.

It is **not** "another A/B testing package" and **not** a thin wrapper over
`statsmodels` / `EconML` / `causalimpact`. Those provide the methods. The methods are
commodities. The value here is **routing to the right method, checking the assumptions
loudly, and returning a verdict the team can act on** — plus meeting the customer at the
two decision moments where their expensive mistakes actually happen.

---

## 2. Who the customer is and how they actually decide

The target is a company that **is not randomizing at all** — not one running A/B tests
badly. Their real decision loop:

1. Someone has a hunch.
2. They ship it — usually to everyone, because holding out feels like leaving money on
   the table.
3. A metric moves (or doesn't) weeks later.
4. Someone eyeballs a dashboard and forms an opinion.
5. A decision meeting: ship wider / kill / "keep watching."
6. The org acts and moves on.

**The most expensive mistake happens at step 2** (no holdout), long before any analysis.
A library that only shows up at step 4 is permanently doing damage control — its ceiling
is "better dashboard." To be worth building, the library must be present at **three**
moments, not one:

- **Moment A — before the ship (design).** Fight the "don't hold out" instinct by making
  a holdout cheap and costed. *This is the highest-leverage insertion point.*
- **Moment B — after the ship (analysis).** Read what happened honestly, with the
  counterfactual made explicit and assumptions checked.
- **Moment C — the decision handoff.** Turn the read into ship / kill / inconclusive —
  or refuse and route back to Moment A when the design can't support a claim.

Every feature must be traceable to one of these moments. If it isn't, question it.

### Target-customer caveat (unresolved — confirm before anchoring)

There are two adjacent customers with different front doors:

- **No-infra** company: no flags, no holdout habit. Needs **Moment A** most (the
  pre-ship argument for holding out). Anchor = `plan/` + a Tier-1 salvage method.
- **Early-infra** company: has flags/rollout tooling, no stats layer. Already holds out;
  wants **Moment B + C**. Anchor = `analyze()` + the trust/verdict layer.

The default assumption in this doc is **no-infra**. If the product direction shifts to
early-infra, revisit which module is the anchor before building further.

---

## 3. Core design principles (non-negotiable)

1. **Statistical significance never overrides a design failure.** A confounded estimate
   with `p < 0.001` still comes back `unreliable`. This inversion is the personality of
   the library. If a change lets a clean p-value launder a broken design, reject it.

2. **Be loud and conservative about assumptions.** Making causal inference easy for
   non-statisticians is double-edged: a synthetic control with violated assumptions
   gives a *confident wrong answer*, which is worse than no answer. The library must
   degrade gracefully to "here's a description, not a causal estimate" and must refuse
   or heavily caveat when the design can't support a causal claim.

3. **Route intent; don't make the user pick the method.** The customer has no stats
   function. They should describe what they have and what they want; the library decides
   whether that's a synthetic control, a DiD, an ITS, or "you can't answer this."

4. **Return a verdict, not a number.** Output is: effect, uncertainty, what would break
   this, how much to trust it, and — gated on trust — a decision recommendation. Never
   just `p = 0.03`.

5. **Descriptive tools cannot feed causal claims.** Clustering is for targeting only. It
   is structurally firewalled from the verdict path (see §5). This prevents the single
   worst footgun for this audience: post-hoc segment-hunting on observational data.

6. **Multiplicity correction is not opt-in** wherever subgroups or heterogeneous effects
   are involved.

---

## 4. Architecture

The package name is **`decisive`** — final, registered on PyPI. (Chosen over the earlier
candidates `vera`, `bedrock`, `groundtruth`, `holdout`, `verdict`, all of which were taken
on PyPI; `decisive` also matches the pitch — a verdict, not a number.)

```
decisive/
│
├── plan/                          # MOMENT A — before the ship. THE DOCUMENTED ENTRY POINT.
│   ├── power.py                   # sample size / MDE
│   ├── holdout.py                 # holdout sizing; "hold out 5%, run ~9 days, MDE = X"
│   └── design_forecast.py         # "if you won't hold out, here's the weak design you'll be stuck with"
│
├── analyze.py                     # MOMENT B — the router / front door for post-ship reads
│   └── analyze(data, treatment, outcome, time=None, unit=None, ...)
│       inspects design → dispatches → returns ExperimentResult
│
├── design/                        # "what do I even have?"
│   ├── detect.py                  # randomized? control group? time series? one-shot?
│   └── diagnostics.py             # balance, overlap/positivity, pre-period trends
│
├── tier1_observational/           # NO randomization — the salvage wedge
│   ├── prepost.py                 # honest pre-post (trend/seasonality-corrected)
│   ├── did.py                     # difference-in-differences + parallel-trends check
│   ├── synthetic_control.py       # counterfactual from untreated units
│   ├── its.py                     # interrupted time series (trend + autocorrelation)
│   └── sensitivity.py             # "how strong must a confounder be to overturn this?"
│
├── tier2_experimental/            # CAN randomize — cheap/fast experiments.
│   │                              # FRAMED AS: the reason holding out 5% is affordable.
│   ├── cuped.py                   # CUPED + CUPAC (multi-covariate)
│   ├── sequential.py              # SPRT, mSPRT, alpha-spending (GST)
│   ├── stratification.py          # pre/post-stratification (also a variance-red. tool)
│   └── power.py                   # (may live here or in plan/ — keep one source of truth)
│
├── segmentation/                  # THREE routed jobs, firewalled (see §5)
│   ├── descriptive.py             # clustering — targeting only, causally inert
│   ├── hte.py                     # CATE: causal forest, S/T/X-learners
│   └── stratify.py                # re-exports stratification as a pre-analysis step
│
├── resample/
│   └── bootstrap.py               # percentile / BCa / cluster / poisson
│
├── inference/
│   ├── delta_method.py            # ratio metrics
│   └── multiplicity.py            # correction across subgroups (guards hte + subgroup)
│
├── result.py                      # ExperimentResult + verdict logic (MOMENT C)
└── plotting.py                    # attached to results
```

### Documented entry-point order

Docs and onboarding lead with **`plan/`**, not `analyze()`. The first thing the customer
touches must be the thing that *prevents* the step-2 mistake, not the thing that cleans up
after it.

---

## 5. The two structural firewalls

These are enforced in code and CI, not just convention.

1. **`segmentation/descriptive.py` is not importable by the router's causal path.**
   Clustering can produce targeting output but can never feed an `ExperimentResult` or a
   verdict. A test asserts the router module does not import descriptive clustering.

2. **`segmentation/hte.py` and any subgroup analysis hard-depend on
   `inference/multiplicity.py`.** There is no code path that returns a CATE or subgroup
   effect without multiplicity correction applied. Each subgroup is reported with its own
   uncertainty; never surface a single cherry-picked winner.

---

## 6. The result object (Moment C)

`ExperimentResult` carries the verdict. Sketch:

```python
@dataclass
class ExperimentResult:
    # the estimate
    effect: float
    ci: tuple[float, float]
    ci_level: float                     # e.g. 0.95
    p_value: float | None               # None when not meaningful (e.g. synthetic control)

    # what produced it
    design: str                         # "randomized" | "did" | "synthetic_control" | "its" | ...
    method: str
    n_used: int
    variance_reduction: float | None    # % vs. naive, when applicable

    # the trust layer — the differentiator
    trust: str                          # "strong" | "moderate" | "descriptive_only" | "unreliable"
    assumptions: list[AssumptionCheck]
    caveats: list[str]
    robustness: dict | None             # confounder strength required to overturn

    # decision handoff — gated on trust + user cost threshold, NEVER on p-value alone
    recommendation: str | None          # "ship" | "kill" | "inconclusive_run_a_real_test" | None

    def summary(self) -> str: ...        # analyst-readable verdict, not a table dump
    def plot(self): ...


@dataclass
class AssumptionCheck:
    name: str            # "parallel_trends", "positivity", "pre_period_balance"
    passed: bool
    severity: str        # "info" | "warn" | "block"
    detail: str          # what was tested and what came back
```

### Verdict rules (the core logic)

- `trust` is **derived, not asserted.** Any `AssumptionCheck` with `severity="block"`
  that fails caps `trust` at `"unreliable"` and forces the effect to be reported as
  descriptive with a caveat — regardless of the p-value.
- When `trust == "unreliable"`, `recommendation` is **not** a ship/kill answer. It is
  `"inconclusive_run_a_real_test"` and `summary()` routes the user back to `plan/`
  ("this can't answer it — here's the holdout that would"). The dead-end shrug is
  forbidden; every `unreliable` result has a path forward.
- `recommendation` is gated on trust **and** a user-supplied cost/effect threshold.
  Never round "moderate" up to "ship" automatically.

### Example `summary()` output

```
Effect: +4.2% (95% CI: +1.1% to +7.3%)  ·  design: difference-in-differences
Trust: MODERATE
  ✓ parallel pre-trends hold (p=0.41)
  ⚠ only 3 control units — CI may be optimistic
  Robustness: a confounder ~1.8x stronger than your best covariate would erase this.
→ Actionable, but treat the magnitude as soft. Consider a holdout next cycle.
```

---

## 7. Segmentation: three jobs, never conflated

"Segmentation" means three different things. Conflating them is how this audience fools
itself. The router keeps them separate.

1. **Descriptive** (`descriptive.py`) — "what groups exist?" Unsupervised clustering for
   targeting/personas. **Causally inert. Firewalled from verdicts.** Labeled loudly.
2. **Heterogeneous treatment effects** (`hte.py`) — "who did this work for?" CATE via
   causal forest / meta-learners. **Requires an established effect and valid design
   first. Multiplicity-corrected.**
3. **Stratification** (`stratify.py`) — segment *before* analyzing to cut variance or fix
   balance. A pre-analysis step, not an exploration tool.

The failure mode to design against: cluster users → find a segment where the metric went
up → declare that segment "responded." That is multiple-comparisons roulette. The library
must make it structurally hard to do.

---

## 8. Method inventory (what lives where)

- **Pre-post:** honest delta with the counterfactual explicit; trend/seasonality
  correction baked in (never a raw pre-post delta).
- **DiD:** with a parallel-trends check that can `block`.
- **Synthetic control:** counterfactual from untreated units; `p_value` may be `None`
  (use placebo/permutation inference instead).
- **ITS:** trend + autocorrelation handled.
- **Sensitivity:** confounder-strength-to-overturn, surfaced in `robustness`.
- **CUPED / CUPAC:** report variance reduction achieved.
- **Sequential:** SPRT, mSPRT (preferred — no fixed effect-size guess, peeking-safe),
  alpha-spending (O'Brien-Fleming, Pocock) as the group-sequential flavor.
- **Stratification / post-stratification.**
- **Bootstrap:** percentile, BCa, cluster/block (correlated units), Poisson (large-scale
  streaming).
- **Delta method:** ratio metrics with a random denominator.
- **HTE:** causal forest, S/T/X-learners.

---

## 9. Open API decisions (not yet locked — decide before scaffolding wide)

1. **API shape:** functional (stateless functions + thin result objects) vs. sklearn-style
   (`.fit()`/`.estimate()`). Leaning **functional** — analysts want one-shot calls — with
   a unified `ExperimentResult` on top.
2. **Data layer:** pandas-first vs. polars/numpy core with adapters. Polars fits the
   "speed up" theme; pandas has wider reach. Undecided.
3. **SPRT scope:** full always-valid inference (peeking-safe throughout) vs. just an
   early-stopping decision rule. Leaning always-valid (mSPRT) so the "peeked and fooled
   ourselves" failure is designed out.

---

## 10. Suggested build order

1. Scaffold: `pyproject`, the tree in §4 as stubs, and `result.py` + `analyze.py` written
   out for real (the router + verdict machinery is the spine — build it first so every
   method plugs into a working trust layer).
2. Anchor one **Tier-1** module end-to-end: **DiD** is the sharpest wedge — the most
   common "I shipped to some regions" case, and it exercises the full assumption-check →
   verdict → recommendation path (parallel-trends `block`, sensitivity, routing back to
   `plan/` on failure).
3. Add `plan/holdout.py` so Moment A exists early — even a minimal version reframes the
   whole library from salvage to prevention.
4. Layer in remaining Tier-1 methods, then Tier-2, then segmentation (with firewalls and
   multiplicity tests in place *before* `hte.py` ships).

---

## 11. Things to actively resist

- Building "variance reduction for experiments" as the headline. That's a scipy wrapper
  competing with a dozen packages. The headline is the trust layer + the three decision
  moments.
- Letting `analyze()` become a dead-end that returns a number. It must return a verdict
  and, on failure, a path.
- Adding clustering into the causal path "just for convenience."
- Making assumption checks silent, opt-in, or easy to skip.
- Surfacing a single winning subgroup without correction and per-subgroup uncertainty.
- Shipping a decision recommendation gated on `p_value` instead of the trust layer.

---

## 12. The teaching wedge (`datasets/`) — added after the market read

Market research (2026) settled the §2 target-customer question in a way the
original doc did not anticipate: the *cheapest, fastest-compounding* beachhead
is **researchers and learners**, not the no-infra company. Rationale:

- The whole Python causal ecosystem is estimation engines that assume the
  design is already chosen and silently return a coefficient table. **Nobody
  routes, nobody refuses loudly, and only `CausalImpact` returns a verdict — for
  one narrow design.** This library's spine (`analyze()` → trust → verdict) is
  the one architecture pointed at all three gaps at once.
- Python has no "the library" for *learning* causal inference the way R has
  `fixest` + `did`. The single biggest missing pedagogical device is a
  **parameterizable DGP with a known ground truth** — the analog of
  `seaborn.load_dataset` — so a method can be watched recovering the truth when
  its assumptions hold and failing when they don't.

`datasets/dgp.py` fills that hole and turns the trust layer into a teaching
instrument. The canonical loop:

```python
from decisive.datasets import make_did
from decisive import analyze

clean  = make_did(true_effect=3.0, parallel_trends=True,  seed=0)
broken = make_did(true_effect=3.0, parallel_trends=False, seed=0)
# clean  -> Trust: STRONG,      Ship.
# broken -> Trust: UNRELIABLE.  Same true effect; the estimate is biased to ~+6.8
#           with p≈0.000, and the library REFUSES it. §3.1 made visible.
```

**Learners are top-of-funnel that feeds the paying customer** — winning the
classroom builds the credibility and the correctness muscle that later sells the
no-infra practitioner tool. The two audiences are sequenced, not chosen between.

### Statistical-honesty bar (non-negotiable for a teaching tool)

Teaching with wrong statistics miseducates the exact audience whose trust is the
moat. The DiD path is therefore held to a validated standard, checked by a Monte
Carlo harness (unbiasedness, ~95% CI coverage under serial correlation, verdict
behavior):

- **Cluster-robust SEs by unit** with a **Student-t(G−1) critical value** — the
  Bertrand-Duflo-Mullainathan fix plus the small-cluster correction. Classical
  OLS SEs are kept only to report the inflation factor.
- **Permutation / placebo-in-space inference** as the design-based check when
  clusters are few (where analytic SEs are optimistic).
- **Power-aware parallel-trends**: `p ≥ 0.05` is *not* a pass. A pre-trend test
  too weak to detect a trend large enough to fabricate the effect fails closed
  (`assess_parallel_trends`).
- **Grounded robustness** (SE-widths of bias to reach zero + placebo p), not a
  dressed-up E-value the design can't support.

Build-order note: `datasets/` slots in as step 1.5 (right after the spine), and
every future method reuses the same DGP harness for its own MC validation.
