# Roadmap to the final version

Positioning (from the 2026 market read, see CLAUDE.md §12):

> **The causal library that tells you when to trust the number — and lets you
> watch it break.** Go-to for researchers and learners doing quick iteration;
> the no-infra practitioner is the downstream monetization.

The entire Python causal ecosystem is estimation engines that assume the design
is chosen and return a silent coefficient table. Our moat is the layer everyone
skipped: **route → refuse loudly → verdict**, made teachable by **ground-truth
DGP simulators**. We do not compete on estimator speed (`pyfixest`) or breadth
(`EconML`); we compete on trust and pedagogy.

---

## Status

**Done — v1 robust core (Monte-Carlo validated):**
- Verdict spine (`result.py`) + router (`analyze.py`) + the §3.1 inversion.
- DiD end-to-end, held to a validated statistical bar:
  cluster-robust SEs with Student-t(G−1), permutation/placebo inference,
  power-aware parallel-trends gate, grounded robustness.
- `datasets/dgp.py` — `make_did` with a known effect + a `parallel_trends` knob;
  the teaching loop runs end-to-end.
- `plan/holdout.py` — Moment A exists.
- 36 tests incl. statistical regression guards (bias, coverage, t-tables,
  honest-gate policy). MC harness pattern established for reuse.

**Status:** five designs wired into the router (DiD / staggered / synthetic
control / ITS / refuse), each MC-validated. DiD inference is cluster-robust with
a wild-cluster-bootstrap CI for few clusters, a permutation cross-check, a
cluster-robust (correctly-sized) pre-trend gate, and a HonestDiD breakdown value.
Remaining optional polish: a TWFE efficiency variant of the 2×2 estimator.

---

## Milestone 1 — Make the teaching wedge undeniable (highest leverage)

The thing no competitor has. Ship this to own the classroom.

1. **DGP library breadth.** ✅ *Done.* `make_staggered`, `make_confounded`,
   `make_rdd`, `make_its` — each carries `true_effect`, each has a break-knob
   (`dynamic`, `unobserved`, `manipulation`, `curvature`), each verified unbiased
   in expectation with the knob measurably corrupting the estimate. `make_did`
   and `make_staggered` route through `detect`; confounded/RDD/ITS ship with
   runnable numpy recovery snippets ahead of their analyzers.
2. **First-class diagnostic plots.** ✅ *DiD done.* `result.plot()` renders a
   verdict-colored three-panel diagnostic — control-vs-treated trajectories with
   the pre-trend annotation, the placebo/permutation null with the observed
   effect, and the effect+CI against the decision threshold. Clean data reads
   green/Ship, broken data reads red/route-back — the teaching loop in one image.
   Graceful effect+CI fallback for other designs. *Next:* per-design panels for
   RDD (scatter-with-fit), ITS (segmented fit), and overlap/positivity as the
   analyzers land.
3. **Notebook gallery** (the distribution engine). ✅ *Done.* Five copy-runnable
   lessons in `notebooks/` (teaching loop, cluster-robust SEs, honest pre-trends,
   ground-truth catalog, Moment A), authored in `build_gallery.py` and executed
   with figures embedded. `tests/test_gallery.py` runs every cell so the gallery
   can't rot. *Next:* add lessons as new methods land (SC-vs-DiD once SC ships).
4. **A `validate()` helper**: run any method against its DGP over N seeds and
   report bias + coverage + verdict rates — turn the internal MC harness into a
   user-facing method-comparison tool for researchers.

## Milestone 2 — Second and third Tier-1 methods (breadth of the router)

Prove the spine generalizes; give the router a real routing decision.

1. **Interrupted time series (`its.py`)** — ✅ *Done, MC-validated.* Segmented
   regression with **Prais-Winsten AR(1) GLS** inference (bias-corrected rho),
   a **blocking pre-trend-curvature check** (the ITS teaching loop), placebo-in-time
   robustness, and a diagnostic plot. Wired into the router (reachable with no
   treatment column) and capped at `moderate` trust — ITS has no control group.
   Gallery lesson 06 shows the router choosing DiD vs ITS on the same effect.
2. **Synthetic control (`synthetic_control.py`)** — ✅ *Done, MC-validated.*
   Simplex-weighted donor counterfactual (projected-gradient, no scipy),
   **placebo-in-space permutation** inference (RMSPE-ratio p + placebo-calibrated
   band), a **blocking pre-fit-quality check** (treated pre-RMSPE vs the donor
   pool's — the SC analog of parallel trends), and the iconic gap-spaghetti plot.
   Router sends a **single** treated unit here, several to DiD. MC: unbiased, 0%
   false-block on clean / 100% block on unspannable / 0% false-decisive under
   null. Gallery lesson 07.
3. **Honest DiD (Rambachan-Roth) sensitivity** — ✅ *Done.* A cluster-robust
   **event study** + a **relative-magnitudes breakdown value** (`breakdown_M`:
   how many times the largest pre-trend violation the post-period could bend
   before the CI includes zero), folded into the DiD verdict and exposed as
   `honest_did_sensitivity()` with the event-study + sensitivity-curve plot.
   Monotonic in pre-trend severity; MC-checked. A conservative
   "identified-set + sampling-error" bound, labeled as such (not the exact FLCI).
   Gallery lesson 08. *Next in M3:* TWFE / staggered adoption, wild-cluster
   bootstrap, serial-correlation-aware pre-trend SEs.
4. **Router upgrade**: `detect` explains *why* it chose a design, and emits the
   "which method?" flowchart in docs (the EconML adoption lever).

## Milestone 3 — Statistical hardening

Close the known-limitations list; keep every change MC-gated.

1. **TWFE estimator option** (unit + time fixed effects) for efficiency and to
   remove the 2×2 common-timing restriction under non-staggered designs.
2. **Staggered adoption** done right — ✅ *Done, MC-validated.* Callaway-Sant'Anna
   group-time ATT(g,t) with clean (not-yet-treated) comparisons, cluster-bootstrap
   inference, and a **pre-period-ATT parallel-trends block** — wrapped in the
   trust/verdict layer nobody else adds. Router distinguishes varying vs common
   adoption times (`detect._adoption_times_vary`). Recovers the true ATT under
   dynamic effects where naive 2×2 is biased (the Goodman-Bacon lesson);
   `make_staggered` graduated from fixture to a live method. Gallery lesson 09.
3. **Serial-correlation-aware pre-trend SEs** — ✅ *Done.* The pre-trend
   regression is now cluster-robust by unit with a t(G-1) reference. The binary
   test is correctly sized (false-reject on clean serially-correlated data ≈ 0.05,
   was inflated), which cut false-blocks on clean data from ~12% to ~4% (ship rate
   0.88→0.96) while power still scales honestly with violation size (~0.04 at 0,
   ~0.64 at 0.3, ~0.98 at 0.6).
4. **Wild cluster bootstrap** — ✅ *Done.* Unrestricted WCB-t (Rademacher weights,
   percentile-t) is the CI for the few-cluster DiD regime; it restores near-nominal
   coverage (G=7: 0.93→0.96) where the analytic t(G-1) still undercovered. The fast
   analytic interval is kept when clusters are plentiful; the permutation test
   remains the cross-check.

**Milestone 3 complete.** Remaining polish (TWFE efficiency option) is optional;
the identified gaps are closed and every change is MC-gated.

## Milestone 4 — Moment A / Moment C polish (practitioner on-ramp)

Turns the classroom tool into the no-infra product.

1. **`plan/design_forecast.py`** — ✅ *Done.* `forecast_no_holdout()` quantifies
   the salvage penalty: the randomized holdout benchmark vs the observational
   fallback's untestable parallel-trends assumption and its confounding-bias band
   (expressed in holdout-MDEs). Reframes salvage → prevention with a number.
2. **Business-cost-gated decisions** — ✅ *Done. The flagship white space.*
   `decide()` / `result.decide()` take a dollar cost model (value per unit,
   scale, ship cost), derive a **breakeven effect**, and return ship / don't-ship
   with expected value, P(net-positive), and expected downside — **still gated on
   trust** (an unreliable read never returns a dollar decision). Ships a
   distribution-vs-breakeven plot. No incumbent closes the loop to money.
3. **Programmatic output** — ✅ `ExperimentResult.to_dict()` (JSON-safe). Optional
   remaining polish: unit-aware `summary()` percent-vs-absolute formatting.

**Milestone 4 substantially complete** — the practitioner on-ramp (Moment A
forecast + Moment C dollar decision) is wired, tested, and in the gallery.

## Milestone 5 — Segmentation, with the firewalls already in place

Only after the above; the firewalls and multiplicity tests already exist.

1. **HTE (`hte.py`)** — S/T/X-learners, every subgroup multiplicity-corrected
   (firewall §5.2 is wired). Requires an established effect + valid design first.
2. **Stratification** as a pre-analysis variance-reduction step.
3. Keep `descriptive.py` firewalled from the verdict path (§5.1).

---

## Cross-cutting engineering bar

- **Every method ships with its DGP + an MC validation test** (bias + coverage +
  verdict behavior). No estimator lands without proof it recovers the truth and
  its intervals cover. This is the quality ratchet.
- **No silent estimation.** Every method degrades to a loud caveat or a refusal
  when its identifying assumption can't be cleared — never a bare number.
- **Consistent `ExperimentResult` across all methods** — the sklearn-style API
  consistency R has and Python lacks.
- **Name the package** (`decisive` is a placeholder; CLAUDE.md §4) before the
  first public release and the gallery goes out.

## Explicitly out of scope (resist — CLAUDE.md §11)

Variance-reduction-as-headline (commoditized: CUPED/sequential are table stakes
everywhere); competing on estimator speed; clustering in the causal path;
opt-in / skippable assumption checks.
