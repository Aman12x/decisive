"""Build the notebook gallery (ROADMAP M1.3).

The gallery is the distribution engine: copy-runnable lessons whose value is the
*rendered figures*. Notebook content is authored here as data (markdown / code
cells) — the maintainable, diffable source of truth — and this script emits
executed ``.ipynb`` with figures embedded (so they render on GitHub).

    python notebooks/build_gallery.py           # build + execute all
    python notebooks/build_gallery.py --no-exec # write un-executed notebooks

The cell definitions are also imported by ``tests/test_gallery.py``, which execs
each code cell headless so the gallery cannot silently rot.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _md(src: str) -> dict:
    return {"type": "md", "src": src.strip("\n")}


def _code(src: str) -> dict:
    return {"type": "code", "src": src.strip("\n")}


# --------------------------------------------------------------------------- #
# 01 — the teaching loop
# --------------------------------------------------------------------------- #
NB_01 = {
    "filename": "01_the_teaching_loop.ipynb",
    "title": "The teaching loop — watch DiD break when parallel trends fail",
    "cells": [
        _md(
            "# The teaching loop\n"
            "### Watch difference-in-differences break when parallel trends fail\n\n"
            "The premise no other Python causal library gives you: **you set the "
            "true effect**, then watch the verdict track (or refuse) it.\n\n"
            "We generate the *same* true effect twice — once where the identifying "
            "assumption holds, once where it's broken — and let `analyze()` decide."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_did\n"
            "from decisive import analyze"
        ),
        _md(
            "## 1. Parallel trends hold\n"
            "A clean difference-in-differences. The true effect is **+3.0**."
        ),
        _code(
            "clean = make_did(true_effect=3.0, parallel_trends=True, noise_sd=0.6, seed=11)\n"
            "r = analyze(clean, treatment='treated', outcome='y',\n"
            "            time='period', unit='unit', post='post', min_effect=0.5)\n"
            "print(r.summary())"
        ),
        _code("r.plot()"),
        _md(
            "The verdict is **STRONG → Ship**: parallel pre-trends, the observed "
            "effect sits far out in the placebo null, and the interval clears the "
            "decision threshold."
        ),
        _md(
            "## 2. Break it\n"
            "Same true effect (**+3.0**), but now a differential pre-trend is "
            "injected — the treated group was already drifting before treatment."
        ),
        _code(
            "broken = make_did(true_effect=3.0, parallel_trends=False,\n"
            "                  trend_violation=0.6, noise_sd=0.6, seed=11)\n"
            "r2 = analyze(broken, treatment='treated', outcome='y',\n"
            "             time='period', unit='unit', post='post', min_effect=0.5)\n"
            "print(r2.summary())"
        ),
        _code("r2.plot()"),
        _md(
            "## The punchline\n"
            "The broken estimate is **~2× the truth** with a razor-thin CI and a "
            "placebo p of 0.000 — it looks *maximally* significant. And the library "
            "returns **UNRELIABLE**.\n\n"
            "> Statistical significance never overrides a design failure.\n\n"
            "The trajectories panel shows exactly *why*: the treated line pulls away "
            "from control **before** the intervention. That divergence, not the "
            "p-value, is what decides whether you can trust the number."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 02 — why cluster-robust SEs matter
# --------------------------------------------------------------------------- #
NB_02 = {
    "filename": "02_cluster_robust_ses.ipynb",
    "title": "Why cluster-robust standard errors matter",
    "cells": [
        _md(
            "# Why cluster-robust standard errors matter\n"
            "### The Bertrand–Duflo–Mullainathan lesson, in code\n\n"
            "Serial correlation *within a unit* makes naive (homoskedastic) OLS "
            "standard errors overconfident — intervals too narrow, coverage below "
            "nominal. Because we can generate data with a known effect, we can "
            "*measure* coverage directly: over many draws, how often does the 95% "
            "CI actually contain the truth? It should be ~95%."
        ),
        _code(
            "%matplotlib inline\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from decisive.datasets import make_did\n"
            "from decisive.tier1_observational import did as D\n\n"
            "TRUE = 2.0\n\n"
            "def coverage(ar1, reps=120):\n"
            "    classical = cluster = 0\n"
            "    for s in range(reps):\n"
            "        df = make_did(true_effect=TRUE, ar1=ar1, seed=s)\n"
            "        d = df.assign(_treat=df.treated, _post=df.post, _y=df.y)\n"
            "        eff, se_c, se_clu = D._did_ols_cluster(d, unit_ids=d.unit.to_numpy())\n"
            "        G = d.unit.nunique(); crit = D._t_ppf(0.975, G - 1)\n"
            "        classical += (eff - 1.96*se_c <= TRUE <= eff + 1.96*se_c)\n"
            "        cluster   += (eff - crit*se_clu <= TRUE <= eff + crit*se_clu)\n"
            "    return classical/reps, cluster/reps"
        ),
        _md("Coverage under strong serial correlation (`ar1 = 0.6`):"),
        _code(
            "cl, cc = coverage(ar1=0.6)\n"
            "print(f'classical 95% CI coverage: {cl:.3f}')\n"
            "print(f'cluster-robust coverage:   {cc:.3f}  (target 0.95)')"
        ),
        _code(
            "fig, ax = plt.subplots(figsize=(5, 3.2))\n"
            "ax.bar(['classical', 'cluster-robust\\n+ t(G-1)'], [cl, cc],\n"
            "       color=['#cf222e', '#1a7f37'])\n"
            "ax.axhline(0.95, ls='--', color='grey', label='nominal 0.95')\n"
            "ax.set_ylim(0.80, 1.0); ax.set_ylabel('95% CI coverage')\n"
            "ax.set_title('Coverage under serial correlation'); ax.legend()\n"
            "fig"
        ),
        _md(
            "Classical SEs **undercover** — you would be overconfident and ship on "
            "noise more often than you think. `decisive` uses cluster-robust SEs by "
            "unit with a Student-t(G−1) critical value, restoring near-nominal "
            "coverage. This correction is why the trust layer can be trusted."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 03 — honest pre-trends
# --------------------------------------------------------------------------- #
NB_03 = {
    "filename": "03_honest_pretrends.ipynb",
    "title": "Honest pre-trends — why p ≥ 0.05 is not a pass",
    "cells": [
        _md(
            "# Honest pre-trends\n"
            "### Why `p ≥ 0.05` is *not* a pass\n\n"
            "A pre-trends test that fails to reject is often taken as \"parallel "
            "trends hold.\" That is absence of evidence read as evidence of absence. "
            "If the test is too weak to detect a trend large enough to *fabricate* "
            "the effect, a clean p-value means nothing.\n\n"
            "`decisive` refuses to clear parallel trends when the test is "
            "underpowered — even when `p` looks fine."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_did\n"
            "from decisive.tier1_observational import did as D"
        ),
        _md(
            "A short pre-window and heavy noise: **parallel trends genuinely hold** "
            "(we set `parallel_trends=True`), but there is barely any power to "
            "check them."
        ),
        _code(
            "df = make_did(true_effect=3.0, parallel_trends=True, n_periods=6,\n"
            "              n_treated=4, n_control=8, noise_sd=2.5, seed=0)\n"
            "r = D.did(df, treatment='treated', outcome='y', time='period',\n"
            "          unit='unit', post='post', min_effect=0.5)\n"
            "pt = next(a for a in r.assumptions if a.name == 'parallel_trends')\n"
            "print('parallel trends cleared?', pt.passed)\n"
            "print('trust:', r.trust)\n"
            "print()\n"
            "print(pt.detail)   # note the p-value looks fine — yet it fails"
        ),
        _md(
            "The test *failed to reject* a pre-trend (high p), yet an **undetectable** "
            "pre-trend — one this noisy design could not have caught — could bias the "
            "estimate by as much as the whole effect. So the assumption is not "
            "cleared, and the verdict is **UNRELIABLE**, routing back to `plan/`.\n\n"
            "A naive tool would have printed a coefficient and a small p-value and "
            "called it a day. This is the difference between a number and a verdict."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 04 — the ground-truth catalog
# --------------------------------------------------------------------------- #
NB_04 = {
    "filename": "04_ground_truth_catalog.ipynb",
    "title": "Known truth across the catalog — selection bias, RDD, ITS",
    "cells": [
        _md(
            "# Known truth across the catalog\n"
            "### Selection bias, regression discontinuity, interrupted time series\n\n"
            "Every generator carries `df.attrs['true_effect']` and a knob that "
            "*breaks* its identifying assumption. Because you know the truth, you "
            "can watch a simple estimator recover it — and watch the break-knob "
            "corrupt it. (These designs get first-class analyzers in later "
            "milestones; here you run a few lines of numpy yourself.)"
        ),
        _code(
            "%matplotlib inline\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from decisive.datasets import make_confounded, make_rdd, make_its"
        ),
        _md(
            "## Selection on observables — the backdoor\n"
            "A confounder drives both treatment and outcome. Naive difference in "
            "means is biased; adjusting for the observed confounder recovers the "
            "truth — unless part of the confounding is **unobserved**."
        ),
        _code(
            "def adjusted(df):\n"
            "    X = np.column_stack([np.ones(len(df)), df.treated, df.x])\n"
            "    return np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)[0][1]\n\n"
            "for unobs in (0.0, 0.6):\n"
            "    df = make_confounded(true_effect=1.0, confounding=1.5, unobserved=unobs, seed=0)\n"
            "    naive = df.loc[df.treated==1,'y'].mean() - df.loc[df.treated==0,'y'].mean()\n"
            "    print(f'unobserved={unobs}:  naive={naive:.2f}   adjusted={adjusted(df):.2f}   (truth=1.0)')"
        ),
        _md(
            "With everything observed, adjustment nails the truth. With hidden "
            "confounding, no amount of adjusting for `x` saves you — the lesson at "
            "the heart of observational causal inference."
        ),
        _md(
            "## Regression discontinuity — the jump at the cutoff\n"
            "Treatment switches at a cutoff; the outcome jumps by the true effect. "
            "`manipulation` lets units sort across the cutoff, inflating the jump."
        ),
        _code(
            "def rdd_jump(df, h=0.3):\n"
            "    near = df[(df.running > -h) & (df.running < h)]\n"
            "    a, b = near[near.treated==1], near[near.treated==0]\n"
            "    return np.polyfit(a.running, a.y, 1)[1] - np.polyfit(b.running, b.y, 1)[1]\n\n"
            "clean = make_rdd(true_effect=0.5, manipulation=0.0, seed=0)\n"
            "manip = make_rdd(true_effect=0.5, manipulation=0.6, seed=0)\n"
            "print(f'clean jump:        {rdd_jump(clean):.2f}   (truth=0.5)')\n"
            "print(f'with manipulation: {rdd_jump(manip):.2f}   (inflated)')"
        ),
        _code(
            "fig, ax = plt.subplots(figsize=(5.5, 3.5))\n"
            "s = clean.sample(300, random_state=0)\n"
            "ax.scatter(s.running, s.y, c=s.treated, cmap='coolwarm', s=10, alpha=0.6)\n"
            "ax.axvline(0, color='black', ls='--', lw=1)\n"
            "ax.set_xlabel('running variable'); ax.set_ylabel('outcome')\n"
            "ax.set_title('Sharp RDD: the jump at the cutoff is the effect')\n"
            "fig"
        ),
        _md(
            "## Interrupted time series — the level shift\n"
            "A single series jumps at the intervention. A smooth pre-existing "
            "`curvature` is the trap: a linear segmented fit misreads it as a jump."
        ),
        _code(
            "def its_shift(df):\n"
            "    t, post = df.period.to_numpy(), df.post.to_numpy()\n"
            "    X = np.column_stack([np.ones(len(df)), t, post, post*(t - t[post.argmax()])])\n"
            "    return np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)[0][2]\n\n"
            "# average over realizations (a single series is noisy)\n"
            "clean = np.mean([its_shift(make_its(true_effect=2.0, curvature=0.0, seed=s)) for s in range(30)])\n"
            "curved = np.mean([its_shift(make_its(true_effect=2.0, curvature=0.05, seed=s)) for s in range(30)])\n"
            "print(f'clean level shift:      {clean:.2f}   (truth=2.0)')\n"
            "print(f'with curvature:         {curved:.2f}   (misread as a bigger jump)')"
        ),
        _md(
            "Every design here has a knob that turns a correct read into a confident "
            "wrong one. That is what the trust layer is built to catch — and what "
            "these datasets let you *see*."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 05 — Moment A: make a holdout cheap
# --------------------------------------------------------------------------- #
NB_05 = {
    "filename": "05_moment_a_holdout.ipynb",
    "title": "Moment A — make a holdout cheap and costed",
    "cells": [
        _md(
            "# Moment A — before the ship\n"
            "### Make a holdout cheap and costed\n\n"
            "The most expensive mistake happens *before* any analysis: shipping to "
            "everyone because holding out \"feels like leaving money on the table.\" "
            "The fix is to put a number on it — hold out this small slice, for about "
            "this long, and you can detect an effect this size."
        ),
        _code(
            "from decisive.plan import plan_holdout"
        ),
        _md(
            "Pin the minimum detectable effect; solve for duration:"
        ),
        _code(
            "plan = plan_holdout(daily_traffic=20_000, baseline_rate=0.04, mde=0.05)\n"
            "print(plan.summary())"
        ),
        _md("Or pin your time budget; solve for the smallest lift you could catch:"),
        _code(
            "plan = plan_holdout(daily_traffic=20_000, baseline_rate=0.04, days=14)\n"
            "print(plan.summary())"
        ),
        _md(
            "This is the highest-leverage moment in the whole library: it reframes "
            "the tool from *salvage* (reading a messy result after the fact) to "
            "*prevention* (making the clean design cheap enough to say yes to). And "
            "when `analyze()` later returns `UNRELIABLE`, it routes right back "
            "here."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 06 — the router: which design does your data support?
# --------------------------------------------------------------------------- #
NB_06 = {
    "filename": "06_its_vs_did_routing.ipynb",
    "title": "The router — which design does your data support?",
    "cells": [
        _md(
            "# Which design does your data support?\n"
            "### You describe the data; the router picks the method\n\n"
            "You never choose \"DiD\" or \"ITS.\" You hand `analyze()` what you have "
            "and it routes — to the strongest design the data can honestly support, "
            "and no stronger. Here the *same* true effect (+3.0) is measured two "
            "ways: a panel with a control group, and a single interrupted series."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_did, make_its\n"
            "from decisive.design import detect\n"
            "from decisive import analyze"
        ),
        _md("The router reads the data shape:"),
        _code(
            "panel  = make_did(true_effect=3.0, parallel_trends=True, noise_sd=0.6, seed=5)\n"
            "series = make_its(true_effect=3.0, curvature=0.0, ar1=0.3, noise_sd=0.6, seed=5)\n\n"
            "print('panel  ->', detect.detect_design(panel,  treatment='treated',\n"
            "                    outcome='y', time='period', unit='unit'))\n"
            "print('series ->', detect.detect_design(series, outcome='y', time='period'))"
        ),
        _md("Run each through the front door and compare the verdicts:"),
        _code(
            "rd = analyze(panel, treatment='treated', outcome='y', time='period',\n"
            "             unit='unit', post='post', min_effect=0.5)\n"
            "ri = analyze(series, outcome='y', time='period', post='post', min_effect=0.5)\n\n"
            "print(f'DiD  : trust={rd.trust:9s}  ->  {rd.recommendation}')\n"
            "print(f'ITS  : trust={ri.trust:9s}  ->  {ri.recommendation}')"
        ),
        _code("rd.plot()"),
        _code("ri.plot()"),
        _md(
            "## The point\n"
            "Same true effect — but the panel **with a control group** can earn "
            "STRONG and ship, while the single series **caps at MODERATE** no matter "
            "how clean it looks. ITS can never rule out a concurrent event, so the "
            "router refuses to call it strong.\n\n"
            "That gap is the argument for **Moment A**: if you can hold out a control "
            "group before you ship, you unlock a design that can actually clear the "
            "bar. The router doesn't just read your data — it tells you when better "
            "data would be worth it."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 07 — synthetic control: a counterfactual from a donor pool
# --------------------------------------------------------------------------- #
NB_07 = {
    "filename": "07_synthetic_control.ipynb",
    "title": "Synthetic control — a counterfactual from a donor pool",
    "cells": [
        _md(
            "# Synthetic control\n"
            "### Build the counterfactual for one treated unit from a weighted donor pool\n\n"
            "When a single unit is treated — one region, one store — there is no "
            "control group to difference against. Synthetic control constructs one: "
            "a weighted average of *donor* units chosen so the combination tracks "
            "the treated unit **before** the intervention. That combination, carried "
            "forward, is the counterfactual.\n\n"
            "The identifying assumption — and the blocking check — is that the donor "
            "pool can actually reconstruct the treated unit's pre-period."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_synthetic_control\n"
            "from decisive import analyze"
        ),
        _md(
            "## The donor pool spans the treated unit\n"
            "True effect **+4.0**. The treated unit is a blend of donors, so a "
            "synthetic control can match its pre-period."
        ),
        _code(
            "clean = make_synthetic_control(true_effect=4.0, spanned=True, seed=1)\n"
            "r = analyze(clean, treatment='treated', outcome='y', time='period',\n"
            "            unit='unit', post='post', min_effect=1.0)\n"
            "print(r.summary())"
        ),
        _code("r.plot()"),
        _md(
            "The middle panel is Abadie's placebo test: the treated unit's gap "
            "(bold) is flat before the intervention and jumps after, while every "
            "donor-as-placebo gap (grey) stays near zero. The treated gap is the "
            "clear outlier."
        ),
        _md(
            "## The donor pool can't span the treated unit\n"
            "Now the treated unit loads on a factor **no donor has**. The synthetic "
            "control can't match its pre-period — so any post-period gap is suspect."
        ),
        _code(
            "broken = make_synthetic_control(true_effect=4.0, spanned=False, seed=1)\n"
            "r2 = analyze(broken, treatment='treated', outcome='y', time='period',\n"
            "             unit='unit', post='post', min_effect=1.0)\n"
            "print(r2.summary())"
        ),
        _code("r2.plot()"),
        _md(
            "## The punchline\n"
            "The broken fit still shows a big post-period gap — but the treated line "
            "**never tracked the synthetic even before treatment** (pre-fit several "
            "times worse than a typical donor). That gap isn't an effect; it's a "
            "pre-existing mismatch continuing. The pre-fit check is synthetic "
            "control's version of parallel trends, and it routes the verdict to "
            "**UNRELIABLE**."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 08 — HonestDiD: from pass/fail to how-robust
# --------------------------------------------------------------------------- #
NB_08 = {
    "filename": "08_honest_did.ipynb",
    "title": "HonestDiD — from pass/fail to how-robust",
    "cells": [
        _md(
            "# HonestDiD\n"
            "### From a binary pre-trends test to a robustness number\n\n"
            "Parallel trends is **untestable** in the post period — a pre-trends "
            "test only tells you the *pre* period looks parallel. Following "
            "Rambachan & Roth (2023), HonestDiD reframes the question:\n\n"
            "> How many times larger than the largest pre-period violation would "
            "the *post*-period violation have to be to overturn the result?\n\n"
            "That number — the **breakdown M̄** — is a robustness statement anyone "
            "can reason about. M̄ ≥ 1 means the effect survives a post-period "
            "violation as large as anything seen pre-period; M̄ < 1 means even a "
            "smaller one would erase it."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_did\n"
            "from decisive import honest_did_sensitivity"
        ),
        _md(
            "## A clean design\n"
            "No pre-trend; the effect should be robust to large hypothetical "
            "post-period violations."
        ),
        _code(
            "clean = make_did(true_effect=3.0, parallel_trends=True, noise_sd=0.5, seed=1)\n"
            "hr = honest_did_sensitivity(clean, treatment='treated', outcome='y',\n"
            "                            time='period', unit='unit', post='post')\n"
            "print(hr.summary())"
        ),
        _code("hr.plot()"),
        _md(
            "The left panel is the event study: flat pre-period coefficients, a "
            "clear jump after treatment. The right panel widens the identified set "
            "as the assumed post-period violation M̄ grows; the effect's CI only "
            "touches zero far out to the right — a large breakdown M̄."
        ),
        _md(
            "## Why a binary test isn't enough\n"
            "The breakdown value shrinks smoothly as the pre-trend grows — including "
            "in the grey zone where a binary test still *passes*:"
        ),
        _code(
            "for tv, pt in [(0.0, True), (0.1, False), (0.25, False)]:\n"
            "    df = make_did(true_effect=3.0, parallel_trends=pt, trend_violation=tv,\n"
            "                  noise_sd=0.5, seed=1)\n"
            "    hr = honest_did_sensitivity(df, treatment='treated', outcome='y',\n"
            "                                time='period', unit='unit', post='post')\n"
            "    print(f'pre-trend={tv:.2f}:  breakdown M = {hr.breakdown_M:.1f}')"
        ),
        _md(
            "## The point\n"
            "A pre-trends test gives you a yes/no. HonestDiD gives you a dial: even "
            "a design that *passes* can be fragile (low M̄), and a design with a "
            "small visible pre-trend can still be robust (high M̄). `analyze()` "
            "folds this breakdown number straight into the DiD verdict, so the trust "
            "layer reasons about *how much* the parallel-trends assumption could "
            "bend — not just whether it snapped."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 09 — staggered adoption: why naive DiD breaks
# --------------------------------------------------------------------------- #
NB_09 = {
    "filename": "09_staggered_adoption.ipynb",
    "title": "Staggered adoption — why naive DiD breaks",
    "cells": [
        _md(
            "# Staggered adoption\n"
            "### Why naive two-way fixed effects breaks — and how to fix it\n\n"
            "When units adopt treatment at **different times**, the standard 2×2 / "
            "two-way-fixed-effects DiD quietly uses already-treated units as "
            "controls for later adopters (the Goodman-Bacon \"forbidden "
            "comparison\"). Under dynamic effects that biases the estimate — often "
            "toward zero. Callaway & Sant'Anna (2021) fix it by only making clean "
            "comparisons against not-yet-treated units."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_staggered\n"
            "from decisive import analyze\n"
            "from decisive.tier1_observational import did as did_mod"
        ),
        _md(
            "## The bias, made visible\n"
            "As the effect grows with time since treatment (`dynamic`), the naive "
            "2×2 falls further behind the truth — while the clean estimator tracks it."
        ),
        _code(
            "print(f'{\"dynamic\":>8} | {\"true ATT\":>9} | {\"Callaway-SA\":>12} | {\"naive 2x2\":>10}')\n"
            "for dyn in (0.0, 0.3, 0.6):\n"
            "    df = make_staggered(base_effect=2.0, dynamic=dyn, noise_sd=0.3, seed=1)\n"
            "    truth = df.attrs['true_effect']\n"
            "    cs = analyze(df, treatment='treated', outcome='y', time='period',\n"
            "                 unit='unit', post='post').effect\n"
            "    naive = did_mod.did(df, treatment='treated', outcome='y', time='period',\n"
            "                        unit='unit', post='post', n_permutations=50).effect\n"
            "    print(f'{dyn:>8.1f} | {truth:>9.2f} | {cs:>12.2f} | {naive:>10.2f}')"
        ),
        _md(
            "The clean estimator lands on the truth at every level; the naive one "
            "is biased down by more and more as the dynamics grow."
        ),
        _md("## The verdict and event study"),
        _code(
            "df = make_staggered(base_effect=2.0, dynamic=0.4, noise_sd=0.5, seed=1)\n"
            "r = analyze(df, treatment='treated', outcome='y', time='period',\n"
            "            unit='unit', post='post', min_effect=0.5)\n"
            "print(r.summary())"
        ),
        _code("r.plot()"),
        _md(
            "The event study (left) is bias-free: flat pre-period placebos, then "
            "post-period ATTs that ramp up with time since adoption — the dynamics "
            "the naive estimator smeared away. The router recognized the varying "
            "adoption times and picked this method for you; had the timing been "
            "common, it would have used ordinary DiD."
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 10 — ship or don't: decide on the cost of being wrong
# --------------------------------------------------------------------------- #
NB_10 = {
    "filename": "10_ship_or_dont.ipynb",
    "title": "Ship or don't — decide on the cost of being wrong",
    "cells": [
        _md(
            "# Ship or don't\n"
            "### Decide on the cost of being wrong — not a p-value\n\n"
            "A p-value never tells you whether to ship; the economics do. You give "
            "what a unit of effect is worth and what shipping costs, and `decisive` "
            "converts that into a **breakeven effect** and a ship / don't-ship "
            "decision — still gated on the trust layer. No incumbent tool closes "
            "this loop to money."
        ),
        _code(
            "%matplotlib inline\n"
            "from decisive.datasets import make_did\n"
            "from decisive import analyze"
        ),
        _code(
            "df = make_did(true_effect=3.0, parallel_trends=True, noise_sd=0.6, seed=11)\n"
            "r = analyze(df, treatment='treated', outcome='y', time='period',\n"
            "            unit='unit', post='post')"
        ),
        _md(
            "## A clear ship\n"
            "Each unit of effect is worth \\$2, we'd roll out to 50,000 users, and "
            "shipping costs \\$40,000."
        ),
        _code(
            "bd = r.decide(value_per_unit=2.0, scale=50_000, ship_cost=40_000, unit_label='user')\n"
            "print(bd.summary())"
        ),
        _code("bd.plot()"),
        _md(
            "## Raise the cost until it isn't worth it\n"
            "As the ship cost rises, the breakeven climbs toward — and past — the "
            "effect. Watch the decision turn over."
        ),
        _code(
            "for cost in (40_000, 300_000, 400_000):\n"
            "    bd = r.decide(value_per_unit=2.0, scale=50_000, ship_cost=cost)\n"
            "    print(f'ship_cost=${cost:>7,}:  breakeven={bd.breakeven_effect:+.2f}  ->  {bd.decision}')"
        ),
        _md(
            "## The trust gate still rules\n"
            "A broken design gets **no** dollar decision, no matter how large the "
            "expected value — the §3.1 inversion survives the economics layer."
        ),
        _code(
            "broken = make_did(true_effect=3.0, parallel_trends=False, trend_violation=0.6,\n"
            "                  noise_sd=0.6, seed=11)\n"
            "rb = analyze(broken, treatment='treated', outcome='y', time='period',\n"
            "             unit='unit', post='post')\n"
            "bd = rb.decide(value_per_unit=2.0, scale=50_000, ship_cost=40_000)\n"
            "print('trust:', rb.trust, '->  decision:', bd.decision)"
        ),
        _md(
            "## The point\n"
            "Significance can't launder a broken design — and neither can a big "
            "expected value. The dollar layer sits **on top of** the trust layer: "
            "ship only when a design you can trust clears the cost of being wrong. "
            "And when it can't answer, `plan/design_forecast` tells you what the "
            "holdout would have bought — closing the loop back to Moment A."
        ),
    ],
}

NOTEBOOKS = [NB_01, NB_02, NB_03, NB_04, NB_05, NB_06, NB_07, NB_08, NB_09, NB_10]


def build_notebook(spec: dict):
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell(f"<!-- {spec['title']} -->"))
    for cell in spec["cells"]:
        if cell["type"] == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(cell["src"]))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(cell["src"]))
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    return nb


def build_all(execute: bool = True) -> None:
    import nbformat

    for spec in NOTEBOOKS:
        nb = build_notebook(spec)
        if execute:
            from nbconvert.preprocessors import ExecutePreprocessor

            ep = ExecutePreprocessor(timeout=180, kernel_name="python3")
            ep.preprocess(nb, {"metadata": {"path": str(HERE)}})
        out = HERE / spec["filename"]
        nbformat.write(nb, out)
        print(f"{'executed' if execute else 'wrote':>9}: {spec['filename']}")


if __name__ == "__main__":
    build_all(execute="--no-exec" not in sys.argv)
