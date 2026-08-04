"""Ground-truth data-generating processes — the teaching wedge (docs/design.md §12).

The one thing the Python causal ecosystem does not ship: a parameterizable
generator where *you know the true effect*, so a learner can watch a method
recover it when assumptions hold and produce confident nonsense when they don't.
This is the analog of ``seaborn.load_dataset`` for causal inference, except the
data is generated to a known counterfactual rather than fixed.

Every generator returns a tidy long-format ``pandas.DataFrame`` that plugs
straight into :func:`decisive.analyze` and carries its ground truth on
``df.attrs`` (``true_effect`` plus the generating parameters). The teaching loop
is then:

    >>> from decisive.datasets import make_did
    >>> from decisive import analyze
    >>> df = make_did(true_effect=3.0, parallel_trends=True, seed=0)
    >>> analyze(df, treatment="treated", outcome="y",
    ...         time="period", unit="unit", post="post").trust
    'strong'
    >>> broken = make_did(true_effect=3.0, parallel_trends=False, seed=0)
    >>> analyze(broken, treatment="treated", outcome="y",
    ...         time="period", unit="unit", post="post").trust
    'unreliable'

The effect estimate on ``broken`` is *biased* (it absorbs the differential
trend) and the verdict flips to ``unreliable`` — the lesson made visible.

Catalog
-------
* :func:`make_did` — 2×2 difference-in-differences (common treatment timing).
  Routes to a live verdict through :func:`decisive.analyze` today.
* :func:`make_synthetic_control` — one treated unit + a donor pool. Routes to a
  live verdict (synthetic control).
* :func:`make_staggered` — staggered adoption with multiple cohorts and optional
  dynamic effects. Routes to a live verdict (Callaway-Sant'Anna); on the same
  data the naive 2×2 is biased — the Goodman-Bacon lesson.
* :func:`make_its` — single-series interrupted time series, with a ``curvature``
  knob a linear segmented fit misreads as a jump. Routes to a live verdict (ITS).
* :func:`make_confounded` — cross-sectional selection-on-observables, with an
  ``unobserved`` knob for the confounder you can't adjust away.
* :func:`make_rdd` — sharp regression discontinuity, with a ``manipulation``
  knob that breaks continuity at the cutoff.

The confounded / RDD generators are ahead of their analyzers (those land in later
ROADMAP milestones), but each is immediately useful as (a) standalone teaching
data whose truth you set — every docstring carries a runnable snippet that
recovers the effect with a few lines of numpy — and (b) a Monte Carlo validation
fixture for the method when it ships.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


def _ar1_series(rng: np.random.Generator, n: int, sd: float, rho: float) -> np.ndarray:
    """A length-``n`` AR(1) error path with innovation SD ``sd`` and lag-1 ``rho``.

    Serial correlation is the condition under which naive (homoskedastic) SEs
    understate uncertainty; every panel/time generator routes its noise through
    here so the ``ar1`` knob has one honest implementation.
    """
    e = np.empty(n)
    e[0] = rng.normal(0.0, sd)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal(0.0, sd)
    return e


def make_did(
    *,
    n_treated: int = 6,
    n_control: int = 18,
    n_periods: int = 12,
    treatment_period: Optional[int] = None,
    true_effect: float = 2.0,
    parallel_trends: bool = True,
    trend_violation: float = 0.4,
    unit_sd: float = 1.0,
    time_trend: float = 0.15,
    noise_sd: float = 1.0,
    ar1: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate a difference-in-differences panel with a known effect.

    The outcome for unit ``i`` at period ``t`` is::

        y_it = unit_fe_i
             + time_trend * t                      # common trend (shared)
             + g * treated_i * t                    # differential trend (the violation)
             + true_effect * treated_i * post_t     # the causal effect
             + e_it                                 # noise, optionally AR(1)

    where ``g`` is 0 when ``parallel_trends=True`` and ``trend_violation`` when
    ``False``. Because the differential trend acts in *every* period, it both
    biases the naive DiD estimate (it leaks into the post window) and leaves a
    detectable footprint in the pre-period — which is exactly what a pre-trends
    test should catch. That symmetry is the whole teaching point.

    Parameters
    ----------
    n_treated, n_control:
        Number of ever-treated and never-treated units. Few treated units is
        the regime where naive standard errors are most overconfident, so this
        is the knob to turn when demonstrating why clustering matters.
    n_periods:
        Total time periods (0..n_periods-1).
    treatment_period:
        Period at which treatment turns on for treated units. Defaults to the
        midpoint, giving balanced pre/post windows.
    true_effect:
        The ground truth. Recorded on ``df.attrs['true_effect']``.
    parallel_trends:
        When ``True`` the identifying assumption holds and DiD is unbiased for
        ``true_effect``. When ``False`` a differential pre-trend is injected.
    trend_violation:
        Slope of the treated-group-specific trend when
        ``parallel_trends=False``. Larger values are easier to detect.
    unit_sd:
        SD of the unit fixed effects (between-unit level heterogeneity).
    time_trend:
        Slope of the common time trend shared by both groups.
    noise_sd:
        SD of the idiosyncratic error.
    ar1:
        First-order autocorrelation of the within-unit error in ``[0, 1)``.
        Nonzero values induce serial correlation — the condition under which
        homoskedastic OLS standard errors understate uncertainty (Bertrand,
        Duflo & Mullainathan 2004). Use it to show cluster-robust inference
        earning its keep.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Columns ``unit``, ``period``, ``treated`` (0/1 group indicator),
        ``post`` (0/1), ``y``. ``df.attrs`` holds ``true_effect`` and the full
        parameter set under ``dgp``.
    """
    if n_treated < 1 or n_control < 1:
        raise ValueError("need at least one treated and one control unit")
    if n_periods < 4:
        raise ValueError("need at least 4 periods to form pre/post windows")
    if not 0.0 <= ar1 < 1.0:
        raise ValueError("ar1 must be in [0, 1)")

    t0 = treatment_period if treatment_period is not None else n_periods // 2
    if not 0 < t0 < n_periods:
        raise ValueError("treatment_period must fall strictly inside the panel")

    rng = np.random.default_rng(seed)
    g = 0.0 if parallel_trends else float(trend_violation)

    n_units = n_treated + n_control
    unit_fe = rng.normal(0.0, unit_sd, size=n_units)
    treated_flag = np.array([1] * n_treated + [0] * n_control)

    periods = np.arange(n_periods)
    post_flags = (periods >= t0).astype(int)

    rows = []
    for i in range(n_units):
        treated = int(treated_flag[i])
        # within-unit AR(1) error path
        e = np.empty(n_periods)
        e[0] = rng.normal(0.0, noise_sd)
        for t in range(1, n_periods):
            e[t] = ar1 * e[t - 1] + rng.normal(0.0, noise_sd)
        for t in range(n_periods):
            post = int(post_flags[t])
            y = (
                unit_fe[i]
                + time_trend * t
                + g * treated * t
                + true_effect * treated * post
                + e[t]
            )
            rows.append(
                {"unit": i, "period": t, "treated": treated, "post": post, "y": y}
            )

    df = pd.DataFrame(rows)
    df.attrs["true_effect"] = float(true_effect)
    df.attrs["dgp"] = {
        "kind": "did",
        "n_treated": n_treated,
        "n_control": n_control,
        "n_periods": n_periods,
        "treatment_period": t0,
        "true_effect": float(true_effect),
        "parallel_trends": bool(parallel_trends),
        "trend_violation": g,
        "unit_sd": unit_sd,
        "time_trend": time_trend,
        "noise_sd": noise_sd,
        "ar1": ar1,
        "seed": seed,
    }
    return df


# ---------------------------------------------------------------------------- #
# Staggered adoption — validation fixture for the staggered-aware method
# ---------------------------------------------------------------------------- #
def make_staggered(
    *,
    cohort_onsets: Sequence[int] = (5, 8, 11),
    n_per_cohort: int = 6,
    n_never: int = 12,
    n_periods: int = 16,
    base_effect: float = 2.0,
    dynamic: float = 0.0,
    parallel_trends: bool = True,
    trend_violation: float = 0.4,
    unit_sd: float = 1.0,
    time_trend: float = 0.15,
    noise_sd: float = 1.0,
    ar1: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Staggered-adoption panel: cohorts switch on at different times.

    Each cohort in ``cohort_onsets`` contains ``n_per_cohort`` units that adopt
    treatment at that period; ``n_never`` units never adopt (clean controls).
    The per-cell treatment effect is::

        effect_it = base_effect + dynamic * (t - onset_i)      for t >= onset_i

    so ``dynamic=0`` is a constant effect and ``dynamic>0`` ramps up with time
    since treatment. ``df.attrs['true_effect']`` is the **true ATT**: the average
    of ``effect_it`` over all treated (unit, period) cells.

    Routing and the Goodman-Bacon lesson
    ------------------------------------
    With ``post`` (per-unit onset) the router sends this to the Callaway-Sant'Anna
    staggered estimator (:func:`decisive.tier1_observational.staggered`), which
    recovers ``true_effect`` even under dynamic effects. The naive 2×2
    (:func:`decisive.tier1_observational.did.did`) is **biased** on the same data
    — already-treated units leak in as controls (the Goodman-Bacon "forbidden
    comparison") — which is exactly the contrast gallery lesson 09 draws.
    ``parallel_trends=False`` additionally injects a differential trend (as in
    :func:`make_did`), which the pre-period-ATT test flags.

    Columns: ``unit``, ``period``, ``treated`` (ever-treated 0/1),
    ``post`` (unit-specific, ``1`` once ``period >= onset``), ``cohort`` (onset
    period, ``-1`` for never-treated), ``y``.
    """
    if n_per_cohort < 1 or n_never < 1:
        raise ValueError("need at least one unit per cohort and one never-treated unit")
    if n_periods < 4:
        raise ValueError("need at least 4 periods")
    if not 0.0 <= ar1 < 1.0:
        raise ValueError("ar1 must be in [0, 1)")
    for onset in cohort_onsets:
        if not 0 < onset < n_periods:
            raise ValueError(f"cohort onset {onset} must fall strictly inside the panel")

    rng = np.random.default_rng(seed)
    g = 0.0 if parallel_trends else float(trend_violation)

    onsets: list[Optional[int]] = []
    for onset in cohort_onsets:
        onsets.extend([int(onset)] * n_per_cohort)
    onsets.extend([None] * n_never)
    n_units = len(onsets)
    unit_fe = rng.normal(0.0, unit_sd, size=n_units)

    rows = []
    treated_effect_sum = 0.0
    treated_cells = 0
    for i, onset in enumerate(onsets):
        treated = int(onset is not None)
        e = _ar1_series(rng, n_periods, noise_sd, ar1)
        for t in range(n_periods):
            post = int(treated and t >= onset)
            eff = (base_effect + dynamic * (t - onset)) if post else 0.0
            if post:
                treated_effect_sum += eff
                treated_cells += 1
            y = unit_fe[i] + time_trend * t + g * treated * t + eff + e[t]
            rows.append({
                "unit": i, "period": t, "treated": treated, "post": post,
                "cohort": onset if onset is not None else -1, "y": y,
            })

    att = treated_effect_sum / treated_cells if treated_cells else 0.0
    df = pd.DataFrame(rows)
    df.attrs["true_effect"] = float(att)
    df.attrs["dgp"] = {
        "kind": "staggered_did", "cohort_onsets": list(cohort_onsets),
        "n_per_cohort": n_per_cohort, "n_never": n_never, "n_periods": n_periods,
        "base_effect": base_effect, "dynamic": dynamic, "true_att": float(att),
        "parallel_trends": bool(parallel_trends), "trend_violation": g,
        "noise_sd": noise_sd, "ar1": ar1, "seed": seed,
    }
    return df


# ---------------------------------------------------------------------------- #
# Cross-sectional confounding — selection on observables (+ an unobserved knob)
# ---------------------------------------------------------------------------- #
def make_confounded(
    *,
    n: int = 400,
    true_effect: float = 1.0,
    confounding: float = 1.0,
    unobserved: float = 0.0,
    noise_sd: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Cross-sectional treatment with confounding — the canonical backdoor.

    A confounder drives both treatment assignment and the outcome, so the naive
    difference in means is biased. Adjusting for the *observed* part of the
    confounder recovers ``true_effect`` — unless ``unobserved > 0``, the fraction
    of confounding that lives in a variable you don't get to see.

    Model (confounder split into an observed ``x`` and a hidden part)::

        c_i   = (1 - unobserved) * x_i + unobserved * u_i     (x observed, u hidden)
        T_i   ~ Bernoulli(sigmoid(confounding * c_i))          (selection)
        y_i   = true_effect * T_i + 2*confounding * c_i + noise

    Columns: ``id``, ``treated`` (0/1), ``x`` (the observed confounder), ``y``.
    ``df.attrs['true_effect']`` is the ground truth.

    Recover it with a few lines (runnable today, no analyzer needed)::

        >>> import numpy as np, pandas as pd
        >>> df = make_confounded(true_effect=1.0, confounding=1.5, seed=0)
        >>> naive = df.loc[df.treated==1,'y'].mean() - df.loc[df.treated==0,'y'].mean()
        >>> X = np.column_stack([np.ones(len(df)), df.treated, df.x])
        >>> adj = np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)[0][1]
        >>> round(naive, 2), round(adj, 2)   # naive is biased high; adj ~ 1.0
    """
    if n < 10:
        raise ValueError("need at least 10 observations")
    if not 0.0 <= unobserved < 1.0:
        raise ValueError("unobserved must be in [0, 1)")

    rng = np.random.default_rng(seed)
    x_obs = rng.normal(size=n)
    u_hidden = rng.normal(size=n)
    c = (1.0 - unobserved) * x_obs + unobserved * u_hidden

    logits = confounding * c
    p = 1.0 / (1.0 + np.exp(-logits))
    treated = rng.binomial(1, p)
    y = true_effect * treated + 2.0 * confounding * c + rng.normal(0.0, noise_sd, size=n)

    df = pd.DataFrame({"id": np.arange(n), "treated": treated, "x": x_obs, "y": y})
    df.attrs["true_effect"] = float(true_effect)
    df.attrs["dgp"] = {
        "kind": "confounded", "n": n, "true_effect": float(true_effect),
        "confounding": confounding, "unobserved": unobserved,
        "noise_sd": noise_sd, "seed": seed,
    }
    return df


# ---------------------------------------------------------------------------- #
# Regression discontinuity — sharp cutoff, with a manipulation break-knob
# ---------------------------------------------------------------------------- #
def make_rdd(
    *,
    n: int = 1000,
    true_effect: float = 0.5,
    cutoff: float = 0.0,
    slope: float = 1.0,
    curvature: float = 0.0,
    manipulation: float = 0.0,
    noise_sd: float = 0.3,
    seed: int = 0,
) -> pd.DataFrame:
    """Sharp regression discontinuity: treatment switches at a cutoff.

    Units are treated iff their running variable crosses ``cutoff``. The outcome
    is smooth in the running variable except for a jump of size ``true_effect``
    at the cutoff — the identified local effect. Identification rests on units
    being unable to precisely sort around the cutoff; ``manipulation`` breaks
    exactly that: a fraction of just-below units push themselves just above and
    carry a positive outcome bump, so the estimated jump is inflated.

    Columns: ``id``, ``running`` (the running variable), ``treated`` (0/1),
    ``y``. ``df.attrs`` carries ``true_effect`` and ``cutoff``.

    Recover it with a local linear fit on each side (runnable today)::

        >>> df = make_rdd(true_effect=0.5, seed=0)
        >>> import numpy as np
        >>> h = 0.3
        >>> near = df[(df.running > -h) & (df.running < h)]
        >>> above = near[near.treated == 1]; below = near[near.treated == 0]
        >>> ja = np.polyfit(above.running, above.y, 1)[1]   # intercept at cutoff
        >>> jb = np.polyfit(below.running, below.y, 1)[1]
        >>> round(ja - jb, 2)   # ~ 0.5 when manipulation == 0
    """
    if n < 20:
        raise ValueError("need at least 20 observations")
    if not 0.0 <= manipulation < 1.0:
        raise ValueError("manipulation must be in [0, 1)")

    rng = np.random.default_rng(seed)
    running = rng.uniform(-1.0, 1.0, size=n)

    if manipulation > 0.0:
        # units just below the cutoff sort just above it, and they are the ones
        # who would gain — attach a positive outcome bump to the sorters.
        band = (running >= cutoff - 0.1) & (running < cutoff)
        sorters = band & (rng.random(n) < manipulation)
        running = np.where(sorters, cutoff + rng.uniform(0.0, 0.05, size=n), running)
    else:
        sorters = np.zeros(n, dtype=bool)

    treated = (running >= cutoff).astype(int)
    centered = running - cutoff
    f = slope * centered + curvature * centered**2
    y = f + true_effect * treated + rng.normal(0.0, noise_sd, size=n)
    y = y + sorters * 0.5  # the manipulation bump

    df = pd.DataFrame({"id": np.arange(n), "running": running, "treated": treated, "y": y})
    df.attrs["true_effect"] = float(true_effect)
    df.attrs["cutoff"] = float(cutoff)
    df.attrs["dgp"] = {
        "kind": "rdd", "n": n, "true_effect": float(true_effect), "cutoff": cutoff,
        "slope": slope, "curvature": curvature, "manipulation": manipulation,
        "noise_sd": noise_sd, "seed": seed,
    }
    return df


# ---------------------------------------------------------------------------- #
# Interrupted time series — single series, with a curvature break-knob
# ---------------------------------------------------------------------------- #
def make_its(
    *,
    n_periods: int = 48,
    treatment_period: Optional[int] = None,
    true_effect: float = 2.0,
    level: float = 10.0,
    slope: float = 0.1,
    slope_change: float = 0.0,
    curvature: float = 0.0,
    ar1: float = 0.0,
    noise_sd: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Single-series interrupted time series with an intervention level shift.

    One unit observed over time; at ``treatment_period`` the series jumps by
    ``true_effect`` (and its slope changes by ``slope_change``). Identification
    assumes the pre-intervention trend, extrapolated, is the counterfactual —
    which ``curvature`` breaks: a smooth pre-existing nonlinearity that a linear
    segmented fit misattributes as a discontinuous jump. ``ar1`` adds serial
    correlation (so naive SEs understate uncertainty).

    Columns: ``period``, ``y``, ``post`` (0/1). ``df.attrs['true_effect']`` is
    the level shift.

    Recover it with a segmented regression (runnable today)::

        >>> df = make_its(true_effect=2.0, seed=0)
        >>> import numpy as np
        >>> t = df.period.to_numpy(); post = df.post.to_numpy()
        >>> X = np.column_stack([np.ones(len(df)), t, post, post*(t - t[post.argmax()])])
        >>> beta = np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)[0]
        >>> round(beta[2], 2)   # ~ 2.0 when curvature == 0
    """
    if n_periods < 8:
        raise ValueError("need at least 8 periods")
    if not 0.0 <= ar1 < 1.0:
        raise ValueError("ar1 must be in [0, 1)")
    t0 = treatment_period if treatment_period is not None else n_periods // 2
    if not 0 < t0 < n_periods:
        raise ValueError("treatment_period must fall strictly inside the series")

    rng = np.random.default_rng(seed)
    t = np.arange(n_periods)
    post = (t >= t0).astype(int)
    centered = t - t0
    trend = level + slope * t + curvature * centered**2
    effect = true_effect * post + slope_change * post * centered
    y = trend + effect + _ar1_series(rng, n_periods, noise_sd, ar1)

    df = pd.DataFrame({"period": t, "y": y, "post": post})
    df.attrs["true_effect"] = float(true_effect)
    df.attrs["dgp"] = {
        "kind": "its", "n_periods": n_periods, "treatment_period": t0,
        "true_effect": float(true_effect), "level": level, "slope": slope,
        "slope_change": slope_change, "curvature": curvature,
        "ar1": ar1, "noise_sd": noise_sd, "seed": seed,
    }
    return df


# ---------------------------------------------------------------------------- #
# Synthetic control — one treated unit, a donor pool, a factor structure
# ---------------------------------------------------------------------------- #
def make_synthetic_control(
    *,
    n_donors: int = 15,
    n_periods: int = 30,
    treatment_period: Optional[int] = None,
    true_effect: float = 3.0,
    n_factors: int = 3,
    spanned: bool = True,
    span_size: int = 5,
    idiosyncratic: float = 1.2,
    level_sd: float = 1.0,
    noise_sd: float = 0.3,
    seed: int = 0,
) -> pd.DataFrame:
    """One treated unit + a donor pool, driven by common latent factors.

    Units follow a factor model ``y_it = level_i + loadings_i · factors_t + e_it``
    (the factors are smooth random-walk paths shared across units). Synthetic
    control reconstructs the treated unit's counterfactual as a weighted average
    of donors — which works precisely when the treated unit lies inside the
    donors' span.

    * ``spanned=True`` (default): the treated unit's level and factor loadings
      are a convex combination of ``span_size`` donors, so a weighted donor
      average matches its pre-period and SC recovers ``true_effect``.
    * ``spanned=False``: the treated unit loads on an **extra factor no donor
      sees** (strength ``idiosyncratic``). No convex combination of donors can
      reproduce it, so the pre-period fit fails — the SC counterfactual is not
      credible, and the verdict should refuse it. That is the break-knob.

    Columns: ``unit`` (0 = treated, 1..n_donors = donors), ``period``,
    ``treated`` (1 for the treated unit), ``post`` (0/1), ``y``.
    ``df.attrs['true_effect']`` is the ground truth.
    """
    if n_donors < 3:
        raise ValueError("need at least 3 donor units")
    if n_periods < 8:
        raise ValueError("need at least 8 periods")
    if n_factors < 1:
        raise ValueError("need at least one factor")
    t0 = treatment_period if treatment_period is not None else (2 * n_periods) // 3
    if not 0 < t0 < n_periods:
        raise ValueError("treatment_period must fall strictly inside the panel")

    rng = np.random.default_rng(seed)
    periods = np.arange(n_periods)
    post = (periods >= t0).astype(int)

    # shared factors: smooth random-walk paths (K x T)
    factors = np.cumsum(rng.normal(0.0, 1.0, size=(n_factors, n_periods)), axis=1)
    donor_load = rng.uniform(0.0, 1.0, size=(n_donors, n_factors))
    donor_level = rng.normal(0.0, level_sd, size=n_donors)

    if spanned:
        idx = rng.choice(n_donors, size=min(span_size, n_donors), replace=False)
        w = rng.dirichlet(np.ones(len(idx)))
        treated_load = w @ donor_load[idx]
        treated_level = float(w @ donor_level[idx])
        unique = np.zeros(n_periods)
    else:
        treated_load = rng.uniform(0.0, 1.0, size=n_factors)
        treated_level = float(rng.normal(0.0, level_sd))
        # a factor path no donor loads on — unspannable
        unique = idiosyncratic * np.cumsum(rng.normal(0.0, 1.0, size=n_periods))

    rows = []
    # treated unit (id 0)
    treated_base = treated_level + treated_load @ factors + unique
    y_treated = treated_base + true_effect * post + rng.normal(0.0, noise_sd, n_periods)
    for t in range(n_periods):
        rows.append({"unit": 0, "period": t, "treated": 1, "post": int(post[t]),
                     "y": float(y_treated[t])})
    # donors (ids 1..n_donors)
    for i in range(n_donors):
        yi = donor_level[i] + donor_load[i] @ factors + rng.normal(0.0, noise_sd, n_periods)
        for t in range(n_periods):
            rows.append({"unit": i + 1, "period": t, "treated": 0, "post": int(post[t]),
                         "y": float(yi[t])})

    df = pd.DataFrame(rows)
    df.attrs["true_effect"] = float(true_effect)
    df.attrs["dgp"] = {
        "kind": "synthetic_control", "n_donors": n_donors, "n_periods": n_periods,
        "treatment_period": t0, "true_effect": float(true_effect),
        "n_factors": n_factors, "spanned": bool(spanned), "span_size": span_size,
        "idiosyncratic": idiosyncratic, "level_sd": level_sd, "noise_sd": noise_sd,
        "seed": seed,
    }
    return df
