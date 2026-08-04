"""Difference-in-differences — the sharpest Tier-1 wedge (docs/design.md §10.2).

The most common "I shipped to some regions" case, and it exercises the full
path this library is built around:

    estimate → assumption checks (parallel trends can BLOCK) → sensitivity
    → derived trust → recommendation → route back to plan/ on failure.

The estimator is the canonical 2x2 (generalizable to panel) DiD via OLS with a
treated×post interaction. The coefficient on that interaction is the effect.

Inference is **cluster-robust by unit** — the single most important correction
for real DiD data (Bertrand, Duflo & Mullainathan 2004): serial correlation
within a unit makes homoskedastic OLS standard errors badly overconfident.
When clusters are few (where even cluster-robust SEs are optimistic), a
design-based **permutation / placebo-in-space** test is run as a check and the
trust layer is told the CI is soft. Everything interesting is in these
guardrails, not the point estimate.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..design import diagnostics
from ..result import AssumptionCheck, ExperimentResult
from . import sensitivity

# Below these counts, cluster-robust normal-approximation inference is known to
# be anti-conservative; we lean on permutation inference and warn.
_MIN_TREATED_CLUSTERS = 5
_MIN_TOTAL_CLUSTERS = 10
_N_PERMUTATIONS = 2000
_N_WILD_BOOT = 999


def did(
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    time: str,
    unit: str,
    post: Optional[str] = None,
    min_effect: float = 0.0,
    ci_level: float = 0.95,
    n_permutations: int = _N_PERMUTATIONS,
    seed: int = 0,
) -> ExperimentResult:
    """Estimate a difference-in-differences effect and return a verdict.

    Parameters mirror :func:`decisive.analyze.analyze`. ``post`` flags the
    post-treatment period (0/1); if omitted it is derived as "any period at or
    after the first period in which a treated unit is treated".
    """
    if time is None or unit is None:
        raise ValueError("difference-in-differences requires both `time` and `unit`")

    df = data.copy()
    # `treatment` identifies the treated *group*; the DiD dummy is group×post.
    df["_treat"] = _group_indicator(df, unit=unit, treatment=treatment)
    if post is not None:
        df["_post"] = _as_int(df[post])
    else:
        df["_post"] = _derive_post(df, time=time, unit=unit, treatment=treatment)
    df["_y"] = pd.to_numeric(df[outcome], errors="coerce")
    df = df.dropna(subset=["_y"])

    n_used = len(df)
    unit_ids = df[unit].to_numpy()
    n_treated_clusters = int(df.loc[df["_treat"] == 1, unit].nunique())
    n_total_clusters = int(df[unit].nunique())
    few_clusters = (
        n_treated_clusters < _MIN_TREATED_CLUSTERS
        or n_total_clusters < _MIN_TOTAL_CLUSTERS
    )

    # --- estimate + cluster-robust inference ------------------------------- #
    # Critical value from Student-t with G-1 dof (G = clusters), not the normal
    # quantile: with few clusters the normal is too narrow and CIs undercover
    # (the standard small-cluster correction; cf. Stata's cluster SEs).
    effect, se_classical, se_cluster = _did_ols_cluster(df, unit_ids=unit_ids)
    dof_clusters = max(n_total_clusters - 1, 1)
    crit = _t_ppf(0.5 + ci_level / 2.0, dof_clusters)
    ci = (effect - crit * se_cluster, effect + crit * se_cluster)
    p_cluster = _t_two_sided_p(
        effect / se_cluster if se_cluster > 0 else 0.0, dof_clusters
    )
    # Few clusters: the analytic t(G-1) interval still undercovers. The wild
    # cluster bootstrap (Rademacher weights, percentile-t) is the recognized fix
    # and restores near-nominal coverage — use it for the CI where it earns its
    # keep, and keep the fast analytic interval when clusters are plentiful.
    ci_method = "cluster-robust t(G-1)"
    if few_clusters:
        ci = _wild_cluster_ci(
            df, unit_ids=unit_ids, se_cluster=se_cluster, ci_level=ci_level,
            n_boot=_N_WILD_BOOT, seed=seed,
        )
        ci_method = "wild cluster bootstrap"
    effect_excludes_zero = (ci[0] > 0) or (ci[1] < 0)

    # Design-based permutation p-value: reassign treated labels across units and
    # recompute the DiD coefficient. Robust to serial correlation and to few
    # clusters, where the normal-approx cluster p-value is optimistic.
    p_perm, perm_null = _permutation_test(
        df, effect=effect, unit=unit, n_treated_units=n_treated_clusters,
        n_permutations=n_permutations, seed=seed,
    )
    # When clusters are few, trust the permutation p over the normal approx.
    p_value = p_perm if few_clusters else p_cluster

    # --- assumption checks ------------------------------------------------- #
    checks: list[AssumptionCheck] = []
    caveats: list[str] = []

    pt = diagnostics.parallel_trends_test(
        df, outcome="_y", time=time, unit=unit, treatment="_treat", post="_post"
    )
    pt_passed, pt_detail = diagnostics.assess_parallel_trends(
        pt, effect=effect, effect_excludes_zero=effect_excludes_zero
    )
    checks.append(
        AssumptionCheck(
            name="parallel_trends",
            passed=pt_passed,
            severity="block",  # the identifying assumption — its failure blocks
            detail=pt_detail,
        )
    )

    n_controls = diagnostics.count_control_units(df, unit=unit, treatment="_treat")
    checks.append(
        AssumptionCheck(
            name="control_group_size",
            passed=n_controls >= 5,
            severity="warn",
            detail=(
                f"{n_controls} control unit(s) — CI may be optimistic"
                if n_controls < 5
                else f"{n_controls} control units available"
            ),
        )
    )

    # Cluster-count reliability: even with enough controls, few *clusters* make
    # any analytic SE optimistic. Report it as its own soft check.
    checks.append(
        AssumptionCheck(
            name="cluster_count",
            passed=not few_clusters,
            severity="warn",
            detail=(
                f"{n_treated_clusters} treated / {n_total_clusters} total clusters — "
                f"CI from the {ci_method}; cross-checked by permutation "
                f"(placebo p={p_perm:.3f})"
                if few_clusters
                else f"{n_total_clusters} clusters — cluster-robust inference is sound"
            ),
        )
    )
    if few_clusters:
        caveats.append(
            "Few clusters: prefer the permutation/placebo p-value over the "
            "analytic CI, and consider a placebo-in-time check before trusting "
            "the magnitude."
        )

    # --- sensitivity / robustness ----------------------------------------- #
    robustness = sensitivity.robustness_report(
        effect=effect, se=se_cluster, ci=ci, permutation_p=p_perm,
        se_inflation=(se_cluster / se_classical if se_classical > 0 else None),
    )
    # HonestDiD (Rambachan-Roth) breakdown, when the panel supports an event
    # study. Upgrades the binary pre-trends gate with a graded robustness number.
    from . import honest_did as _honest

    honest_M = _honest.breakdown_only(
        df, treatment="_treat", outcome="_y", time=time, unit=unit, post="_post",
        ci_level=ci_level,
    )
    if honest_M is not None:
        robustness["honest_breakdown_M"] = honest_M

    # --- plot-ready diagnostics ------------------------------------------- #
    artifacts = _build_did_artifacts(
        df, time=time, effect=effect, ci=ci, min_effect=min_effect,
        perm_null=perm_null, pre_trend=pt,
    )

    return ExperimentResult.build(
        effect=effect,
        ci=ci,
        ci_level=ci_level,
        p_value=p_value,
        design="difference-in-differences",
        method="did_ols_interaction",
        n_used=n_used,
        assumptions=checks,
        caveats=caveats,
        robustness=robustness,
        artifacts=artifacts,
        min_effect=min_effect,
    )


def _build_did_artifacts(
    df: pd.DataFrame, *, time: str, effect: float, ci: tuple[float, float],
    min_effect: float, perm_null: np.ndarray, pre_trend,
) -> dict:
    """Assemble the payload ``result.plot()`` needs, from data already in hand.

    Trajectories are group means over time — the "counterfactual made explicit"
    that makes a pre-trend divergence visible to the eye. Purely presentational;
    nothing here feeds trust or the verdict.
    """
    g = df.groupby([time, "_treat"])["_y"].mean().reset_index()
    treated = g[g["_treat"] == 1].sort_values(time)
    control = g[g["_treat"] == 0].sort_values(time)
    post_times = pd.to_numeric(df.loc[df["_post"] == 1, time], errors="coerce")
    intervention = float(post_times.min()) if len(post_times) else None
    return {
        "kind": "did",
        "treated_times": treated[time].to_numpy(),
        "treated_means": treated["_y"].to_numpy(),
        "control_times": control[time].to_numpy(),
        "control_means": control["_y"].to_numpy(),
        "intervention_time": intervention,
        "effect": effect,
        "ci": ci,
        "min_effect": min_effect,
        "permutation_null": np.asarray(perm_null, dtype=float),
        "pre_trend": {
            "slope": pre_trend.slope,
            "p_value": pre_trend.p_value,
            "passed_at_alpha": pre_trend.passed_at_alpha,
            "testable": pre_trend.testable,
        },
    }


# ---------------------------------------------------------------------------- #
# estimation + inference
# ---------------------------------------------------------------------------- #
def _design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) for y ~ 1 + treat + post + treat*post."""
    treat = df["_treat"].to_numpy(dtype=float)
    post = df["_post"].to_numpy(dtype=float)
    y = df["_y"].to_numpy(dtype=float)
    inter = treat * post
    X = np.column_stack([np.ones(len(df)), treat, post, inter])
    return X, y


def _did_ols_cluster(
    df: pd.DataFrame, *, unit_ids: np.ndarray
) -> tuple[float, float, float]:
    """OLS DiD with classical and cluster-robust SEs for the interaction.

    Returns ``(effect, se_classical, se_cluster)``. The cluster-robust variance
    is the CR1 (Liang-Zeger) sandwich with the standard finite-sample
    correction ``G/(G-1) * (N-1)/(N-K)``.
    """
    X, y = _design_matrix(df)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    effect = float(beta[3])

    # classical (homoskedastic) SE — kept only to report the inflation factor
    dof = max(n - k, 1)
    sigma2 = float(resid @ resid) / dof
    se_classical = float(np.sqrt(max(XtX_inv[3, 3] * sigma2, 0.0)))

    # cluster-robust (CR1) meat: sum_g (X_g' u_g)(X_g' u_g)'
    meat = np.zeros((k, k))
    for g in np.unique(unit_ids):
        rows = unit_ids == g
        Xg = X[rows]
        ug = resid[rows]
        s = Xg.T @ ug
        meat += np.outer(s, s)
    G = len(np.unique(unit_ids))
    correction = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    V = correction * (XtX_inv @ meat @ XtX_inv)
    se_cluster = float(np.sqrt(max(V[3, 3], 0.0)))
    # guard against a degenerate zero cluster SE (e.g. G==1)
    if se_cluster <= 0:
        se_cluster = se_classical
    return effect, se_classical, se_cluster


def _wild_cluster_ci(
    df: pd.DataFrame, *, unit_ids: np.ndarray, se_cluster: float,
    ci_level: float, n_boot: int, seed: int,
) -> tuple[float, float]:
    """Unrestricted wild cluster bootstrap-t CI for the DiD interaction.

    For each draw, flip each cluster's residuals by a Rademacher weight
    (±1), refit, and form the studentized statistic
    ``t* = (β* − β̂) / se*``. The percentile-t interval reflects those bootstrap
    quantiles back through the analytic SE — the Cameron-Gelbach-Miller fix for
    the few-cluster regime where the normal/t reference undercovers.
    """
    X, y = _design_matrix(df)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    P = XtX_inv @ X.T
    beta = P @ y
    u = y - X @ beta
    b_hat = float(beta[3])

    uniq = np.unique(unit_ids)
    masks = [unit_ids == g for g in uniq]
    G = len(uniq)
    corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0

    def cluster_se(resid: np.ndarray) -> float:
        meat = np.zeros((k, k))
        for m in masks:
            s = X[m].T @ resid[m]
            meat += np.outer(s, s)
        V = corr * (XtX_inv @ meat @ XtX_inv)
        return float(np.sqrt(max(V[3, 3], 0.0)))

    cmap = np.zeros(n, dtype=int)
    for i, m in enumerate(masks):
        cmap[m] = i
    rng = np.random.default_rng(seed)
    ts = np.empty(n_boot)
    for b in range(n_boot):
        v = rng.choice([-1.0, 1.0], size=G)[cmap]
        w = u * v
        db = P @ w
        se_star = cluster_se(w - X @ db)
        ts[b] = db[3] / se_star if se_star > 0 else 0.0

    a = 1.0 - ci_level
    q_lo, q_hi = np.quantile(ts, [a / 2, 1 - a / 2])
    se_hat = se_cluster if se_cluster > 0 else cluster_se(u)
    return (b_hat - se_hat * q_hi, b_hat - se_hat * q_lo)


def _permutation_test(
    df: pd.DataFrame,
    *,
    effect: float,
    unit: str,
    n_treated_units: int,
    n_permutations: int,
    seed: int,
) -> tuple[float, np.ndarray]:
    """Placebo-in-space test for the sharp null of no effect.

    Randomly reassign which units are "treated" (keeping the treated count
    fixed), recompute the DiD interaction coefficient, and measure how often a
    placebo assignment produces an effect at least as extreme as observed.
    ``post`` is time-based, so it is unchanged by relabelling — exactly what
    makes this a clean permutation. Design-based and valid with few clusters
    and serial correlation, where analytic SEs fail.

    Returns ``(p_value, null_distribution)``; the null array feeds the placebo
    histogram in ``result.plot()``.
    """
    units = df[unit].to_numpy()
    unique_units = np.unique(units)
    G = len(unique_units)
    if n_treated_units <= 0 or n_treated_units >= G:
        return float("nan"), np.empty(0)

    post = df["_post"].to_numpy(dtype=float)
    y = df["_y"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    obs = abs(effect)
    null = np.empty(n_permutations)
    count = 0
    for i in range(n_permutations):
        treated_units = set(rng.choice(unique_units, size=n_treated_units, replace=False))
        treat = np.fromiter((1.0 if u in treated_units else 0.0 for u in units),
                            dtype=float, count=len(units))
        b = _fast_did_coef(treat, post, y)
        null[i] = b
        if abs(b) >= obs:
            count += 1
    # +1 in numerator and denominator: never report an impossible p=0.
    return (count + 1) / (n_permutations + 1), null


def _fast_did_coef(treat: np.ndarray, post: np.ndarray, y: np.ndarray) -> float:
    """DiD interaction coefficient only, via group means (2x2 identity).

    beta_inter = (ȳ_treated,post - ȳ_treated,pre) - (ȳ_control,post - ȳ_control,pre)

    This is exact for the saturated OLS above and far cheaper inside the
    permutation loop than re-solving the normal equations each draw.
    """
    tp = (treat == 1) & (post == 1)
    tpre = (treat == 1) & (post == 0)
    cp = (treat == 0) & (post == 1)
    cpre = (treat == 0) & (post == 0)
    if not (tp.any() and tpre.any() and cp.any() and cpre.any()):
        return 0.0
    d_treat = y[tp].mean() - y[tpre].mean()
    d_ctrl = y[cp].mean() - y[cpre].mean()
    return float(d_treat - d_ctrl)


# ---------------------------------------------------------------------------- #
# group / period construction
# ---------------------------------------------------------------------------- #
def _group_indicator(
    df: pd.DataFrame, *, unit: str, treatment: str
) -> pd.Series:
    """Ever-treated indicator per unit (time-invariant group membership)."""
    active = _as_int(df[treatment])
    ever = active.groupby(df[unit]).transform("max")
    return ever.astype(int)


def _derive_post(
    df: pd.DataFrame, *, time: str, unit: str, treatment: str
) -> pd.Series:
    """Post = periods at/after treatment onset, derived from the data."""
    times = pd.to_numeric(df[time], errors="coerce")
    active = _as_int(df[treatment])
    onset_times = times[active == 1]
    group = _group_indicator(df, unit=unit, treatment=treatment)

    treated_rows = active[group == 1]
    if treated_rows.empty or treated_rows.nunique() < 2:
        raise ValueError(
            "cannot derive `post`: the treatment column does not vary over "
            "time within treated units, so treatment onset is undefined. "
            "Pass an explicit `post` column (0 = pre-period, 1 = post-period)."
        )

    intervention = onset_times.min()
    return (times >= intervention).astype(int)


# Student-t helpers live in inference.tdist (shared with ITS). Re-exported here
# under their historical private names so ``did._t_ppf`` / ``did._t_two_sided_p``
# keep resolving.
from ..inference.tdist import t_ppf as _t_ppf  # noqa: E402
from ..inference.tdist import t_two_sided_p as _t_two_sided_p  # noqa: E402


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
