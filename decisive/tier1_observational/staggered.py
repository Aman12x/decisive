"""Staggered adoption — Callaway & Sant'Anna group-time ATTs (ROADMAP M3).

When units adopt treatment at *different* times, the naive two-way fixed-effects
(2×2) DiD is biased: already-treated units get used as controls for later
adopters (the Goodman-Bacon "forbidden comparison"), and under dynamic or
heterogeneous effects that contaminates the estimate — sometimes with the wrong
sign.

Callaway & Sant'Anna (2021) fix this by only making *clean* comparisons. For
each cohort ``g`` (units first treated at time g) and each time ``t`` we form a
2×2 DiD — the cohort's change from its own baseline period ``g-1`` to ``t``,
differenced against a comparison group that is **not yet treated** at ``t``
(never-treated units when available). Those group-time effects ATT(g,t) are then
aggregated into an overall ATT and an event study by relative time.

    ATT(g,t) → overall ATT (clean) + event study → cluster-bootstrap inference
    → pre-period ATTs test parallel trends (can BLOCK) → trust → verdict.

The pre-treatment ATT(g,t) (relative time < 0) are placebo estimates that should
be zero under parallel trends; a significant one blocks the causal claim, exactly
as in ordinary DiD.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..inference.tdist import t_ppf, t_two_sided_p
from ..result import AssumptionCheck, ExperimentResult

_N_BOOT = 500
_MIN_COHORT = 2


def callaway_santanna(
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    time: str,
    unit: str,
    post: Optional[str] = None,
    min_effect: float = 0.0,
    ci_level: float = 0.95,
    n_boot: int = _N_BOOT,
    seed: int = 0,
) -> ExperimentResult:
    """Estimate a staggered-adoption ATT (Callaway-Sant'Anna) and return a verdict."""
    if time is None or unit is None:
        raise ValueError("staggered adoption requires both `time` and `unit`")

    df = data.copy()
    df["_y"] = pd.to_numeric(df[outcome], errors="coerce")
    df["_t"] = pd.to_numeric(df[time], errors="coerce")
    df = df.dropna(subset=["_y", "_t"])

    # wide panel + per-unit onset
    wide = df.pivot_table(index=unit, columns="_t", values="_y", aggfunc="mean").sort_index()
    if wide.isna().any().any():
        raise ValueError("staggered adoption needs a balanced panel")
    units = list(wide.index)
    times = np.array(sorted(wide.columns), dtype=float)
    Y = wide[sorted(wide.columns)].to_numpy(dtype=float)  # n_units x n_times
    onset = _unit_onsets(df, unit=unit, time="_t", treatment=treatment, post=post, units=units)

    finite = onset[np.isfinite(onset)]
    if finite.size == 0:
        raise ValueError("no treated units found for staggered adoption")
    if np.unique(finite).size < 2:
        raise ValueError("only one adoption time — use ordinary difference-in-differences")

    time_index = {float(v): i for i, v in enumerate(times)}
    point = _compute(Y, onset, times, time_index, np.arange(len(units)))
    effect = point["overall"]

    # --- cluster bootstrap over units ------------------------------------- #
    rng = np.random.default_rng(seed)
    n_units = len(units)
    boot_overall = np.empty(n_boot)
    pre_es = sorted(e for e in point["event"] if e < 0)
    boot_pre = {e: np.empty(n_boot) for e in pre_es}
    for b in range(n_boot):
        sel = rng.integers(0, n_units, size=n_units)
        res = _compute(Y, onset, times, time_index, sel)
        boot_overall[b] = res["overall"]
        for e in pre_es:
            boot_pre[e][b] = res["event"].get(e, np.nan)
    boot_overall = boot_overall[np.isfinite(boot_overall)]
    boot_se = float(np.std(boot_overall, ddof=1)) if boot_overall.size > 1 else float("nan")
    lo, hi = np.quantile(boot_overall, [(1 - ci_level) / 2, 1 - (1 - ci_level) / 2])
    ci = (float(lo), float(hi))
    p_value = t_two_sided_p(effect / boot_se, max(n_units - 1, 1)) if boot_se > 0 else None

    # --- parallel trends from pre-period ATTs (Bonferroni across pre e) ---- #
    checks: list[AssumptionCheck] = []
    caveats: list[str] = []
    pt_passed, pt_detail, worst_pre = _pretrends(point, boot_pre, n_units)
    checks.append(
        AssumptionCheck(name="parallel_trends", passed=pt_passed, severity="block",
                        detail=pt_detail)
    )

    n_never = int(np.sum(~np.isfinite(onset)))
    checks.append(
        AssumptionCheck(
            name="comparison_group",
            passed=n_never >= 1,
            severity="warn",
            detail=(
                f"{n_never} never-treated comparison units"
                if n_never >= 1
                else "no never-treated units — using not-yet-treated comparisons"
            ),
        )
    )

    cohort_sizes = [int(np.sum(onset == g)) for g in np.unique(finite)]
    small = min(cohort_sizes)
    checks.append(
        AssumptionCheck(
            name="cohort_sizes",
            passed=small >= _MIN_COHORT,
            severity="warn",
            detail=(
                f"smallest cohort has {small} unit(s) — ATT(g,t) is noisy"
                if small < _MIN_COHORT
                else f"{len(cohort_sizes)} cohorts, smallest has {small} units"
            ),
        )
    )

    robustness = {
        "overturn_multiplier": (abs(effect) / boot_se) if boot_se and boot_se > 0 else None,
        "worst_pre_period_att": worst_pre,
        "note": "cluster-bootstrap over units; clean (not-yet-treated) comparisons",
    }

    # event study arrays for the plot
    es = sorted(point["event"])
    att_e = np.array([point["event"][e] for e in es])
    se_e = np.array([
        (np.nanstd(boot_pre[e], ddof=1) if e in boot_pre else np.nan) for e in es
    ])
    artifacts = {
        "kind": "staggered",
        "event_times": np.array(es, dtype=float),
        "event_atts": att_e,
        "event_ses": se_e,
        "effect": effect,
        "ci": ci,
        "min_effect": min_effect,
        "n_cohorts": len(cohort_sizes),
    }

    return ExperimentResult.build(
        effect=effect,
        ci=ci,
        ci_level=ci_level,
        p_value=p_value,
        design="staggered-adoption",
        method="callaway_santanna",
        n_used=int(df.shape[0]),
        assumptions=checks,
        caveats=caveats,
        robustness=robustness,
        artifacts=artifacts,
        min_effect=min_effect,
    )


# ---------------------------------------------------------------------------- #
# core: group-time ATTs from a (possibly bootstrapped) unit selection
# ---------------------------------------------------------------------------- #
def _compute(Y, onset, times, time_index, sel) -> dict:
    """Overall ATT and event-study ATTs from the units in ``sel`` (with repeats)."""
    sel_onset = onset[sel]
    never = sel[~np.isfinite(sel_onset)]
    cohorts = np.unique(sel_onset[np.isfinite(sel_onset)])

    num = den = 0.0
    event_num: dict[int, float] = {}
    event_den: dict[int, float] = {}
    for g in cohorts:
        base_i = time_index.get(float(g - 1))
        if base_i is None:
            continue
        cohort_rows = sel[sel_onset == g]
        n_g = len(cohort_rows)
        if n_g == 0:
            continue
        d_treat_all = Y[cohort_rows] - Y[cohort_rows, base_i][:, None]
        d_treat = d_treat_all.mean(axis=0)  # per time
        for ti, tval in enumerate(times):
            if ti == base_i:
                continue
            comp = never if never.size else sel[sel_onset > tval]
            if comp.size == 0:
                continue
            d_comp = (Y[comp, ti] - Y[comp, base_i]).mean()
            att = d_treat[ti] - d_comp
            e = int(round(tval - g))
            event_num[e] = event_num.get(e, 0.0) + n_g * att
            event_den[e] = event_den.get(e, 0.0) + n_g
            if tval >= g:  # post cells → overall
                num += n_g * att
                den += n_g
    overall = num / den if den else float("nan")
    event = {e: event_num[e] / event_den[e] for e in event_num if event_den[e]}
    return {"overall": overall, "event": event}


def _pretrends(point, boot_pre, n_units) -> tuple[bool, str, float]:
    """Test that pre-period ATT(g,t) are jointly zero (Bonferroni max-t)."""
    pre_es = sorted(e for e in point["event"] if e < 0)
    if not pre_es:
        return False, "no pre-treatment periods to test parallel trends", float("nan")
    worst_z = 0.0
    worst_att = 0.0
    dof = max(n_units - 1, 1)
    crit = t_ppf(1.0 - 0.025 / len(pre_es), dof)  # Bonferroni across pre periods
    violated = False
    for e in pre_es:
        att = point["event"][e]
        se = float(np.nanstd(boot_pre[e], ddof=1)) if e in boot_pre else float("nan")
        if se and se > 0 and np.isfinite(se):
            z = abs(att) / se
            if z > worst_z:
                worst_z, worst_att = z, att
            if z > crit:
                violated = True
    if violated:
        return (
            False,
            f"pre-treatment ATT(g,t) diverge from zero (worst |t|={worst_z:.1f} "
            "> Bonferroni bound) — parallel trends is not identified",
            worst_att,
        )
    return (
        True,
        f"pre-treatment ATT(g,t) consistent with zero (worst |t|={worst_z:.1f})",
        worst_att,
    )


def _unit_onsets(df, *, unit, time, treatment, post, units) -> np.ndarray:
    """First treated period per unit (np.inf for never-treated), aligned to ``units``."""
    if post is not None:
        active = df[_as_int(df[post]) == 1]
    else:
        active = df[_as_int(df[treatment]) == 1]
    onset_by_unit = active.groupby(unit)[time].min()
    return np.array(
        [float(onset_by_unit[u]) if u in onset_by_unit.index else np.inf for u in units],
        dtype=float,
    )


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
