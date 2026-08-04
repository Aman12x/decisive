"""Diagnostic plots attached to results (docs/design.md §4, ROADMAP M1.2).

The plot is a teaching surface: one figure that makes the *verdict* visible.
For difference-in-differences it draws three panels —

1. **Trajectories** — treated vs control group means over time with the
   intervention marked. A parallel-trends violation is visible to the eye here,
   and the pre-period is annotated with the test result.
2. **Placebo test** — the permutation (placebo-in-space) null distribution with
   the observed effect marked; "is this bigger than chance?" made concrete.
3. **Effect & verdict** — the estimate with its CI against zero and the user's
   decision threshold.

Everything is colored by ``trust`` (green/amber/grey/red), so the teaching loop
— clean data reads green and ships, broken data reads red and routes back to
``plan/`` — is legible at a glance. matplotlib is imported lazily so the core
library keeps no hard plotting dependency. Nothing here feeds trust or the
verdict; it only renders what the method already decided.
"""

from __future__ import annotations

import numpy as np

_TRUST_COLOR = {
    "strong": "#1a7f37",            # green
    "moderate": "#bf8700",          # amber
    "descriptive_only": "#57606a",  # grey
    "unreliable": "#cf222e",        # red
}

_REC_LABEL = {
    "ship": "Ship",
    "kill": "Kill",
    "inconclusive_run_a_real_test": "Inconclusive → run a real test",
}


def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "plotting requires matplotlib. Install with `pip install matplotlib` "
            "(or `pip install decisive[plot]`), or use result.summary()."
        ) from e
    return plt


def plot_result(result):
    """Render a diagnostic figure for an ``ExperimentResult``.

    Dispatches on the diagnostic payload the method attached: a DiD result draws
    the three-panel diagnostic; anything else falls back to an effect + CI plot.
    Returns the matplotlib ``Figure``.
    """
    art = result.artifacts or {}
    if art.get("kind") == "did":
        return _plot_did(result, art)
    if art.get("kind") == "its":
        return _plot_its(result, art)
    if art.get("kind") == "synthetic_control":
        return _plot_sc(result, art)
    if art.get("kind") == "staggered":
        return _plot_staggered(result, art)
    return _plot_effect_only(result)


def _trust_color(result) -> str:
    return _TRUST_COLOR.get(result.trust, "#57606a")


def _suptitle(fig, result) -> None:
    color = _trust_color(result)
    rec = _REC_LABEL.get(result.recommendation, "—")
    fig.suptitle(
        f"{result.design}   ·   Trust: {result.trust.upper()}   ·   {rec}",
        color=color, fontweight="bold", fontsize=12,
    )


def _plot_did(result, art):
    plt = _import_pyplot()
    color = _trust_color(result)
    fig, (ax_traj, ax_perm, ax_eff) = plt.subplots(1, 3, figsize=(13, 4.0))

    # --- Panel 1: trajectories (the counterfactual made explicit) --------- #
    ax_traj.plot(art["control_times"], art["control_means"], "-o", ms=3,
                 color="#57606a", label="control")
    ax_traj.plot(art["treated_times"], art["treated_means"], "-o", ms=3,
                 color=color, label="treated")
    iv = art.get("intervention_time")
    if iv is not None:
        ax_traj.axvline(iv, color="black", ls="--", lw=1)
        xmax = max(float(art["treated_times"].max()), float(art["control_times"].max()))
        ax_traj.axvspan(iv, xmax, color="black", alpha=0.04)
    pt = art.get("pre_trend", {})
    if pt.get("testable"):
        ok = pt.get("passed_at_alpha")
        tag_color = _TRUST_COLOR["strong"] if ok else _TRUST_COLOR["unreliable"]
        verb = "hold" if ok else "diverge"
        ax_traj.text(0.03, 0.97,
                     f"pre-trends {verb} (p={pt.get('p_value', float('nan')):.2f})",
                     transform=ax_traj.transAxes, va="top", ha="left", fontsize=9,
                     color=tag_color, fontweight="bold")
    ax_traj.set_title("Trajectories", fontsize=10)
    ax_traj.set_xlabel("time")
    ax_traj.set_ylabel("outcome")
    ax_traj.legend(fontsize=8, loc="lower right")

    # --- Panel 2: placebo / permutation null ------------------------------ #
    null = art.get("permutation_null")
    if null is not None and len(null) > 0:
        ax_perm.hist(null, bins=30, color="#57606a", alpha=0.55)
        ax_perm.axvline(art["effect"], color=color, lw=2,
                        label=f"observed ({art['effect']:.2g})")
        pp = (result.robustness or {}).get("placebo_p")
        title = "Placebo test" + (f" (p={pp:.3f})" if pp is not None and pp == pp else "")
        ax_perm.set_title(title, fontsize=10)
        ax_perm.set_xlabel("placebo effect")
        ax_perm.set_ylabel("count")
        ax_perm.legend(fontsize=8)
    else:  # pragma: no cover - only when too few units to permute
        ax_perm.text(0.5, 0.5, "placebo test n/a\n(too few units)", ha="center",
                     va="center", transform=ax_perm.transAxes, color="#57606a")
        ax_perm.set_title("Placebo test", fontsize=10)

    # --- Panel 3: effect + CI vs zero and threshold ----------------------- #
    lo, hi = art["ci"]
    eff = art["effect"]
    ax_eff.errorbar([eff], [0], xerr=[[eff - lo], [hi - eff]], fmt="o",
                    color=color, capsize=5, lw=2, ms=8)
    ax_eff.axvline(0, color="grey", ls="--", lw=1)
    me = art.get("min_effect") or 0.0
    if me > 0:
        ax_eff.axvspan(-me, me, color="grey", alpha=0.12)
        ax_eff.text(0.5, 0.85, f"threshold ±{me:g}", transform=ax_eff.transAxes,
                    ha="center", fontsize=8, color="#57606a")
    ax_eff.set_yticks([])
    ax_eff.set_title(f"Effect: {eff:.3g}  ({lo:.3g}, {hi:.3g})", fontsize=10)
    ax_eff.set_xlabel("effect")

    _suptitle(fig, result)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_its(result, art):
    plt = _import_pyplot()
    color = _trust_color(result)
    fig, (ax_ts, ax_perm, ax_eff) = plt.subplots(1, 3, figsize=(13, 4.0))

    # --- Panel 1: series, segmented fit, extrapolated counterfactual ------ #
    t = art["times"]
    iv = art.get("intervention_time")
    ax_ts.plot(t, art["y"], "o", ms=3, color="#57606a", alpha=0.6, label="observed")
    ax_ts.plot(t, art["fitted"], "-", color=color, lw=2, label="segmented fit")
    if iv is not None:
        post = t >= iv
        ax_ts.plot(t[post], art["counterfactual"][post], "--", color="#8250df", lw=1.5,
                   label="counterfactual")
        ax_ts.axvline(iv, color="black", ls="--", lw=1)
    pt = art.get("pre_trend", {})
    if pt.get("testable"):
        ok = pt.get("passed")
        tag = _TRUST_COLOR["strong"] if ok else _TRUST_COLOR["unreliable"]
        verb = "linear" if ok else "curved"
        ax_ts.text(0.03, 0.97, f"pre-trend {verb} (p={pt.get('p_value', float('nan')):.2f})",
                   transform=ax_ts.transAxes, va="top", ha="left", fontsize=9,
                   color=tag, fontweight="bold")
    ax_ts.set_title("Series & counterfactual", fontsize=10)
    ax_ts.set_xlabel("time")
    ax_ts.set_ylabel("outcome")
    ax_ts.legend(fontsize=8, loc="best")

    # --- Panel 2: placebo-in-time ----------------------------------------- #
    pe = art.get("placebo_effects")
    if pe is not None and len(pe) > 0:
        ax_perm.hist(pe, bins=max(6, len(pe) // 2), color="#57606a", alpha=0.55)
        ax_perm.axvline(art["effect"], color=color, lw=2,
                        label=f"observed ({art['effect']:.2g})")
        pp = (result.robustness or {}).get("placebo_p")
        title = "Placebo-in-time" + (f" (p={pp:.3f})" if pp is not None and pp == pp else "")
        ax_perm.set_title(title, fontsize=10)
        ax_perm.set_xlabel("placebo level shift")
        ax_perm.set_ylabel("count")
        ax_perm.legend(fontsize=8)
    else:  # pragma: no cover - only when the pre-period is too short to split
        ax_perm.text(0.5, 0.5, "placebo-in-time n/a\n(short pre-period)", ha="center",
                     va="center", transform=ax_perm.transAxes, color="#57606a")
        ax_perm.set_title("Placebo-in-time", fontsize=10)

    # --- Panel 3: effect + CI --------------------------------------------- #
    lo, hi = art["ci"]
    eff = art["effect"]
    ax_eff.errorbar([eff], [0], xerr=[[eff - lo], [hi - eff]], fmt="o",
                    color=color, capsize=5, lw=2, ms=8)
    ax_eff.axvline(0, color="grey", ls="--", lw=1)
    me = art.get("min_effect") or 0.0
    if me > 0:
        ax_eff.axvspan(-me, me, color="grey", alpha=0.12)
        ax_eff.text(0.5, 0.85, f"threshold ±{me:g}", transform=ax_eff.transAxes,
                    ha="center", fontsize=8, color="#57606a")
    ax_eff.set_yticks([])
    ax_eff.set_title(f"Level shift: {eff:.3g}  ({lo:.3g}, {hi:.3g})", fontsize=10)
    ax_eff.set_xlabel("effect")

    _suptitle(fig, result)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_sc(result, art):
    plt = _import_pyplot()
    color = _trust_color(result)
    fig, (ax_lvl, ax_gap, ax_eff) = plt.subplots(1, 3, figsize=(13, 4.0))
    t = art["times"]
    iv = art.get("intervention_time")

    # --- Panel 1: treated vs synthetic counterfactual --------------------- #
    ax_lvl.plot(t, art["treated"], "-o", ms=3, color=color, label="treated")
    ax_lvl.plot(t, art["synthetic"], "--", color="#8250df", lw=1.8, label="synthetic")
    if iv is not None:
        ax_lvl.axvline(iv, color="black", ls="--", lw=1)
    pf = art.get("pre_fit", {})
    tag = _TRUST_COLOR["strong"] if pf.get("passed") else _TRUST_COLOR["unreliable"]
    ax_lvl.text(0.03, 0.97, f"pre-fit {pf.get('fit_ratio', float('nan')):.2f}x donor",
                transform=ax_lvl.transAxes, va="top", ha="left", fontsize=9,
                color=tag, fontweight="bold")
    ax_lvl.set_title("Treated vs synthetic", fontsize=10)
    ax_lvl.set_xlabel("time"); ax_lvl.set_ylabel("outcome")
    ax_lvl.legend(fontsize=8, loc="best")

    # --- Panel 2: gap spaghetti (placebo permutation, Abadie-style) ------- #
    for g in art.get("placebo_gaps", []):
        ax_gap.plot(t, g, "-", color="#c9d1d9", lw=0.8, alpha=0.7)
    ax_gap.plot(t, art["gap"], "-", color=color, lw=2, label="treated gap")
    ax_gap.axhline(0, color="grey", ls="--", lw=1)
    if iv is not None:
        ax_gap.axvline(iv, color="black", ls="--", lw=1)
    pp = (result.robustness or {}).get("placebo_p")
    title = "Gap vs placebos" + (f" (p={pp:.3f})" if pp is not None and pp == pp else "")
    ax_gap.set_title(title, fontsize=10)
    ax_gap.set_xlabel("time"); ax_gap.set_ylabel("treated − synthetic")
    ax_gap.legend(fontsize=8, loc="best")

    # --- Panel 3: effect + placebo band ----------------------------------- #
    lo, hi = art["ci"]
    eff = art["effect"]
    ax_eff.errorbar([eff], [0], xerr=[[eff - lo], [hi - eff]], fmt="o",
                    color=color, capsize=5, lw=2, ms=8)
    ax_eff.axvline(0, color="grey", ls="--", lw=1)
    me = art.get("min_effect") or 0.0
    if me > 0:
        ax_eff.axvspan(-me, me, color="grey", alpha=0.12)
    ax_eff.set_yticks([])
    ax_eff.set_title(f"Effect: {eff:.3g}  (placebo band {lo:.3g}, {hi:.3g})", fontsize=10)
    ax_eff.set_xlabel("effect")

    _suptitle(fig, result)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_honest_did(hr):
    """Event study + relative-magnitudes sensitivity curve (HonestDiD)."""
    plt = _import_pyplot()
    fig, (ax_es, ax_sens) = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- Panel 1: event study --------------------------------------------- #
    rel, coef, se = hr.rel_periods, hr.coefs, hr.ses
    z = 1.959963984540054
    ax_es.errorbar(rel, coef, yerr=z * se, fmt="o", color="#1f6feb", capsize=3, ms=4)
    ax_es.axhline(0, color="grey", ls="--", lw=1)
    ax_es.axvline(-0.5, color="black", ls="--", lw=1)  # pre/post boundary
    ax_es.set_title("Event study (coef by relative period)", fontsize=10)
    ax_es.set_xlabel("period relative to treatment")
    ax_es.set_ylabel("effect")

    # --- Panel 2: sensitivity curve --------------------------------------- #
    m, lo, hi = hr.grid_M, hr.grid_lo, hr.grid_hi
    if m.size:
        ax_sens.fill_between(m, lo, hi, color="#1f6feb", alpha=0.15,
                             label="robust CI under Δ^RM(M̄)")
        ax_sens.plot(m, lo, color="#1f6feb", lw=1.5)
        ax_sens.plot(m, hi, color="#1f6feb", lw=1.5)
    ax_sens.axhline(0, color="grey", ls="--", lw=1)
    bd = hr.breakdown_M
    if np.isfinite(bd) and bd > 0 and m.size and bd <= m.max():
        ax_sens.axvline(bd, color="#cf222e", lw=2, label=f"breakdown M̄={bd:.1f}")
    ax_sens.axvline(1.0, color="#57606a", ls=":", lw=1, label="M̄=1 (= pre-trend size)")
    ax_sens.set_title("Sensitivity to post-period violations", fontsize=10)
    ax_sens.set_xlabel("M̄  (violation relative to largest pre-trend)")
    ax_sens.set_ylabel("effect")
    ax_sens.legend(fontsize=8, loc="best")

    robust = np.isfinite(bd) and bd >= 1
    color = _TRUST_COLOR["strong"] if robust else _TRUST_COLOR["moderate"]
    fig.suptitle(
        f"HonestDiD   ·   breakdown M̄ = {bd:.1f}" if np.isfinite(bd) else "HonestDiD",
        color=color, fontweight="bold", fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_staggered(result, art):
    plt = _import_pyplot()
    color = _trust_color(result)
    fig, (ax_es, ax_eff) = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- Panel 1: event study (bias-free ATT by relative time) ------------ #
    e = art["event_times"]
    att = art["event_atts"]
    se = art["event_ses"]
    pre = e < 0
    z = 1.959963984540054
    yerr = np.where(np.isfinite(se), z * se, 0.0)
    ax_es.errorbar(e[pre], att[pre], yerr=yerr[pre], fmt="o", color="#57606a",
                   capsize=3, ms=4, label="pre (placebo)")
    ax_es.errorbar(e[~pre], att[~pre], yerr=yerr[~pre], fmt="o", color=color,
                   capsize=3, ms=4, label="post (effect)")
    ax_es.axhline(0, color="grey", ls="--", lw=1)
    ax_es.axvline(-0.5, color="black", ls="--", lw=1)
    ax_es.set_title("Event study (clean ATT by relative time)", fontsize=10)
    ax_es.set_xlabel("period relative to adoption")
    ax_es.set_ylabel("ATT")
    ax_es.legend(fontsize=8, loc="best")

    # --- Panel 2: overall ATT + bootstrap CI ------------------------------ #
    lo, hi = art["ci"]
    eff = art["effect"]
    ax_eff.errorbar([eff], [0], xerr=[[eff - lo], [hi - eff]], fmt="o",
                    color=color, capsize=5, lw=2, ms=8)
    ax_eff.axvline(0, color="grey", ls="--", lw=1)
    me = art.get("min_effect") or 0.0
    if me > 0:
        ax_eff.axvspan(-me, me, color="grey", alpha=0.12)
    ax_eff.set_yticks([])
    ax_eff.set_title(f"Overall ATT: {eff:.3g}  (bootstrap {lo:.3g}, {hi:.3g})", fontsize=10)
    ax_eff.set_xlabel("effect")

    _suptitle(fig, result)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_decision(bd):
    """Effect distribution vs the breakeven, with the loss zone shaded."""
    plt = _import_pyplot()
    from statistics import NormalDist

    ship = bd.decision == "ship"
    color = _TRUST_COLOR["strong"] if ship else (
        _TRUST_COLOR["unreliable"] if bd.decision == "kill" else _TRUST_COLOR["moderate"]
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    mu, se, be = bd.effect, bd.se, bd.breakeven_effect
    if not (se and se > 0):
        se = max(abs(mu) * 0.1, 1e-6)
    xs = np.linspace(mu - 4 * se, mu + 4 * se, 400)
    nd = NormalDist(mu, se)
    ys = np.array([nd.pdf(x) for x in xs])
    ax.plot(xs, ys, color=color, lw=2)
    # loss zone: below breakeven
    below = xs < be
    ax.fill_between(xs[below], ys[below], color="#cf222e", alpha=0.18, label="loss (below breakeven)")
    ax.fill_between(xs[~below], ys[~below], color=color, alpha=0.15, label="net-positive")
    ax.axvline(be, color="black", ls="--", lw=1.5, label=f"breakeven {be:+.2g}")
    ax.axvline(mu, color=color, lw=1)
    ax.set_yticks([])
    ax.set_xlabel("effect")
    ax.set_title(
        f"P(net-positive) = {bd.p_net_positive:.0%}   ·   "
        f"E[value] = {bd.cost.currency}{bd.expected_value:,.0f}",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(
        f"Business decision: {bd.decision.replace('_', ' ').upper()}",
        color=color, fontweight="bold", fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_effect_only(result):
    """Fallback: an effect + CI point when no design-specific payload exists."""
    plt = _import_pyplot()
    color = _trust_color(result)
    fig, ax = plt.subplots(figsize=(6, 1.8))
    lo, hi = result.ci
    ax.errorbar([result.effect], [0],
                xerr=[[result.effect - lo], [hi - result.effect]],
                fmt="o", color=color, capsize=5, lw=2)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_yticks([])
    ax.set_xlabel("effect")
    _suptitle(fig, result)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    return fig
