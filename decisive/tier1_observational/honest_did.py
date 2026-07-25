"""HonestDiD — sensitivity to parallel-trends violations (ROADMAP M3).

Parallel trends is untestable in the post period; a pre-trends test that passes
only tells you the *pre* period looks parallel. Following Rambachan & Roth
(2023, "A More Credible Approach to Parallel Trends"), this module reframes the
question from a binary pass/fail into a **breakdown value**:

    How many times larger than the largest pre-period violation would the
    post-period parallel-trends violation have to be to overturn the result?

That number, ``breakdown_M``, is a single quantity a non-statistician can reason
about. ``M >= 1`` means the effect survives a post-period violation as large as
anything seen in the pre-period; ``M < 1`` means even a *smaller* violation would
erase it — fragile.

We implement the **relative-magnitudes** restriction with a conservative
"identified set + sampling error" bound, computed from a cluster-robust event
study. This is faithful to the Rambachan-Roth idea and interpretable, but is not
their optimal fixed-length confidence interval — it is deliberately conservative,
which is the right direction for a trust layer. Labeled as such everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..inference.tdist import t_ppf


@dataclass
class HonestDiDResult:
    """Event study + relative-magnitudes sensitivity for a DiD design."""

    rel_periods: np.ndarray
    coefs: np.ndarray
    ses: np.ndarray
    post_effect: float
    post_se: float
    max_pre_violation: float
    breakdown_M: float          # M̄ at which the robust CI first includes zero
    ci_level: float
    grid_M: np.ndarray = field(default_factory=lambda: np.empty(0))
    grid_lo: np.ndarray = field(default_factory=lambda: np.empty(0))
    grid_hi: np.ndarray = field(default_factory=lambda: np.empty(0))

    def summary(self) -> str:
        m = self.breakdown_M
        if not np.isfinite(m):
            line = (
                "HonestDiD: no pre-period violation to scale against — the "
                "relative-magnitudes sensitivity is undefined (effectively robust)."
            )
        elif m <= 0:
            line = (
                "HonestDiD: the effect does not survive its own sampling error; "
                "any parallel-trends violation overturns it (breakdown M ≈ 0)."
            )
        else:
            robust = "robust" if m >= 1 else "fragile"
            line = (
                f"HonestDiD ({robust}): the effect survives a post-period "
                f"parallel-trends violation up to ~{m:.1f}× the largest pre-period "
                "violation before its CI includes zero."
            )
        return (
            f"Event-study post effect: {self.post_effect:+.3g} "
            f"(largest pre-trend violation: {self.max_pre_violation:.3g})\n{line}"
        )

    def plot(self):  # pragma: no cover - thin delegation
        from .. import plotting

        return plotting.plot_honest_did(self)


def honest_did_sensitivity(
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    time: str,
    unit: str,
    post: str | None = None,
    ci_level: float = 0.95,
    grid_points: int = 40,
) -> HonestDiDResult:
    """Run the event study and the relative-magnitudes sensitivity.

    Requires common treatment timing (one intervention period) and at least two
    pre- and two post-treatment relative periods.
    """
    df = data.copy()
    df["_y"] = pd.to_numeric(df[outcome], errors="coerce")
    df["_t"] = pd.to_numeric(df[time], errors="coerce")
    df["_ever"] = _ever_treated(df, unit=unit, treatment=treatment)
    df = df.dropna(subset=["_y", "_t"])

    t0 = _intervention_time(df, treatment=treatment, post=post)
    df["_rel"] = df["_t"] - t0

    rels, coefs, ses, cov, n_clusters = _event_study(df, unit=unit)
    pre = rels < 0
    postm = rels >= 0
    if pre.sum() < 2 or postm.sum() < 1:
        raise ValueError("HonestDiD needs at least two pre- and one post-period")

    # post effect = average of post-period event coefficients; SE from the
    # cluster-robust covariance of that average.
    a = np.zeros(len(rels))
    a[postm] = 1.0 / postm.sum()
    post_effect = float(a @ coefs)
    post_se = float(np.sqrt(max(a @ cov @ a, 0.0)))

    # largest pre-period violation (deviation from the base period, |coef|)
    max_pre = float(np.max(np.abs(coefs[pre]))) if pre.any() else 0.0

    crit = t_ppf(0.5 + ci_level / 2.0, max(n_clusters - 1, 1))
    near_edge = abs(post_effect) - crit * post_se  # distance from 0 to near CI edge
    if max_pre <= 1e-12:
        breakdown = float("inf")
    elif near_edge <= 0:
        breakdown = 0.0
    else:
        breakdown = near_edge / max_pre

    # sensitivity curve: robust CI bounds as M̄ grows
    top = 3.0 if not np.isfinite(breakdown) else max(2.0 * breakdown, 2.0)
    grid = np.linspace(0.0, top, grid_points)
    lo = post_effect - grid * max_pre - crit * post_se
    hi = post_effect + grid * max_pre + crit * post_se
    if post_effect < 0:
        lo, hi = -hi, -lo  # keep "near edge" semantics symmetric for kill-side effects

    return HonestDiDResult(
        rel_periods=rels, coefs=coefs, ses=ses,
        post_effect=post_effect, post_se=post_se,
        max_pre_violation=max_pre, breakdown_M=breakdown, ci_level=ci_level,
        grid_M=grid, grid_lo=lo, grid_hi=hi,
    )


def breakdown_only(
    data: pd.DataFrame, *, treatment: str, outcome: str, time: str, unit: str,
    post: str | None = None, ci_level: float = 0.95,
) -> float | None:
    """Just the breakdown M̄ (for embedding in a DiD robustness report).

    Returns ``None`` when the design can't support an event study (e.g. not
    enough pre/post periods, or irregular timing) rather than raising.
    """
    try:
        return honest_did_sensitivity(
            data, treatment=treatment, outcome=outcome, time=time, unit=unit,
            post=post, ci_level=ci_level, grid_points=2,
        ).breakdown_M
    except Exception:
        return None


# ---------------------------------------------------------------------------- #
# event study estimation with cluster-robust covariance
# ---------------------------------------------------------------------------- #
def _event_study(df: pd.DataFrame, *, unit: str):
    """OLS event study: unit FE + time FE + treated×relative-period dummies.

    The base period (rel == -1) is omitted, so its coefficient is the reference.
    Returns ``(rel_periods, coefs, ses, cov, n_clusters)`` where ``cov`` is the
    cluster-robust covariance of the event coefficients (clustered by unit).
    """
    units = list(pd.unique(df[unit]))
    periods = list(pd.unique(df["_t"]))
    rels = sorted(r for r in pd.unique(df["_rel"]) if r != -1)
    n = len(df)

    cols = [np.ones(n)]
    for u in units[1:]:
        cols.append((df[unit] == u).to_numpy(float))
    for p in periods[1:]:
        cols.append((df["_t"] == p).to_numpy(float))
    event_start = len(cols)
    for r in rels:
        cols.append(((df["_ever"] == 1) & (df["_rel"] == r)).to_numpy(float))

    X = np.column_stack(cols)
    y = df["_y"].to_numpy(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta

    u_ids = df[unit].to_numpy()
    k = X.shape[1]
    meat = np.zeros((k, k))
    for g in np.unique(u_ids):
        Xg = X[u_ids == g]
        s = Xg.T @ resid[u_ids == g]
        meat += np.outer(s, s)
    G = len(np.unique(u_ids))
    corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    V = corr * (XtX_inv @ meat @ XtX_inv)

    eidx = list(range(event_start, k))
    coefs = beta[eidx]
    cov = V[np.ix_(eidx, eidx)]
    ses = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return np.asarray(rels, dtype=float), coefs, ses, cov, G


def _ever_treated(df: pd.DataFrame, *, unit: str, treatment: str) -> pd.Series:
    active = _as_int(df[treatment])
    return active.groupby(df[unit]).transform("max").astype(int)


def _intervention_time(df: pd.DataFrame, *, treatment: str, post: str | None) -> float:
    if post is not None:
        pt = pd.to_numeric(df.loc[_as_int(df[post]) == 1, "_t"], errors="coerce")
    else:
        pt = pd.to_numeric(df.loc[_as_int(df[treatment]) == 1, "_t"], errors="coerce")
    if pt.empty:
        raise ValueError("cannot locate the intervention time for the event study")
    return float(pt.min())


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
