"""Synthetic control — a counterfactual built from a weighted donor pool.

The method for **one treated unit** observed alongside many untreated donors
over time. We choose non-negative weights that sum to one so the weighted donor
average tracks the treated unit's *pre-intervention* path; that same weighted
average in the post period is the counterfactual, and the gap is the effect.

There is no analytic standard error, so inference is **placebo (permutation)**:
re-run the method treating each donor as if it were the treated unit and see how
extreme the real treated unit's post/pre fit-deterioration is against that null
(Abadie's placebo test). ``p_value`` is that permutation p; the interval is a
placebo-calibrated band, not a sampling CI, and is labelled as such.

The identifying assumption — and the **blocking** check — is that the donor pool
can actually reconstruct the treated unit's pre-period. If the treated unit's
pre-fit is an outlier relative to the donors' own pre-fit, no convex combination
spans it, the counterfactual is not credible, and the verdict refuses it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..result import AssumptionCheck, ExperimentResult

_PREFIT_BLOCK_RATIO = 1.5    # treated pre-RMSPE vs median donor pre-RMSPE → block
_MIN_DONORS = 5
_SIMPLEX_ITERS = 1500        # projected-gradient steps; the effect is converged well before this


def synthetic_control(
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    time: str,
    unit: str,
    post: Optional[str] = None,
    min_effect: float = 0.0,
    ci_level: float = 0.95,
) -> ExperimentResult:
    """Estimate a synthetic-control effect and return a verdict."""
    if time is None or unit is None:
        raise ValueError("synthetic control requires both `time` and `unit`")

    df = data.copy()
    df["_y"] = pd.to_numeric(df[outcome], errors="coerce")
    df["_treat"] = _as_int(df[treatment])
    df = df.dropna(subset=["_y"])

    treated_units = df.loc[df["_treat"] == 1, unit].unique()
    if len(treated_units) != 1:
        raise ValueError(
            f"synthetic control expects exactly one treated unit, found {len(treated_units)}"
        )
    treated_id = treated_units[0]

    # intervention time
    if post is not None:
        post_times = pd.to_numeric(df.loc[_as_int(df[post]) == 1, time], errors="coerce")
    else:
        post_times = pd.to_numeric(df.loc[df["_treat"] == 1, time], errors="coerce")
    if post_times.empty:
        raise ValueError("no post-intervention periods found")
    t0 = float(post_times.min())

    # wide panel: rows = time, columns = unit
    wide = df.pivot_table(index=time, columns=unit, values="_y", aggfunc="mean").sort_index()
    if wide.isna().any().any():
        raise ValueError("synthetic control needs a balanced panel (every unit at every time)")
    times = pd.to_numeric(wide.index.to_series(), errors="coerce").to_numpy()
    pre = times < t0
    if pre.sum() < 3:
        raise ValueError("need at least 3 pre-intervention periods")

    treated = wide[treated_id].to_numpy(dtype=float)
    donor_cols = [c for c in wide.columns if c != treated_id]
    donors = wide[donor_cols].to_numpy(dtype=float)  # T x n_donors
    n_donors = donors.shape[1]

    # --- fit the synthetic control --------------------------------------- #
    w = _simplex_lstsq(donors[pre], treated[pre])
    synth = donors @ w
    gap = treated - synth
    effect = float(gap[~pre].mean())
    treated_pre_rmspe = _rmspe(gap[pre])
    treated_ratio = _rmspe(gap[~pre]) / (treated_pre_rmspe + 1e-12)

    # --- placebo-in-space: each donor as if it were treated -------------- #
    placebo_atts, placebo_pre_rmspe, placebo_ratios, placebo_gaps = [], [], [], []
    for j in range(n_donors):
        others = np.delete(donors, j, axis=1)
        wj = _simplex_lstsq(others[pre], donors[pre, j])
        gj = donors[:, j] - others @ wj
        placebo_atts.append(float(gj[~pre].mean()))
        pr = _rmspe(gj[pre])
        placebo_pre_rmspe.append(pr)
        placebo_ratios.append(_rmspe(gj[~pre]) / (pr + 1e-12))
        placebo_gaps.append(gj)
    placebo_atts = np.asarray(placebo_atts)
    placebo_ratios = np.asarray(placebo_ratios)
    placebo_pre_rmspe = np.asarray(placebo_pre_rmspe)
    median_donor_pre = float(np.median(placebo_pre_rmspe))

    # permutation p from the RMSPE-ratio ranking (fit-quality aware)
    p_value = (int(np.sum(placebo_ratios >= treated_ratio)) + 1) / (n_donors + 1)

    # placebo-calibrated band for the effect (well-fitting placebos only)
    keep = placebo_pre_rmspe <= 2.0 * treated_pre_rmspe
    band_source = placebo_atts[keep] if keep.sum() >= 3 else placebo_atts
    half_width = float(np.quantile(np.abs(band_source), ci_level)) if band_source.size else 0.0
    ci = (effect - half_width, effect + half_width)

    # --- assumption checks ------------------------------------------------ #
    checks: list[AssumptionCheck] = []
    caveats: list[str] = []

    fit_ratio = treated_pre_rmspe / (median_donor_pre + 1e-12)
    checks.append(
        AssumptionCheck(
            name="pre_fit_quality",
            passed=fit_ratio <= _PREFIT_BLOCK_RATIO,
            severity="block",  # can the donor pool even reconstruct the treated unit?
            detail=(
                f"pre-period fit is {fit_ratio:.1f}x worse than a typical donor's — "
                "the donor pool cannot reconstruct the treated unit; the "
                "counterfactual is not credible"
                if fit_ratio > _PREFIT_BLOCK_RATIO
                else f"good pre-period fit ({fit_ratio:.2f}x the typical donor's)"
            ),
        )
    )

    checks.append(
        AssumptionCheck(
            name="donor_pool_size",
            passed=n_donors >= _MIN_DONORS,
            severity="warn",
            detail=(
                f"{n_donors} donor unit(s) — placebo inference is coarse"
                if n_donors < _MIN_DONORS
                else f"{n_donors} donor units available"
            ),
        )
    )

    n_pre = int(pre.sum())
    checks.append(
        AssumptionCheck(
            name="pre_period_overfit",
            passed=n_donors < n_pre,
            severity="warn",
            detail=(
                f"{n_donors} donors vs {n_pre} pre-periods — weights may overfit; "
                "treat a near-perfect fit with suspicion"
                if n_donors >= n_pre
                else f"{n_pre} pre-periods for {n_donors} donors — room to fit honestly"
            ),
        )
    )
    if n_donors >= n_pre:
        caveats.append(
            "Donor pool is large relative to the pre-period; a perfect pre-fit "
            "can be spurious — lean on the placebo test."
        )

    robustness = {
        "overturn_multiplier": (abs(effect) / half_width) if half_width > 0 else None,
        "placebo_p": p_value,
        "note": "placebo-in-space permutation (no analytic SE for synthetic control)",
    }

    artifacts = {
        "kind": "synthetic_control",
        "times": times,
        "treated": treated,
        "synthetic": synth,
        "gap": gap,
        "placebo_gaps": np.asarray(placebo_gaps),
        "intervention_time": t0,
        "effect": effect,
        "ci": ci,
        "min_effect": min_effect,
        "weights": w,
        "pre_fit": {"fit_ratio": fit_ratio, "passed": fit_ratio <= _PREFIT_BLOCK_RATIO},
    }

    return ExperimentResult.build(
        effect=effect,
        ci=ci,
        ci_level=ci_level,
        p_value=p_value,
        design="synthetic-control",
        method="synthetic_control_simplex",
        n_used=int(df.shape[0]),
        assumptions=checks,
        caveats=caveats,
        robustness=robustness,
        artifacts=artifacts,
        min_effect=min_effect,
    )


# ---------------------------------------------------------------------------- #
# simplex-constrained least squares (no scipy): projected gradient descent
# ---------------------------------------------------------------------------- #
def _simplex_lstsq(A: np.ndarray, b: np.ndarray, iters: int = _SIMPLEX_ITERS) -> np.ndarray:
    """min ||A w - b||^2 s.t. w >= 0, sum(w) = 1, via projected gradient."""
    n = A.shape[1]
    w = np.full(n, 1.0 / n)
    AtA = A.T @ A
    Atb = A.T @ b
    lr = 1.0 / (float(np.linalg.eigvalsh(AtA).max()) + 1e-9)
    for _ in range(iters):
        w = _project_simplex(w - lr * (AtA @ w - Atb))
    return w


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex (Duchi et al. 2008)."""
    n = len(v)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho_idx = np.nonzero(u * np.arange(1, n + 1) > (css - 1.0))[0]
    rho = rho_idx[-1] if rho_idx.size else 0
    theta = (css[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def _rmspe(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _as_int(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
