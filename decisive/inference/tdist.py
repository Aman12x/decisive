"""Student-t distribution helpers — no scipy dependency.

Shared by the methods that form cluster-/HAC-robust intervals (DiD, ITS). The
t CDF is built from the regularized incomplete beta function via a continued
fraction (Lentz's method); the quantile is a bisection on that CDF. Accurate to
tabulated values (t_.975 at dof 6/10/30/100 match to <0.002).
"""

from __future__ import annotations


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (Lentz's method)."""
    from math import isfinite

    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-12 or not isfinite(h):
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    from math import exp, lgamma, log

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = lgamma(a + b) - lgamma(a) - lgamma(b)
    bt = exp(lbeta + a * log(x) + b * log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, dof: float) -> float:
    """CDF of Student-t with ``dof`` degrees of freedom."""
    x = dof / (dof + t * t)
    ib = 0.5 * betai(dof / 2.0, 0.5, x)
    return 1.0 - ib if t > 0 else ib


def t_two_sided_p(t_stat: float, dof: float) -> float:
    """Two-sided p-value from Student-t: I_x(dof/2, 1/2), x = dof/(dof+t^2)."""
    t = abs(t_stat)
    x = dof / (dof + t * t)
    return float(min(max(betai(dof / 2.0, 0.5, x), 0.0), 1.0))


def t_ppf(p: float, dof: float) -> float:
    """Inverse CDF (quantile) of Student-t via bisection on the CDF."""
    if dof >= 1e6:
        from statistics import NormalDist

        return NormalDist().inv_cdf(p)
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
