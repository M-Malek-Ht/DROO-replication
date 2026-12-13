"""
fastsolver.py - the general (P2) solver of solver.py, compiled with numba.

Same maths as solver.solve_general (see that file), written as plain loops
for ONE action at a time, which numba turns into machine code: about 20-50x
faster than the numpy version. solver.py uses it automatically when numba
is installed and falls back to the numpy version otherwise; both are checked
against CVXPY in tests/test_solver.py.

For a fixed a, each AP's upload times come from a safeguarded Newton search
on log(lambda_m) (the price of time on AP m); the best a comes from a
bisection on dV/da. The two 1-D equations of the devices,
    ln(1+z) - z/(1+z) = y        (marginal rate = price of time)
    ln(1+z) / z       = q        (upload time that reaches the cap)
are solved by safeguarded Newton steps on log z.
"""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _psi(z):
    if z < 1e-3:
        return z * z * (0.5 - z * (2.0 / 3 - z * (0.75 - 0.8 * z)))
    return math.log1p(z) - z / (1.0 + z)


@njit(cache=True)
def _z_price(y):
    """z > 0 with psi(z) = y (y > 0)."""
    if y <= 0.0:
        return 0.0
    if y < 1e-8:
        return math.sqrt(2.0 * y)
    lo, hi = -40.0, 80.0
    u = math.log(math.sqrt(2.0 * y)) if y < 0.5 else y + 1.0
    for _ in range(60):
        z = math.exp(u)
        g = _psi(z) - y
        if g > 0:
            hi = u
        else:
            lo = u
        if abs(g) <= 1e-15 * y:
            return z
        d = z * z / ((1.0 + z) * (1.0 + z))         # d psi / d log z
        un = u - g / d
        if not (un > lo and un < hi):
            un = 0.5 * (lo + hi)
        if abs(un - u) < 1e-15:
            return math.exp(un)
        u = un
    return math.exp(u)


@njit(cache=True)
def _z_cap(q):
    """z > 0 with ln(1+z)/z = q (0 < q < 1)."""
    if q >= 1.0:
        return 0.0
    lo, hi = -40.0, 80.0
    if q > 0.9:
        u = math.log(2.0 * (1.0 - q))
    else:
        u = math.log(max(math.log(1.0 / q) / q, 1e-3))
    for _ in range(80):
        z = math.exp(u)
        g = math.log1p(z) / z - q                    # decreasing in z
        if g > 0:
            lo = u
        else:
            hi = u
        if abs(g) <= 1e-15 * q:
            return z
        d = -_psi(z) / z                             # d g / d log z
        un = u - g / d
        if not (un > lo and un < hi):
            un = 0.5 * (lo + hi)
        if abs(un - u) < 1e-15:
            return math.exp(un)
        u = un
    return math.exp(u)


@njit(cache=True)
def _water_fill(m, x, a, snr, w, eps, cap, tau, capped, lam0):
    """
    Upload times on AP m (devices with x == m) for energy time a.
    Writes tau and capped for those devices, returns lambda_m.
    """
    N = x.shape[0]
    budget = 1.0 - a
    tcap = np.empty(N)
    total_cap = 0.0
    n_on = 0
    wmin, wmax = 1e300, 0.0
    for i in range(N):
        if x[i] != m:
            continue
        n_on += 1
        sa = snr[m - 1, i] * a
        if cap[i] < eps * sa:
            tcap[i] = sa / _z_cap(cap[i] / (eps * sa))
        else:
            tcap[i] = math.inf
        total_cap += tcap[i]
        wmin = min(wmin, w[i])
        wmax = max(wmax, w[i])
    if n_on == 0:
        return 0.0
    if total_cap <= budget:                     # enough time for every cap
        for i in range(N):
            if x[i] == m:
                tau[i] = tcap[i]
                capped[i] = True
        return 0.0
    lo = math.log(eps * wmin * 1e-16)
    hi = math.log(eps * wmax * 60.0)
    u = lam0 if (lam0 > lo and lam0 < hi) else 0.5 * (lo + hi)
    F_prev = math.inf
    for _ in range(100):
        lam = math.exp(u)
        F = -budget
        dF = 0.0
        for i in range(N):
            if x[i] != m:
                continue
            sa = snr[m - 1, i] * a
            z = _z_price(lam / (eps * w[i]))
            t0 = sa / z
            if tcap[i] <= t0:
                F += tcap[i]
            else:
                F += t0
                dF -= lam * (sa / (z * z)) * (1 + z) * (1 + z) / (z * eps * w[i])
        if abs(F) <= 1e-13 * budget or hi - lo < 1e-13:
            break
        if F > 0:
            lo = u
        else:
            hi = u
        un = u - F / dF if dF < 0 else 0.5 * (lo + hi)
        if not (un > lo and un < hi) or abs(F) > 0.7 * F_prev:
            un = 0.5 * (lo + hi)
        F_prev = abs(F)
        u = un
    lam = math.exp(u)
    for i in range(N):
        if x[i] != m:
            continue
        sa = snr[m - 1, i] * a
        t0 = sa / _z_price(lam / (eps * w[i]))
        if tcap[i] <= t0:
            tau[i] = tcap[i]
            capped[i] = True
        else:
            tau[i] = t0
            capped[i] = False
    return u


@njit(cache=True)
def _all_aps(x, a, M, snr, w, eps, cap, tau, capped, lam_u, lam):
    for m in range(1, M + 1):
        u = _water_fill(m, x, a, snr, w, eps, cap, tau, capped, lam_u[m - 1])
        has = False
        for i in range(x.shape[0]):
            if x[i] == m:
                has = True
        if has and u != 0.0:
            lam_u[m - 1] = u
            lam[m - 1] = math.exp(u)
        else:
            lam[m - 1] = 0.0


@njit(cache=True)
def _dVda(x, a, M, l, snr, w, eps, cap, tau, capped, lam):
    d = 0.0
    for i in range(x.shape[0]):
        if x[i] == 0:
            if l[i] * a ** (1.0 / 3) < cap[i]:
                d += w[i] * l[i] / (3.0 * a ** (2.0 / 3))
        elif tau[i] > 0:
            s = snr[x[i] - 1, i]
            z = s * a / tau[i]
            if capped[i]:
                d += lam[x[i] - 1] * s / ((1 + z) * _psi(z))
            else:
                d += w[i] * eps * s / (1 + z)
    for m in range(M):
        d -= lam[m]
    return d


@njit(cache=True)
def solve_one(x, M, l, snr, w, eps, cap):
    """Best (Q, a) and tau, rates for one action x. cap: per device."""
    N = x.shape[0]
    tau = np.zeros(N)
    capped = np.zeros(N, dtype=np.bool_)
    lam_u = np.zeros(M)
    lam = np.zeros(M)
    lo, hi = 1e-12, 1.0 - 1e-12
    _all_aps(x, hi, M, snr, w, eps, cap, tau, capped, lam_u, lam)
    if _dVda(x, hi, M, l, snr, w, eps, cap, tau, capped, lam) >= 0:
        a = hi
    else:
        for _ in range(42):                      # a to ~2e-13
            a = 0.5 * (lo + hi)
            _all_aps(x, a, M, snr, w, eps, cap, tau, capped, lam_u, lam)
            if _dVda(x, a, M, l, snr, w, eps, cap, tau, capped, lam) > 0:
                lo = a
            else:
                hi = a
            if hi - lo < 1e-11:
                break
        a = 0.5 * (lo + hi)
    _all_aps(x, a, M, snr, w, eps, cap, tau, capped, lam_u, lam)
    rate = np.zeros(N)
    Q = 0.0
    for i in range(N):
        if x[i] == 0:
            r = l[i] * a ** (1.0 / 3)
        elif tau[i] > 0:
            s = snr[x[i] - 1, i]
            r = eps * tau[i] * math.log1p(s * a / tau[i])
        else:
            r = 0.0
        r = min(r, cap[i])
        rate[i] = r
        Q += w[i] * r
    return Q, a, tau, rate


@njit(cache=True)
def solve_many(X, M, l, snr, w, eps, caps):
    K, N = X.shape
    Q = np.zeros(K)
    A = np.zeros(K)
    TAU = np.zeros((K, N))
    R = np.zeros((K, N))
    for k in range(K):
        q, a, tau, r = solve_one(X[k], M, l, snr, w, eps, caps[k])
        Q[k] = q
        A[k] = a
        TAU[k] = tau
        R[k] = r
    return Q, A, TAU, R
