"""
solver.py - the resource allocation problem (P2) of the paper, generalised.

Given an offloading action x (one entry per device: 0 = compute locally,
m = 1..M = offload to AP m), find the energy-transfer time a and the upload
times tau that maximise the weighted sum computation rate

    Q = sum_i w_i * c_i

where c_i is the number of bits device i gets computed per second:

    local   c_i = min( l_i * a^(1/3),  cap_i )         l_i = (g_i/k)^(1/3)/phi
    offload c_i = min( eps * tau_i * ln(1 + s_i a / tau_i),  cap_i )

subject to, for every AP m:   a + sum_{i -> m} tau_i <= 1.

    g_i   = mu * sum_m P_m h_{m,i}     energy harvested per second of WPT
    s_i   = g_i * h_{m,i} / N0          uplink SNR coefficient (device i -> AP m)
    eps   = B / (v_u ln 2)
    cap_i = min( L/T,                         task size (bits per task)
                 f_max/phi        (local),    device CPU limit
                 C_m / n_m        (offload) ) equal share of AP m's server,
                                              C_m = server_hz * T / phi bits,
                                              n_m = devices offloading to m

With one AP and every cap = inf this is EXACTLY the paper's (P2), solved by
the authors' bisection() in DROO/optimization.py. Two solvers:

  fast path   (one AP, no caps): the authors' algorithm (bisection on the
              dual variable of the time constraint, closed-form a and tau via
              the Lambert W function), vectorised over many actions at once.
              Matches bisection() to ~1e-12 (tests/test_solver.py).
  general     (any number of APs, any caps): the problem is still convex for
              a fixed x. For a fixed a, every AP is a separate "water-filling"
              problem over its upload times (bisection on its time price
              lambda_m, each device's tau in closed form, clipped at the time
              it needs to reach its cap). The best a is found by bisection on
              dV/da, which by the envelope theorem is
                  sum_{local, uncapped} w l / (3 a^(2/3))
                + sum_{offload, uncapped} w eps s / (1 + s a / tau)
                - sum_m lambda_m.
              Checked against CVXPY (tests/test_solver.py).

Everything works on a whole matrix of actions (shape (K, N)) at once.
"""

import numpy as np
from scipy.special import lambertw

# number of bisection steps (the authors use [0, 1e9] down to 0.005 = 38 steps)
_A_STEPS = 34       # a in (0, 1):            precision ~6e-11
_LAMBDA_STEPS = 34  # log(lambda), 30 decades: precision ~4e-9 relative


# ---------------------------------------------------------------------------
# Small closed forms
# ---------------------------------------------------------------------------
def z_of_price(y):
    """
    Solve  ln(1+z) - z/(1+z) = y  for z > 0  (y > 0).
    This is the optimality condition of an uploading device: its marginal
    rate per unit of time equals the price of time. Closed form with the
    principal branch of Lambert W (same function as the authors' phi(), which
    returns 1/z).
    """
    y = np.asarray(y, dtype=float)
    arg = -np.exp(-(y + 1.0))
    v = -lambertw(arg, 0).real          # v = 1/(1+z) in (0, 1)
    with np.errstate(divide="ignore"):
        z = 1.0 / v - 1.0
    # very small y: series ln(1+z) - z/(1+z) ~ z^2/2
    small = y < 1e-10
    if np.any(small):
        z = np.where(small, np.sqrt(2 * np.maximum(y, 0)), z)
    return z


def z_of_cap(q):
    """
    Solve  ln(1+z)/z = q  for z > 0  (0 < q < 1).
    Used for the upload time a device needs to reach its cap: if it uploads
    for tau, it sends eps*tau*ln(1 + s a/tau) bits/s; with z = s a / tau this
    equals eps*s*a * ln(1+z)/z. Closed form with the k = -1 branch of
    Lambert W.
    """
    q = np.asarray(q, dtype=float)
    q = np.clip(q, 1e-300, 1 - 1e-15)
    u = -lambertw(-q * np.exp(-q), -1).real / q      # u = 1 + z
    z = np.maximum(u - 1.0, 1e-300)
    # Lambert W is inaccurate near its branch point (q close to 1):
    # polish with Newton steps on log z (g = ln(1+z)/z - q, dg/dlog z = -psi/z)
    for _ in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.log1p(z) / z - q
            step = g / (-_psi(z) / z)
            z = np.where(np.isfinite(step), z * np.exp(-np.clip(step, -5, 5)), z)
    return z


# ---------------------------------------------------------------------------
# Inputs for one frame
# ---------------------------------------------------------------------------
def frame_coefficients(p, h, weights):
    """
    p        SystemParams
    h        channel gains, shape (M, N): h[m, i] = gain between AP m and WD i
    weights  shape (N,)
    Returns a dict with the per-device constants used by the solvers.
    """
    h = np.atleast_2d(np.asarray(h, dtype=float))
    M, N = h.shape
    P = np.full(M, p.P / M if p.split_power else p.P)
    g = p.mu * (P[:, None] * h).sum(axis=0)           # (N,) energy per s of WPT
    return {
        "M": M, "N": N, "h": h, "w": np.asarray(weights, dtype=float),
        "g": g,
        "l": (g / p.k) ** (1.0 / 3) / p.phi,          # local rate per a^(1/3)
        "snr": g[None, :] * h / p.N0,                 # (M, N): s for each AP
        "eps": p.epsilon,
        "task_cap": p.task_bits / p.T,                # bits/s
        "fmax_cap": p.device_fmax / p.phi,            # bits/s
        "server_cap": p.server_hz / p.phi,            # bits/s per AP
    }


def caps_for(coef, X):
    """Per-(action, device) cap on the computed bits/s, shape (K, N)."""
    K, N = X.shape
    cap = np.full((K, N), coef["task_cap"], dtype=float)
    local = X == 0
    cap = np.where(local, np.minimum(cap, coef["fmax_cap"]), cap)
    if np.isfinite(coef["server_cap"]):
        for m in range(1, coef["M"] + 1):
            on_m = X == m
            n_m = on_m.sum(axis=1, keepdims=True)
            share = coef["server_cap"] / np.maximum(n_m, 1)
            cap = np.where(on_m, np.minimum(cap, share), cap)
    return cap


def needs_general(coef):
    return (coef["M"] > 1 or np.isfinite(coef["task_cap"])
            or np.isfinite(coef["fmax_cap"]) or np.isfinite(coef["server_cap"]))


# ---------------------------------------------------------------------------
# Fast path: the authors' algorithm, vectorised (one AP, no caps)
# ---------------------------------------------------------------------------
def solve_fast(coef, X):
    """Exactly the authors' bisection(), for many actions at once."""
    X = np.atleast_2d(X)
    off = X == 1
    loc = ~off
    w, eps = coef["w"], coef["eps"]
    s = coef["snr"][0]                                   # (N,)
    A_loc = (loc * (w * coef["l"])).sum(axis=1)          # (K,)

    def phi(v):        # authors' phi = 1/z
        return 1.0 / z_of_price(v[:, None] / w[None, :] / eps)

    def p1(ph):        # optimal a for a given dual v
        return 1.0 / (1 + (off * s[None, :] * ph).sum(axis=1))

    def Qd(v):
        ph = phi(v)
        s1 = A_loc * p1(ph) ** (-2.0 / 3) / 3
        s2 = (off * w[None, :] * s[None, :] / (1 + 1.0 / ph)).sum(axis=1)
        return s1 + s2 * eps - v

    K = X.shape[0]
    UB = np.full(K, 999999999.0)
    LB = np.zeros(K)
    v = np.zeros(K)
    while UB[0] - LB[0] > 0.005:          # authors' stopping rule (38 steps)
        v = (UB + LB) / 2
        pos = Qd(v) > 0
        LB = np.where(pos, v, LB)
        UB = np.where(pos, UB, v)
    ph = phi(v)
    a = p1(ph)
    tau = np.where(off, s[None, :] * a[:, None] * ph, 0.0)
    rates = _rates(coef, X, a, tau, np.full(X.shape, np.inf))
    return {"Q": (w[None, :] * rates).sum(axis=1), "a": a, "tau": tau,
            "rate": rates}


def _rates(coef, X, a, tau, cap):
    """Computed bits/s of every device, given a and tau (shape (K, N))."""
    l, eps = coef["l"], coef["eps"]
    M = coef["M"]
    loc = X == 0
    r = np.where(loc, l[None, :] * a[:, None] ** (1.0 / 3), 0.0)
    for m in range(1, M + 1):
        on = X == m
        s = coef["snr"][m - 1][None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ro = eps * tau * np.log1p(s * a[:, None] / tau)
        r = np.where(on & (tau > 0), np.nan_to_num(ro), r)
    return np.minimum(r, cap)


# ---------------------------------------------------------------------------
# General solver (several APs, caps)
# ---------------------------------------------------------------------------
def _psi(z):
    """ln(1+z) - z/(1+z), accurate also for tiny z (series)."""
    with np.errstate(invalid="ignore"):
        series = z * z * (0.5 - z * (2.0 / 3 - z * (0.75 - 0.8 * z)))
        return np.where(z < 1e-3, series, np.log1p(z) - z / (1 + z))


_LZ = np.linspace(np.log(1e-12), np.log(1e14), 60001)
_PSI = _psi(np.exp(_LZ))


def z_of_price_fast(y):
    """Same as z_of_price, without Lambert W: table + 2 Newton steps."""
    z = np.exp(np.interp(y, _PSI, _LZ))
    for _ in range(2):
        z = z - (_psi(z) - y) * (1 + z) ** 2 / z
    return z


def _upload_times(lam, sa, w, eps, tau_cap, on):
    """
    Best upload time of every device for the price of time `lam`, given
    sa = s*a and the time tau_cap it needs to reach its cap (inf = never).
    Returns tau (0 for devices not uploading to this AP), d tau / d lam,
    and whether the cap is active.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y = lam / (eps * w)
        z = z_of_price_fast(np.maximum(y, 1e-300))
        tau0 = np.where(lam > 0, sa / z, np.inf)
        capped = tau_cap <= tau0
        tau = np.where(capped, tau_cap, tau0)
        # d tau0 / d lam = -(sa / z^2) * dz/dlam,  dz/dlam = (1+z)^2 / (z eps w)
        dtau = np.where(capped, 0.0, -(sa / z ** 2) * (1 + z) ** 2 / (z * eps * w))
    tau = np.where(on, tau, 0.0)
    dtau = np.where(on, np.nan_to_num(dtau), 0.0)
    return tau, dtau, capped & on


def _cap_times(sa, eps, cap):
    """Upload time needed to reach the cap (inf if the cap cannot be reached)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = cap < eps * sa
        q = np.where(reach, cap / (eps * sa), 0.5)
        return np.where(reach, sa / z_of_cap(q), np.inf)


def solve_general(coef, X, newton_steps=100):
    X = np.atleast_2d(X)
    K, N = X.shape
    M = coef["M"]
    w, eps, l = coef["w"], coef["eps"], coef["l"]
    cap = caps_for(coef, X)
    loc = X == 0
    on = np.stack([X == m for m in range(1, M + 1)])            # (M, K, N)
    S = coef["snr"][:, None, :]                                 # (M, 1, N)
    W = w[None, None, :]
    any_on = on.any(axis=2)                                     # (M, K)
    capf = cap[None]
    lam_lo0 = np.log(eps * w.min() * 1e-16)
    lam_hi0 = np.log(eps * w.max() * 40.0)

    warm = {"u": None}

    def inner(a):
        """Water-filling on every AP for the given a (shape (K,)):
        safeguarded Newton on u = log(lambda), keeping a bracket."""
        sa = S * a[None, :, None]                               # (M, K, N)
        budget = (1.0 - a)[None, :]                             # (1, K)
        tcap = np.where(on, _cap_times(sa, eps, capf), np.inf)
        free = np.where(on, tcap, 0.0).sum(axis=2) <= budget    # slack at lam=0
        lo = np.full((M, K), lam_lo0)
        hi = np.full((M, K), lam_hi0)
        u = 0.5 * (lo + hi) if warm["u"] is None else warm["u"]
        F_prev = np.full((M, K), np.inf)
        done = ~any_on | free
        for it in range(newton_steps):
            lam = np.exp(u)[:, :, None]
            tau, dtau, _ = _upload_times(lam, sa, W, eps, tcap, on)
            F = tau.sum(axis=2) - budget                         # decreasing in u
            done = done | (np.abs(F) <= 1e-12 * budget) | (hi - lo < 1e-12)
            if done.all():
                break
            lo = np.where(F > 0, u, lo)
            hi = np.where(F > 0, hi, u)
            dF = (dtau * lam).sum(axis=2)                       # dF/du < 0
            with np.errstate(divide="ignore", invalid="ignore"):
                step = u - F / dF
            ok = (np.isfinite(step) & (step > lo) & (step < hi)
                  & (np.abs(F) < 0.7 * np.abs(F_prev)))
            F_prev = np.abs(F)
            u = np.where(done, u, np.where(ok, step, 0.5 * (lo + hi)))
        warm["u"] = u
        lam = np.where(free | ~any_on, 0.0, np.exp(u))
        tau, _, capped = _upload_times(lam[:, :, None], sa, W, eps, tcap, on)
        return lam, tau, capped

    def derivative(a, lam, tau, capped):
        A = a[:, None]
        d_loc = np.where(loc & (l[None, :] * A ** (1.0 / 3) < cap),
                         w * l / (3 * A ** (2.0 / 3)), 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            z = np.where(tau > 0, S * a[None, :, None] / tau, 0.0)
            d_off = np.where(on & ~capped & (tau > 0), W * eps * S / (1 + z), 0.0)
            # a device held at its cap needs less upload time when a grows
            # (more energy): it frees -d tau_cap/da = s / ((1+z) psi(z)) of
            # time, worth lambda_m each
            psi = np.log1p(z) - z / (1 + z)
            d_cap = np.where(on & capped & (tau > 0),
                             lam[:, :, None] * S / ((1 + z) * psi), 0.0)
        d_off = np.nan_to_num(d_off).sum(axis=(0, 2)) + np.nan_to_num(d_cap).sum(axis=(0, 2))
        lam_sum = lam.sum(axis=0)
        return d_loc + d_off - lam_sum, d_loc + d_off + lam_sum

    # dV/da is decreasing in a: Illinois (regula falsi) search with a bracket
    lo = np.full(K, 1e-9)
    hi = np.full(K, 1.0 - 1e-9)
    f_lo, _ = derivative(lo, *inner(lo))
    f_hi, _ = derivative(hi, *inner(hi))
    a = np.where(f_hi >= 0, hi, np.where(f_lo <= 0, lo, 0.5 * (lo + hi)))
    active = (f_lo > 0) & (f_hi < 0)
    side = np.zeros(K)
    for it in range(90):
        if not active.any():
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            cand = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        cand = np.where(np.isfinite(cand) & (cand > lo) & (cand < hi), cand,
                        0.5 * (lo + hi))
        # every 2nd step bisect: guaranteed progress even when dV/da jumps
        # (it does where an AP's time constraint starts to bind)
        if it % 2 == 1:
            cand = 0.5 * (lo + hi)
        a = np.where(active, cand, a)
        f, scale = derivative(a, *inner(a))
        pos = f > 0
        # Illinois modification: halve the stale end's value
        f_hi = np.where(active & pos & (side == 1), f_hi / 2, f_hi)
        f_lo = np.where(active & ~pos & (side == -1), f_lo / 2, f_lo)
        lo = np.where(active & pos, a, lo)
        f_lo = np.where(active & pos, f, f_lo)
        hi = np.where(active & ~pos, a, hi)
        f_hi = np.where(active & ~pos, f, f_hi)
        side = np.where(active, np.where(pos, 1, -1), side)
        # stop at |dV/da| ~ 0, or when a is known to 1e-9 (the optimum can
        # sit on a kink, where caps switch on, so dV/da need not reach 0)
        active = active & ((hi - lo) > 1e-9) & (np.abs(f) > 1e-12 * scale)
    lam, tau, capped = inner(a)
    tau = tau.sum(axis=0)                                       # (K, N)
    rates = _rates(coef, X, a, tau, cap)
    return {"Q": (w[None, :] * rates).sum(axis=1), "a": a, "tau": tau,
            "rate": rates}


try:                                   # compiled version of solve_general
    import os
    if os.environ.get("DROO_NO_NUMBA"):
        raise ImportError
    from . import fastsolver as _fast
except ImportError:                    # numba not installed: numpy version
    _fast = None


def solve_general_fast(coef, X):
    """solve_general, compiled with numba (fastsolver.py)."""
    X = np.ascontiguousarray(np.atleast_2d(X), dtype=np.int64)
    caps = np.ascontiguousarray(caps_for(coef, X), dtype=float)
    Q, a, tau, rate = _fast.solve_many(X, coef["M"], coef["l"], coef["snr"],
                                       coef["w"], float(coef["eps"]), caps)
    return {"Q": Q, "a": a, "tau": tau, "rate": rate}


def _general(coef, X):
    return solve_general_fast(coef, X) if _fast is not None else solve_general(coef, X)


def solve(coef, X):
    """
    Solve (P2) for every action (row) of X. Picks the right solver:
      - one AP, no caps: the authors' algorithm (fast path)
      - one AP with caps: first the fast path without caps; where no device
        goes over its cap that answer is already optimal (it solves a relaxed
        problem and is feasible), so only the other rows need the general
        solver
      - several APs: the general solver
    """
    X = np.atleast_2d(np.asarray(X)).astype(int)
    if not needs_general(coef):
        return solve_fast(coef, X)
    if coef["M"] > 1:
        return _general(coef, X)
    out = solve_fast(coef, X)
    cap = caps_for(coef, X)
    bad = (out["rate"] > cap * (1 + 1e-12)).any(axis=1)
    if bad.any():
        g = _general(coef, X[bad])
        for key in out:
            out[key] = out[key].copy()
            out[key][bad] = g[key]
    return out
