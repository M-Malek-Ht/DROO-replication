"""
test_solver.py - checks the (P2) solvers in droo_mc/solver.py.

1. Fast path vs the authors' bisection() (DROO/optimization.py), on the
   authors' channels and random actions: must agree to ~1e-12.
2. General solver vs the authors' bisection() (no caps, one AP): ~1e-9.
3. General solver vs CVXPY (a generic convex solver) with task-size caps,
   server CPU limits, a device CPU limit and 2-3 APs: ~1e-5 (CVXPY's own
   accuracy).

Run from the montecarlo folder:   python tests/test_solver.py
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "DROO"))

from droo_mc import solver                      # noqa: E402
from droo_mc.params import SystemParams         # noqa: E402
from optimization import bisection              # noqa: E402  (authors')


def cvxpy_reference(coef, x):
    import cvxpy as cp
    N, M = coef["N"], coef["M"]
    cap = solver.caps_for(coef, x[None])[0]
    a = cp.Variable(nonneg=True)
    tau = cp.Variable(N, nonneg=True)
    c = cp.Variable(N, nonneg=True)
    sc = 1e-6
    cons = []
    for i in range(N):
        if np.isfinite(cap[i]):
            cons.append(c[i] <= cap[i] * sc)
        if x[i] == 0:
            cons += [c[i] <= coef["l"][i] * sc * cp.power(a, 1.0 / 3), tau[i] == 0]
        else:
            s = coef["snr"][x[i] - 1, i]
            cons.append(c[i] <= coef["eps"] * sc * -cp.rel_entr(tau[i], tau[i] + s * a))
    for m in range(1, M + 1):
        idx = [i for i in range(N) if x[i] == m]
        cons.append(a + (cp.sum(tau[idx]) if idx else 0) <= 1)
    cons.append(a <= 1)
    prob = cp.Problem(cp.Maximize(coef["w"] @ c), cons)
    prob.solve(solver=cp.CLARABEL)
    return prob.value / sc


def main():
    data = sio.loadmat(str(ROOT.parent / "DROO" / "data" / "data_10"))
    H = data["input_h"]
    w = np.array([1, 1.5] * 5)
    rng = np.random.default_rng(1)
    p = SystemParams()

    # 1 + 2: no caps, one AP
    e_fast, e_gen = 0.0, 0.0
    for i in range(30):
        X = rng.integers(0, 2, (6, 10))
        coef = solver.frame_coefficients(p, H[i][None], w)
        ref = np.array([bisection(H[i], x)[0] for x in X])
        e_fast = max(e_fast, np.max(np.abs(solver.solve_fast(coef, X)["Q"] / ref - 1)))
        e_gen = max(e_gen, np.max(np.abs(solver.solve_general(coef, X)["Q"] / ref - 1)))
    print("fast path vs authors' bisection:   max rel. error %.1e" % e_fast)
    print("general    vs authors' bisection:  max rel. error %.1e" % e_gen)
    assert e_fast < 1e-10 and e_gen < 1e-7
    if solver._fast is not None:
        e_nb = 0.0
        for i in range(30):
            X = rng.integers(0, 2, (6, 10))
            coef = solver.frame_coefficients(p, H[i][None], w)
            ref = np.array([bisection(H[i], x)[0] for x in X])
            e_nb = max(e_nb, np.max(np.abs(solver.solve_general_fast(coef, X)["Q"] / ref - 1)))
        print("numba      vs authors' bisection:  max rel. error %.1e" % e_nb)
        assert e_nb < 1e-7

    # 3: caps and several APs vs CVXPY
    cases = [
        dict(task_bits=2e5), dict(task_bits=5e4), dict(server_hz=1e8),
        dict(server_hz=3e7, task_bits=1e5), dict(device_fmax=5e6),
        dict(n_aps=2), dict(n_aps=3, server_hz=1e8), dict(n_aps=2, task_bits=1e5),
    ]
    worst = 0.0
    for case in cases:
        q = p.with_(**case)
        M = q.n_aps
        errs = []
        for i in range(6):
            # AP 1 = the authors' channel; other APs: random gains of similar size
            h = np.vstack([H[i]] + [H[i] * rng.uniform(0.2, 3.0, 10) for _ in range(M - 1)])
            coef = solver.frame_coefficients(q, h, w)
            X = rng.integers(0, M + 1, (4, 10))
            ref = np.array([cvxpy_reference(coef, x) for x in X])
            ours = solver.solve_general(coef, X)["Q"]                 # numpy
            errs.append(np.max(np.abs(ours / ref - 1)))
            if solver._fast is not None:                             # numba
                ours = solver.solve_general_fast(coef, X)["Q"]
                errs.append(np.max(np.abs(ours / ref - 1)))
            ours = solver.solve(coef, X)["Q"]                         # dispatcher
            errs.append(np.max(np.abs(ours / ref - 1)))
        worst = max(worst, max(errs))
        print("vs CVXPY %-40s max rel. error %.1e" % (case, max(errs)))
    assert worst < 1e-4
    print("all solver checks passed")


if __name__ == "__main__":
    main()
