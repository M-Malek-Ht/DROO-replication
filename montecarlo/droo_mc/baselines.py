"""
baselines.py - the methods DROO is compared with, for any number of APs.

  local(coef)      every device computes locally         (x = 0, ..., 0)
  edge(coef)       every device offloads to its strongest AP
  optimum(coef)    the best action:
                     - exhaustive search over all (M+1)^N actions when there
                       are at most `max_enum` of them (e.g. N <= 10 with one
                       AP): the true optimum, as the paper uses for N <= 10
                     - otherwise coordinate descent (CD, as the paper and the
                       authors' data use for N = 20, 30): start from the
                       better of all-local / all-edge, then repeatedly try
                       every single-device change and keep the best, until
                       nothing improves
Each returns (Q, x).
"""
import itertools

import numpy as np

from . import solver

_ENUM_CACHE = {}


def all_actions(N, M):
    key = (N, M)
    if key not in _ENUM_CACHE:
        _ENUM_CACHE[key] = np.array(list(itertools.product(range(M + 1), repeat=N)))
    return _ENUM_CACHE[key]


def local(coef):
    x = np.zeros(coef["N"], dtype=int)
    return solver.solve(coef, x[None])["Q"][0], x


def edge(coef):
    x = coef["h"].argmax(axis=0) + 1
    return solver.solve(coef, x[None])["Q"][0], x


def coordinate_descent(coef, start=None):
    N, M = coef["N"], coef["M"]
    if start is None:
        q0, x0 = local(coef)
        q1, x1 = edge(coef)
        q, x = (q0, x0) if q0 >= q1 else (q1, x1)
    else:
        x = np.asarray(start, dtype=int)
        q = solver.solve(coef, x[None])["Q"][0]
    while True:
        cand = []
        for i in range(N):
            for v in range(M + 1):
                if v != x[i]:
                    c = x.copy()
                    c[i] = v
                    cand.append(c)
        cand = np.array(cand)
        Q = solver.solve(coef, cand)["Q"]
        k = int(np.argmax(Q))
        if Q[k] > q * (1 + 1e-12):
            q, x = Q[k], cand[k]
        else:
            return q, x


def optimum(coef, max_enum=1024):
    N, M = coef["N"], coef["M"]
    if (M + 1) ** N <= max_enum:
        A = all_actions(N, M)
        Q = solver.solve(coef, A)["Q"]
        k = int(np.argmax(Q))
        return Q[k], A[k], "exhaustive"
    q, x = coordinate_descent(coef)
    return q, x, "CD"
