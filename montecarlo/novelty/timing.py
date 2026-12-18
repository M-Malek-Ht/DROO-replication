"""
timing.py - decision cost per frame, measured alone (no evaluation work):
solver time for DROO's candidates, for DROO + swap search, and for
coordinate descent (CD, the paper's near-optimal benchmark) on the same frames.

    python montecarlo/novelty/timing.py
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from droo_mc import solver                               # noqa: E402
from droo_mc.baselines import coordinate_descent         # noqa: E402
from droo_mc.channels import Channels, device_weights    # noqa: E402
from droo_mc.params import SystemParams                  # noqa: E402
from diagnose import SETTINGS, neighbours                # noqa: E402


def main(n=200):
    rng = np.random.default_rng(0)
    print("| setting | DROO, K = N candidates (ms) | DROO + swap (ms) | candidates with swap | CD (ms) | CD solver calls |")
    print("|---|---|---|---|---|---|")
    for s in ["fs_0.05GHz", "fs_0.1GHz", "L_100kbit", "paper",
              "N30_fs_0.1GHz", "N30_fs_0.3GHz", "N30_paper"]:
        sp = SystemParams(**SETTINGS[s])
        ch = Channels(sp, 0, n)
        w = device_weights(sp, 0)
        t_d = t_s = t_cd = 0.0
        n_sw = calls = 0
        for t in range(n):
            coef = solver.frame_coefficients(sp, ch.h[t], w)
            # DROO-like candidates: nested threshold sets around a random score
            x = rng.random(sp.N)
            order = np.argsort(-x)
            C = np.zeros((sp.N, sp.N), dtype=int)  # K = N candidates
            for k in range(1, sp.N + 1):
                C[k - 1, order[:k]] = 1
            t0 = time.perf_counter()
            q = solver.solve(coef, C)["Q"]
            t_d += time.perf_counter() - t0
            nb = neighbours(C[int(np.argmax(q))])
            t0 = time.perf_counter()
            solver.solve(coef, nb)
            t_s += time.perf_counter() - t0
            n_sw += len(C) + len(nb)
            orig = solver.solve
            cnt = [0]

            def counting(c, X):
                cnt[0] += 1
                return orig(c, X)
            solver.solve = counting
            t0 = time.perf_counter()
            coordinate_descent(coef)
            t_cd += time.perf_counter() - t0
            solver.solve = orig
            calls += cnt[0]
        print("| %s | %.2f | %.2f | %.1f | %.2f | %.1f |" % (
            s, 1e3 * t_d / n, 1e3 * (t_d + t_s) / n, n_sw / n,
            1e3 * t_cd / n, calls / n))


if __name__ == "__main__":
    solver.solve(solver.frame_coefficients(SystemParams(server_hz=5e7),
                 np.ones((1, 10)) * 1e-6, np.ones(10)), np.ones((2, 10), int))
    main()
