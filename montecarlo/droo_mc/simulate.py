"""
simulate.py - one DROO run (one setting, one seed) and its measurements.

The loop is the authors' main loop (DROO/mainPyTorch.py):
    for every frame t:
        the DNN proposes K candidate actions for the channels h_t
        (P2) is solved for each candidate; the best one is used
        (h_t, best action) goes into the replay memory; train every
        `interval` frames
        adaptive K (if delta > 0), written exactly as in mainPyTorch.py

Every frame gets NEW channels from channels.py (online learning: DROO never
sees the same channel twice), except placement "authors_data", which replays
the authors' data file in order (like their demo scripts).

Measured on the last `eval_frames` frames (DROO has converged by then):
    DROO's average weighted sum computation rate Q (bits/s)
    the same for the best action ("optimum": exhaustive search, or CD for
    large problems), all-local and all-edge, on up to `ref_frames` of those
    frames (evenly spaced, to save time)
    DROO's normalized rate Q_DROO / Q_optimum on those frames
    share of offloading devices, average energy-transfer time a, average K
    CPU time per frame (process time of the whole DROO step)
Optionally (curve_every > 0) the normalized rate over the whole run, using
the optimum every `curve_every` frames (for convergence plots).
"""

import time

import numpy as np
import torch

from . import baselines, solver
from .agent import Agent
from .channels import Channels, device_weights


def run(sp, dp, seed, ref_frames=500, curve_every=0, verbose=False):
    torch.set_num_threads(1)
    np.random.seed(seed)             # replay-memory sampling (authors' code)
    torch.manual_seed(seed)          # network starting weights

    n = dp.n_frames
    ch = Channels(sp, seed, n)
    w = device_weights(sp, seed)
    N, M = sp.N, sp.n_aps
    scale = 1e6 if sp.placement == "authors_data" else 1.0 / ch.h_bar.mean()
    agent = Agent(N, M, dp, scale)
    K = dp.K if dp.K > 0 else N

    Q = np.zeros(n)
    k_idx = np.zeros(n, dtype=np.int16)
    K_his = np.zeros(n, dtype=np.int16)
    n_off = np.zeros(n, dtype=np.int16)
    a_his = np.zeros(n)
    actions = np.zeros((n, N), dtype=np.int8)
    cpu = time.process_time()
    for t in range(n):
        if dp.delta > 0 and t > 0 and t % dp.delta == 0:   # authors' adaptive K
            if dp.delta > 1:
                max_k = int(k_idx[t - dp.delta:t - 1].max()) + 1
            else:
                max_k = int(k_idx[t - 1]) + 1
            K = min(max_k + 1, N)
        h = ch.h[t]
        coef = solver.frame_coefficients(sp, h, w)
        cands = agent.candidates(h, K)
        out = solver.solve(coef, np.array(cands))
        best = int(np.argmax(out["Q"]))
        agent.learn_from(h, cands[best])
        Q[t], k_idx[t], K_his[t] = out["Q"][best], best, K
        actions[t] = cands[best]
        n_off[t] = int((cands[best] > 0).sum())
        a_his[t] = out["a"][best]
        if verbose and t % (n // 10) == 0:
            print("  frame %d" % t, flush=True)
    cpu = time.process_time() - cpu

    # ---- evaluation -----------------------------------------------------------
    ev = np.arange(n - dp.eval_frames, n)
    ref_idx = ev[np.linspace(0, len(ev) - 1, min(ref_frames, len(ev))).astype(int)]
    ref_idx = np.unique(ref_idx)
    q_opt, q_loc, q_edge = [], [], []
    method = None
    for t in ref_idx:
        coef = solver.frame_coefficients(sp, ch.h[t], w)
        qo, _, method = baselines.optimum(coef)
        q_opt.append(max(qo, Q[t]))      # CD can be beaten by DROO
        q_loc.append(baselines.local(coef)[0])
        q_edge.append(baselines.edge(coef)[0])
    q_opt, q_loc, q_edge = map(np.asarray, (q_opt, q_loc, q_edge))

    curve_t, curve = np.array([]), np.array([])
    if curve_every > 0:
        curve_t = np.arange(0, n, curve_every)
        c = []
        for t in curve_t:
            coef = solver.frame_coefficients(sp, ch.h[t], w)
            c.append(Q[t] / max(baselines.optimum(coef)[0], Q[t]))
        curve = np.asarray(c)

    summary = {
        "Q_droo": float(Q[ev].mean()),
        "Q_droo_ref": float(Q[ref_idx].mean()),
        "Q_opt": float(q_opt.mean()),
        "Q_local": float(q_loc.mean()),
        "Q_edge": float(q_edge.mean()),
        "norm_rate": float(np.mean(Q[ref_idx] / q_opt)),
        "norm_rate_p5": float(np.percentile(Q[ref_idx] / q_opt, 5)),
        "ref_method": method,
        "ref_frames": int(len(ref_idx)),
        "offload_share": float(n_off[ev].mean() / N),
        "a_mean": float(a_his[ev].mean()),
        "K_mean": float(K_his[ev].mean()),
        "cpu_per_frame": cpu / n,
        "loss_end": float(np.mean(agent.dnn.cost_his[-50:])) if agent.dnn.cost_his else None,
    }
    arrays = {
        "Q": Q.astype(np.float32), "k_idx": k_idx, "K": K_his,
        "n_off": n_off, "a": a_his.astype(np.float32),
        "loss": np.asarray(agent.dnn.cost_his, dtype=np.float32),
        "ref_idx": ref_idx, "Q_opt": q_opt, "Q_local": q_loc, "Q_edge": q_edge,
        "curve_t": curve_t, "curve": curve.astype(np.float32),
        "weights": w, "devices": ch.devices, "aps": ch.aps,
        "action_share": np.array([(actions[ev] == m).mean() for m in range(M + 1)]),
    }
    return summary, arrays
