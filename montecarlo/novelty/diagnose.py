"""
diagnose.py - WHY does DROO lose accuracy when devices share a slow edge
server (or tasks are finite)? And does a simple change to the candidates fix it?

For every setting and seed, DROO learns online exactly as in simulate.py
(same channels, same seeds, same network). On the evaluation frames (the
last `eval_frames`, `ref_frames` of them evenly spaced) every one of the
2^N actions is solved, and each DROO miss is classified:

  hit          DROO's chosen action is within `tol` of the optimum
  search miss  a near-optimal action IS a "top-k" set of the network's
               scores (offload the k devices with the highest scores, for
               some k = 0..N), but DROO did not try it
  ranking miss no top-k set of the network's scores is near-optimal: the
               network ranks the devices wrongly, so no threshold on its
               scores can find the optimum

Also recorded per frame: how many actions are within 1% of the optimum
(near-ties make the replay-memory labels ambiguous), the optimal number of
offloading devices, and whether a near-optimal action is a top-k set of a
simple physical ranking (weight x channel gain).

Variants of the candidate list (same K budget unless stated):
  droo       the authors' order-preserving quantization, K = N (baseline)
  topk       every top-k set of the network's scores, k = 0..N (K = N + 1)
  topk+prior topk plus every top-k set of weight x channel gain (K = 2N + 2)
  droo+swap  two stages: DROO's K = N candidates, then every 1-flip and every
             swap (one offloading device <-> one local device) of the best
             of them, i.e. a one-step local search guided by the critic
  droo+swap10 the same search on every 10th frame only (and never on an
             evaluation frame): the other frames use plain DROO, so any gain
             there comes from better training labels, not from more search

    python montecarlo/novelty/diagnose.py --seeds 5 --workers 3
Results: montecarlo/novelty/results/<setting>/<variant>/seed<k>.json
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from droo_mc import solver                               # noqa: E402
from droo_mc.agent import Agent                          # noqa: E402
from droo_mc.baselines import all_actions, coordinate_descent  # noqa: E402
from droo_mc.channels import Channels, device_weights    # noqa: E402
from droo_mc.params import DROOParams, SystemParams      # noqa: E402

SETTINGS = {
    "fs_0.05GHz": dict(server_hz=0.05e9),
    "fs_0.1GHz": dict(server_hz=0.1e9),
    "fs_0.2GHz": dict(server_hz=0.2e9),
    "L_100kbit": dict(task_bits=100e3),
    "L_200kbit": dict(task_bits=200e3),
    "paper": dict(),
    # N = 30: no exhaustive search; the reference is coordinate descent (CD)
    "N30_fs_0.1GHz": dict(N=30, server_hz=0.1e9),
    "N30_fs_0.3GHz": dict(N=30, server_hz=0.3e9),
    "N30_paper": dict(N=30),
}
VARIANTS = ["droo", "topk", "topk+prior", "droo+swap", "droo+swap10"]


def topk_sets(score):
    """All N+1 'offload the k highest' actions, k = 0..N."""
    order = np.argsort(-score, kind="stable")
    N = len(score)
    out = np.zeros((N + 1, N), dtype=int)
    for k in range(1, N + 1):
        out[k, order[:k]] = 1
    return out


def neighbours(x):
    """Every 1-flip and every offload/local swap of action x."""
    N = len(x)
    out = []
    for i in range(N):
        c = x.copy()
        c[i] = 1 - c[i]
        out.append(c)
    on, off = np.flatnonzero(x == 1), np.flatnonzero(x == 0)
    for i in on:
        for j in off:
            c = x.copy()
            c[i], c[j] = 0, 1
            out.append(c)
    return np.array(out)


def candidates(agent, h, w, K, variant):
    x = agent.dnn.predict(agent.features(h))
    if variant.startswith("droo"):
        return np.array(agent.dnn.knm(x, K)), x
    c = topk_sets(x)
    if variant == "topk+prior":
        c = np.vstack([c, topk_sets(w * h[0])])
    return c, x


def run_one(setting, variant, seed, n_frames, eval_frames, ref_frames, tol):
    import torch
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sp = SystemParams(**SETTINGS[setting])
    dp = DROOParams(n_frames=n_frames, eval_frames=eval_frames)
    ch = Channels(sp, seed, n_frames)
    w = device_weights(sp, seed)
    N = sp.N
    agent = Agent(N, 1, dp, 1.0 / ch.h_bar.mean())
    K = N
    ev = np.arange(n_frames - eval_frames, n_frames)
    ref = set(ev[np.linspace(0, len(ev) - 1, ref_frames).astype(int)].tolist())
    A = all_actions(N, 1) if N <= 10 else None

    rows = []
    Q = np.zeros(n_frames)
    n_cand = []
    cpu = time.process_time()
    for t in range(n_frames):
        h = ch.h[t]
        coef = solver.frame_coefficients(sp, h, w)
        cands, x = candidates(agent, h, w, K, variant)
        out = solver.solve(coef, cands)
        b = int(np.argmax(out["Q"]))
        if variant == "droo+swap" or (variant == "droo+swap10" and t % 10 == 0
                                      and t not in ref):
            nb = neighbours(cands[b])
            q2 = solver.solve(coef, nb)["Q"]
            cands = np.vstack([cands, nb])
            out = {"Q": np.concatenate([out["Q"], q2])}
            b = int(np.argmax(out["Q"]))
        agent.learn_from(h, cands[b])
        Q[t] = out["Q"][b]
        n_cand.append(len(cands))
        if t in ref and A is None:
            qcd = coordinate_descent(coef)[0]
            rows.append(dict(t=int(t), ratio=float(Q[t] / max(qcd, Q[t])),
                             kind="n/a", prior_ok=False, net_ok=False,
                             n_within_1pct=0, k_opt=0,
                             k_droo=int(cands[b].sum()), second_gap=0.0,
                             beats_cd=bool(Q[t] > qcd * (1 + 1e-6))))
        elif t in ref:
            Qa = solver.solve(coef, A)["Q"]
            qopt = max(Qa.max(), Q[t])
            near = Qa >= (1 - tol) * qopt
            # index of each top-k set inside A (A = itertools.product order)
            pw = 2 ** np.arange(N - 1, -1, -1)
            tk_net = topk_sets(x) @ pw
            tk_pri = topk_sets(w * h[0]) @ pw
            hit = Q[t] >= (1 - tol) * qopt
            in_net = bool(near[tk_net].any())
            kind = "hit" if hit else ("search" if in_net else "ranking")
            xo = A[int(np.argmax(Qa))]
            rows.append(dict(
                t=int(t), ratio=float(Q[t] / qopt), kind=kind,
                prior_ok=bool(near[tk_pri].any()),
                net_ok=in_net,
                n_within_1pct=int((Qa >= 0.99 * qopt).sum()),
                k_opt=int(xo.sum()),
                k_droo=int(cands[b].sum()),
                second_gap=float(1 - np.sort(Qa)[-2] / qopt)))
    cpu = (time.process_time() - cpu) / n_frames
    r = np.array([x["ratio"] for x in rows])
    kinds = [x["kind"] for x in rows]
    summary = dict(
        setting=setting, variant=variant, seed=seed,
        norm_rate=float(r.mean()), norm_rate_p5=float(np.percentile(r, 5)),
        share_hit=kinds.count("hit") / len(kinds),
        share_search=kinds.count("search") / len(kinds),
        share_ranking=kinds.count("ranking") / len(kinds),
        share_prior_ok=float(np.mean([x["prior_ok"] for x in rows])),
        share_net_ok=float(np.mean([x["net_ok"] for x in rows])),
        mean_within_1pct=float(np.mean([x["n_within_1pct"] for x in rows])),
        mean_k_opt=float(np.mean([x["k_opt"] for x in rows])),
        mean_k_droo=float(np.mean([x["k_droo"] for x in rows])),
        mean_candidates=float(np.mean(n_cand)),
        share_beats_cd=float(np.mean([x.get("beats_cd", False) for x in rows])),
        cpu_per_frame=cpu,
        loss_end=float(np.mean(agent.dnn.cost_his[-50:])))
    return summary, rows


def job(args):
    setting, variant, seed, a = args
    out = HERE / "results" / setting / variant
    out.mkdir(parents=True, exist_ok=True)
    f = out / ("seed%d.json" % seed)
    if f.exists():
        return json.loads(f.read_text())["summary"]
    s, rows = run_one(setting, variant, seed, a.frames, a.eval_frames,
                      a.ref_frames, a.tol)
    f.write_text(json.dumps(dict(summary=s, frames=rows)))
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--frames", type=int, default=10000)
    p.add_argument("--eval-frames", type=int, default=2000)
    p.add_argument("--ref-frames", type=int, default=300)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--settings", nargs="*", default=list(SETTINGS))
    p.add_argument("--variants", nargs="*", default=VARIANTS)
    a = p.parse_args()
    jobs = [(s, v, k, a) for s in a.settings for v in a.variants
            for k in range(a.seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        fut = [ex.submit(job, j) for j in jobs]
        for i, f in enumerate(as_completed(fut)):
            s = f.result()
            print("[%3d/%d %5.0fs] %-11s %-10s seed%d  rate %.4f  hit %.2f "
                  "search %.2f ranking %.2f" % (
                      i + 1, len(jobs), time.time() - t0, s["setting"],
                      s["variant"], s["seed"], s["norm_rate"], s["share_hit"],
                      s["share_search"], s["share_ranking"]), flush=True)


if __name__ == "__main__":
    main()
