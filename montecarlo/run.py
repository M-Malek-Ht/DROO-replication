"""
run.py - runs the whole Monte Carlo study with one command, then draws
every graph.

    python montecarlo/run.py                 everything in experiments.toml
    python montecarlo/run.py --only baseline n_devices
    python montecarlo/run.py --quick         tiny runs to check that every
                                             experiment works (own folder)
    python montecarlo/run.py --plot-only     redraw graphs from saved runs
    python montecarlo/run.py --dry-run       list the runs, run nothing
    python montecarlo/run.py --workers 8

Each run is saved as results/<experiment>/<value>/seed<k>.json (+ .npz), so
the study can be stopped and restarted: finished runs are skipped. Graphs go
to figures/, and a table of every number to results/summary.md.
"""

import argparse
import json
import math
import os
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from droo_mc.params import DROOParams, SystemParams   # noqa: E402

SYS_FIELDS = {f.name for f in fields(SystemParams)}
DROO_FIELDS = {f.name for f in fields(DROOParams)}


# ---------------------------------------------------------------------------
# Building the list of runs from experiments.toml
# ---------------------------------------------------------------------------
def value_label(v):
    if isinstance(v, dict):
        return v.get("label") or ",".join("%s=%s" % kv for kv in v.items())
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return "%g" % v if isinstance(v, (int, float)) else str(v)


def value_slug(v):
    s = value_label(v)
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in s)


def make_params(overrides):
    sp, dp = {}, {}
    for k, v in overrides.items():
        if k in ("label", "curve_every"):
            continue
        if k in SYS_FIELDS:
            sp[k] = v
        elif k in DROO_FIELDS:
            dp[k] = tuple(v) if k == "hidden" else v
        else:
            raise KeyError("unknown field %r (see droo_mc/params.py)" % k)
    return SystemParams(**sp), DROOParams(**dp)


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def build_jobs(cfg, quick=False):
    """List of (experiment, value_slug, seed, overrides, extra) to run."""
    r = cfg["run"]
    common = {"n_frames": r["n_frames"], "eval_frames": r["eval_frames"]}
    jobs = []
    base = dict(cfg.get("baseline", {}))
    curve = base.pop("curve_every", 0)
    for s in range(r["baseline_seeds"]):
        jobs.append(("baseline", "baseline", s, {**common, **base},
                     {"curve_every": curve, "label": "baseline"}))
    for e in cfg.get("experiment", []):
        for v in e["values"]:
            ov = {**common, **e.get("set", {})}
            ov.update(v if isinstance(v, dict) else {e["param"]: v})
            for s in range(r["seeds"]):
                jobs.append((e["name"], value_slug(v), s, ov,
                             {"curve_every": 0, "label": value_label(v)}))
    if quick:
        quick_jobs = []
        for name, slug, s, ov, extra in jobs:
            if s > 0:
                continue
            ov = dict(ov, n_frames=300, eval_frames=100)
            quick_jobs.append((name, slug, s, ov, dict(extra, curve_every=50 if extra["curve_every"] else 0)))
        jobs = quick_jobs
    return jobs


# ---------------------------------------------------------------------------
# One run (in a worker process)
# ---------------------------------------------------------------------------
def result_path(out, name, slug, seed):
    return out / "results" / name / slug / ("seed%d.json" % seed)


def run_job(out, job, ref_frames):
    import numpy as np
    from droo_mc.simulate import run
    name, slug, seed, ov, extra = job
    sp, dp = make_params(ov)
    t0 = time.time()
    summary, arrays = run(sp, dp, seed, ref_frames=ref_frames,
                          curve_every=extra["curve_every"])
    path = result_path(out, name, slug, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    with open(path, "w") as f:
        json.dump({"experiment": name, "value": extra["label"], "seed": seed,
                   "overrides": {k: (str(v) if isinstance(v, float) and math.isinf(v) else v)
                                 for k, v in ov.items()},
                   "system": sp.as_dict(), "droo": dp.as_dict(),
                   "summary": summary, "wall_time_s": time.time() - t0}, f, indent=1)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "experiments.toml"))
    ap.add_argument("--only", nargs="*", help="experiment names (and/or 'baseline')")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = HERE / "quicktest" if args.quick else HERE
    jobs = build_jobs(cfg, quick=args.quick)
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only]
    todo = [j for j in jobs if not result_path(out, j[0], j[1], j[2]).exists()]
    workers = args.workers or cfg["run"].get("workers") or max(1, (os.cpu_count() or 2) - 1)
    print("%d runs in total, %d already done, %d to run, %d at a time"
          % (len(jobs), len(jobs) - len(todo), len(todo), workers))
    if args.dry_run:
        for j in jobs:
            done = result_path(out, j[0], j[1], j[2]).exists()
            print("  %-18s %-22s seed %d  %s" % (j[0], j[1], j[2], "done" if done else "to run"))
        return

    if not args.plot_only and todo:
        # slowest first (more frames, more devices, several APs)
        def cost(j):
            ov = j[3]
            return ov.get("n_frames", 1) * ov.get("N", 10) * ov.get("n_aps", 1) ** 2 * (
                4 if any(k in ov for k in ("task_bits", "server_hz")) else 1)
        todo.sort(key=cost, reverse=True)
        ref_frames = 50 if args.quick else cfg["run"]["ref_frames"]
        t0 = time.time()
        failed = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_job, out, j, ref_frames): j for j in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                j = futs[fut]
                try:
                    secs = fut.result()
                    status = "%5.0f s" % secs
                except Exception as e:          # keep going, report at the end
                    failed.append((j, repr(e)))
                    status = "FAILED: %r" % e
                print("[%3d/%d] %-18s %-22s seed %d  %s   (%.0f min so far)"
                      % (k, len(todo), j[0], j[1], j[2], status, (time.time() - t0) / 60),
                      flush=True)
        if failed:
            print("\n%d run(s) failed:" % len(failed))
            for j, e in failed:
                print("  ", j[0], j[1], "seed", j[2], e)

    from droo_mc import plots
    plots.make_all(cfg, out)
    print("\nDone. Graphs in %s, numbers in %s"
          % (out / "figures", out / "results" / "summary.md"))


if __name__ == "__main__":
    main()
