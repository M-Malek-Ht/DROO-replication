"""
plots.py - turns the saved runs into graphs and one table.

For every point (experiment, value) the seeds are averaged (Monte Carlo):
line/marker = mean over seeds, error bar = +/- 1 standard deviation over
seeds (how much the result changes from one random draw to another).

Figures (in figures/):
  baseline.png           convergence of DROO in the paper's setting
  <experiment>.png       one per experiment, three panels:
                           (a) average computation rate of DROO, the optimum,
                               all-edge and all-local
                           (b) DROO / optimum (normalized computation rate)
                           (c) share of devices that offload (or CPU time
                               per frame for the DROO-size experiments)
  overview_rate.png      panel (a) of every experiment on one page
  overview_droo.png      panel (b) of every experiment on one page
Table: results/summary.md (every number behind the graphs).
"""

import json
import math
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

COLORS = {"DROO": "#257de0", "Optimum": "#191919", "Edge": "#f47230",
          "Local": "#00a383"}
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 170, "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#b3b3b3", "legend.frameon": False,
    "axes.titlesize": 10, "axes.titleweight": "bold",
})


def _slug(v):
    from run import value_slug          # same naming as the runner
    return value_slug(v)


def _label(v, e):
    if isinstance(v, dict):
        return v.get("label") or ",".join("%s=%s" % kv for kv in v.items())
    if isinstance(v, float) and math.isinf(v):
        return "∞"
    if isinstance(v, (int, float)):
        x = v * e.get("xscale", 1.0)
        return "%g" % x
    return str(v)


def load_point(out, name, slug):
    folder = out / "results" / name / slug
    runs = []
    for p in sorted(folder.glob("seed*.json")):
        with open(p) as f:
            d = json.load(f)
        arr = p.with_suffix(".npz")
        d["arrays"] = dict(np.load(arr)) if arr.exists() else {}
        runs.append(d)
    return runs


def stat(runs, key):
    x = np.array([r["summary"][key] for r in runs], dtype=float)
    return x.mean(), x.std(), len(x)


# ---------------------------------------------------------------------------
def plot_baseline(out, fig_dir):
    runs = load_point(out, "baseline", "baseline")
    if not runs:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    curves = [r["arrays"]["curve"] for r in runs if len(r["arrays"].get("curve", []))]
    if curves:
        t = runs[0]["arrays"]["curve_t"]
        C = np.vstack(curves)
        # 20-point moving average of each seed, then mean +/- std over seeds
        k = max(1, min(20, C.shape[1] // 3))
        ker = np.ones(k) / k
        sm = np.vstack([np.convolve(c, ker, mode="valid") for c in C])
        tt = t[k - 1:]
        m, s = sm.mean(0), sm.std(0)
        ax1.fill_between(tt, m - s, m + s, color=COLORS["DROO"], alpha=0.2, lw=0)
        ax1.plot(tt, m, color=COLORS["DROO"])
        ax1.set_ylim(0.8, 1.005)
        ax1.set_xlabel("Time frame t")
        ax1.set_ylabel("DROO / optimum")
        ax1.set_title("(a) Convergence (mean of %d seeds, band = ±1 std)" % len(C))
    L = [r["arrays"]["loss"] for r in runs if len(r["arrays"].get("loss", []))]
    if L:
        n = min(len(x) for x in L)
        Lm = np.vstack([x[:n] for x in L])
        k = max(1, min(20, n // 3))
        sm = np.vstack([np.convolve(x, np.ones(k) / k, mode="valid") for x in Lm])
        t = (np.arange(sm.shape[1]) + k) * runs[0]["droo"]["interval"]
        ax2.fill_between(t, sm.mean(0) - sm.std(0), sm.mean(0) + sm.std(0),
                         color="#ec4647", alpha=0.2, lw=0)
        ax2.plot(t, sm.mean(0), color="#ec4647")
        ax2.set_xlabel("Time frame t")
        ax2.set_ylabel("Training loss")
        ax2.set_title("(b) Training loss")
    fig.suptitle("Baseline (paper setting): N = 10, 1 AP, K = 10", fontweight="bold")
    fig.tight_layout()
    path = fig_dir / "baseline.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return runs


def experiment_table(out, e):
    """Mean/std over seeds of every summary number, per value."""
    rows = []
    for v in e["values"]:
        runs = load_point(out, e["name"], _slug(v))
        if not runs:
            continue
        row = {"label": _label(v, e), "seeds": len(runs),
               "ref_method": runs[0]["summary"]["ref_method"]}
        for key in ("Q_droo_ref", "Q_opt", "Q_edge", "Q_local", "norm_rate",
                    "norm_rate_p5", "offload_share", "a_mean", "K_mean",
                    "cpu_per_frame"):
            row[key] = stat(runs, key)[:2]
        rows.append(row)
    return rows


def draw_rate(ax, rows, e, legend=True):
    x = np.arange(len(rows))
    for name, key in (("Optimum", "Q_opt"), ("DROO", "Q_droo_ref"),
                      ("Edge", "Q_edge"), ("Local", "Q_local")):
        m = np.array([r[key][0] for r in rows]) / 1e6
        s = np.array([r[key][1] for r in rows]) / 1e6
        style = "--" if name == "Optimum" else "-"
        ax.errorbar(x, m, yerr=s, fmt="o" + style, color=COLORS[name], ms=4,
                    lw=1.4, capsize=2.5, label=name if legend else None)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], rotation=20 if
                       max(len(r["label"]) for r in rows) > 6 else 0)
    ax.set_ylabel("Avg. computation rate (Mbit/s)")
    if e.get("ylog_rate"):
        ax.set_yscale("log")


def draw_norm(ax, rows):
    x = np.arange(len(rows))
    m = np.array([r["norm_rate"][0] for r in rows])
    s = np.array([r["norm_rate"][1] for r in rows])
    ax.errorbar(x, m, yerr=s, fmt="o-", color=COLORS["DROO"], ms=4, lw=1.4,
                capsize=2.5)
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], rotation=20 if
                       max(len(r["label"]) for r in rows) > 6 else 0)
    ax.set_ylabel("DROO / optimum")
    lo = min(0.95, float(np.min(m - s)) - 0.005)
    ax.set_ylim(lo, 1.003)


def plot_experiment(out, e, fig_dir):
    rows = experiment_table(out, e)
    if not rows:
        return rows
    third = e.get("third", "cpu" if e["name"] in ("dnn_size", "delta", "n_devices")
                  else "offload")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    draw_rate(axes[0], rows, e)
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].set_title("(a) Average computation rate")
    draw_norm(axes[1], rows)
    refs = sorted({r["ref_method"] for r in rows})
    axes[1].set_title("(b) DROO vs. optimum%s" %
                      (" (CD where marked)" if "CD" in refs else ""))
    x = np.arange(len(rows))
    if "CD" in refs:
        for i, r in enumerate(rows):
            if r["ref_method"] == "CD":
                axes[1].annotate("CD", (i, 1.0), textcoords="offset points",
                                 xytext=(0, 3), ha="center", fontsize=7, color="#666")
    if third == "cpu":
        m = np.array([r["cpu_per_frame"][0] for r in rows]) * 1e3
        s = np.array([r["cpu_per_frame"][1] for r in rows]) * 1e3
        axes[2].errorbar(x, m, yerr=s, fmt="o-", color="#6a4ce2", ms=4, capsize=2.5)
        axes[2].set_ylabel("DROO CPU time per frame (ms)")
        axes[2].set_title("(c) DROO run time")
    else:
        m = np.array([r["offload_share"][0] for r in rows]) * 100
        s = np.array([r["offload_share"][1] for r in rows]) * 100
        axes[2].errorbar(x, m, yerr=s, fmt="o-", color="#6a4ce2", ms=4, capsize=2.5)
        axes[2].set_ylabel("Devices offloading (%)")
        axes[2].set_title("(c) Share of devices that offload (DROO)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([r["label"] for r in rows], rotation=20 if
                            max(len(r["label"]) for r in rows) > 6 else 0)
    for ax in axes:
        ax.set_xlabel(e.get("xlabel", e["title"]))
    n = max(r["seeds"] for r in rows)
    fig.suptitle("%s   (mean of %d seeds, error bars = ±1 std over seeds)"
                 % (e["title"], n), fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / ("%s.png" % e["name"]), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return rows


def plot_overview(tables, exps, fig_dir, kind):
    items = [(e, tables[e["name"]]) for e in exps if tables.get(e["name"])]
    if not items:
        return
    cols = 4
    rows_n = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.1 * rows_n))
    axes = np.atleast_1d(axes).ravel()
    for ax, (e, rows) in zip(axes, items):
        if kind == "rate":
            draw_rate(ax, rows, e, legend=(ax is axes[0]))
            ax.set_ylabel("Mbit/s")
        else:
            draw_norm(ax, rows)
            ax.set_ylabel("DROO / optimum")
        ax.set_title(e["title"], fontsize=9)
        ax.set_xlabel(e.get("xlabel", ""), fontsize=8)
        ax.tick_params(labelsize=7.5)
    for ax in axes[len(items):]:
        ax.axis("off")
    if kind == "rate":
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   ncol=4, bbox_to_anchor=(0.5, 1.0))
        axes[0].legend().remove()
        title = "Average computation rate in every experiment"
    else:
        title = "How close DROO gets to the optimum in every experiment"
    fig.suptitle(title + "  (mean ± std over seeds)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / ("overview_%s.png" % ("rate" if kind == "rate" else "droo")),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_summary(out, base_runs, tables, exps):
    lines = ["# Monte Carlo study: every number", "",
             "Mean ± std over seeds. Rates in Mbit/s, all four methods on the same "
             "evaluation frames (300 frames from the last 2,000). `DROO/opt` = DROO's rate "
             "divided by the optimum on the same frames (exhaustive search, or "
             "CD where the problem is too big). `offload` = share of devices "
             "offloading. `CPU` = DROO's CPU time per frame.", ""]

    def f(ms, scale=1.0, d=3):
        return "%.*f ± %.*f" % (d, ms[0] * scale, d, ms[1] * scale)

    if base_runs:
        lines += ["## Baseline (paper setting, %d seeds)" % len(base_runs), ""]
        keys = ["Q_droo_ref", "Q_opt", "Q_edge", "Q_local", "norm_rate", "cpu_per_frame"]
        vals = {k: stat(base_runs, k)[:2] for k in keys}
        lines += ["| DROO | Optimum | Edge | Local | DROO/opt | CPU (ms/frame) |",
                  "|---|---|---|---|---|---|",
                  "| %s | %s | %s | %s | %s | %s |" % (
                      f(vals["Q_droo_ref"], 1e-6), f(vals["Q_opt"], 1e-6),
                      f(vals["Q_edge"], 1e-6), f(vals["Q_local"], 1e-6),
                      f(vals["norm_rate"], 1, 4), f(vals["cpu_per_frame"], 1e3, 2)), ""]
    for e in exps:
        rows = tables.get(e["name"])
        if not rows:
            continue
        lines += ["## %s" % e["title"], "",
                  "| %s | seeds | DROO | Optimum | Edge | Local | DROO/opt | offload | CPU (ms) | ref. |"
                  % e.get("xlabel", e["param"]),
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["label"], r["seeds"], f(r["Q_droo_ref"], 1e-6), f(r["Q_opt"], 1e-6),
                f(r["Q_edge"], 1e-6), f(r["Q_local"], 1e-6), f(r["norm_rate"], 1, 4),
                f(r["offload_share"], 100, 0) + "%", f(r["cpu_per_frame"], 1e3, 2),
                r["ref_method"]))
        lines.append("")
    path = out / "results" / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_all(cfg, out):
    out = Path(out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    base_runs = plot_baseline(out, fig_dir)
    exps = cfg.get("experiment", [])
    tables = {}
    for e in exps:
        tables[e["name"]] = plot_experiment(out, e, fig_dir)
    plot_overview(tables, exps, fig_dir, "rate")
    plot_overview(tables, exps, fig_dir, "droo")
    write_summary(out, base_runs, tables, exps)
