"""
summarize.py - table and figure from novelty/results (see diagnose.py).

    python montecarlo/novelty/summarize.py
Writes novelty/summary.md and novelty/figures/diagnosis.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diagnose import SETTINGS, VARIANTS   # noqa: E402

KEYS = ["norm_rate", "norm_rate_p5", "share_hit", "share_search",
        "share_ranking", "share_prior_ok", "mean_within_1pct", "mean_k_opt",
        "mean_k_droo", "mean_candidates", "cpu_per_frame", "share_beats_cd"]


def load():
    data = {}
    for s in SETTINGS:
        for v in VARIANTS:
            runs = [json.loads(f.read_text())["summary"]
                    for f in sorted((HERE / "results" / s / v).glob("seed*.json"))]
            if runs:
                data[s, v] = runs
    return data


def ms(runs, k):
    x = np.array([r.get(k, np.nan) for r in runs], dtype=float)
    return x.mean(), x.std()


def main():
    data = load()
    lines = ["# Why DROO misses with a shared, limited edge server",
             "",
             "Mean ± std over seeds (N = 10, one AP, K = N, 10,000 frames; "
             "300 evaluation frames from the last 2,000, each checked against "
             "all 1,024 actions). A miss is any frame more than 0.01% below "
             "the optimum.",
             "",
             "| setting | variant | seeds | DROO/opt | 5th pct | hits | "
             "search misses | ranking misses | prior top-k ok | actions within 1% "
             "| k opt | k chosen | candidates | ms/frame |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for v in VARIANTS:
            if (s, v) not in data:
                continue
            r = data[s, v]
            f = {k: ms(r, k) for k in KEYS}
            lines.append(
                "| %s | %s | %d | %.4f ± %.4f | %.3f | %.0f%% | %.0f%% | %.0f%% | "
                "%.0f%% | %.1f | %.2f | %.2f | %.1f | %.1f |" % (
                    s, v, len(r), *f["norm_rate"], f["norm_rate_p5"][0],
                    100 * f["share_hit"][0], 100 * f["share_search"][0],
                    100 * f["share_ranking"][0], 100 * f["share_prior_ok"][0],
                    f["mean_within_1pct"][0], f["mean_k_opt"][0],
                    f["mean_k_droo"][0], f["mean_candidates"][0],
                    1e3 * f["cpu_per_frame"][0]))
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figure ------------------------------------------------------------
    order = [s for s in SETTINGS if (s, "droo") in data and not s.startswith("N30")]
    if not order:
        return
    nice = {"fs_0.05GHz": "server\n0.05 GHz", "fs_0.1GHz": "server\n0.1 GHz",
            "fs_0.2GHz": "server\n0.2 GHz", "L_100kbit": "task\n100 kbit",
            "L_200kbit": "task\n200 kbit", "paper": "paper\n(no limits)"}
    names = {"droo": "DROO (K = N)", "topk": "all top-k of scores",
             "topk+prior": "+ top-k of weight x gain",
             "droo+swap": "DROO + swap search",
             "droo+swap10": "swap on 10% of frames (labels only)"}
    labels = [nice.get(s, s) for s in order]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = np.arange(len(order))
    hit = [ms(data[s, "droo"], "share_hit")[0] for s in order]
    sea = [ms(data[s, "droo"], "share_search")[0] for s in order]
    ran = [ms(data[s, "droo"], "share_ranking")[0] for s in order]
    ax[0].bar(xs, hit, color="#9aa5b1", label="hit (optimal)")
    ax[0].bar(xs, sea, bottom=hit, color="#e3a33b", label="search miss")
    ax[0].bar(xs, ran, bottom=np.add(hit, sea), color="#c8553d",
              label="ranking miss")
    ax[0].set_xticks(xs, labels)
    ax[0].set_ylabel("share of evaluation frames")
    ax[0].set_title("(a) DROO's misses: all ranking, no search misses")
    ax[0].legend(loc="lower left", fontsize=8)
    width = 0.8 / len(VARIANTS)
    colors = {"droo": "#4c72b0", "topk": "#8fb3d9", "topk+prior": "#2a9d55", "droo+swap": "#e07b39", "droo+swap10": "#f2b880"}
    for j, v in enumerate(VARIANTS):
        m = [ms(data[s, v], "norm_rate")[0] if (s, v) in data else np.nan
             for s in order]
        e = [ms(data[s, v], "norm_rate")[1] if (s, v) in data else 0
             for s in order]
        ax[1].bar(xs + (j - 2) * width, m, width, yerr=e, capsize=2,
                  color=colors[v], label=names[v])
    ax[1].set_ylim(0.85, 1.005)
    ax[1].axhline(0.99, color="k", lw=0.6, ls=":")
    ax[1].set_xticks(xs, labels)
    ax[1].set_ylabel("rate / optimum")
    ax[1].set_title("(b) Rate relative to the optimum (mean, std over 5 seeds)")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "diagnosis.png", dpi=150)


if __name__ == "__main__":
    main()
