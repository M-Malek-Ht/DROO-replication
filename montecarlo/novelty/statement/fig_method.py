import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Serif"
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.set_xlim(0, 110); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333", lw=1.1))
    ax.text(x + w/2, y + h - 2.6, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w/2, y + h - 7.2, "\n".join(lines), ha="center", va="top", fontsize=8.8, linespacing=1.35)
def arrow(x1, y1, x2, y2, text=None, dy=1.4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, lw=1.2, color="#333333", ls=ls))
    if text: ax.text((x1+x2)/2, (y1+y2)/2 + dy, text, ha="center", va="bottom", fontsize=8.3, style="italic")
# decision path (top row)
box(1, 25, 17, 18, "State", ["channel gains h", "weights w", "server speed f_s,", "task size L"], "#eef2f7")
box(24, 25, 22, 18, "Set-based actor", ["self-attention over", "devices (permutation-", "equivariant)", "outputs: device ranking", "+ number to offload k"], "#dbe7f5")
box(52, 25, 19, 18, "Ranked candidates", ["top-k sets for", "k-1, k, k+1", "(K = 3 instead", "of K = N)"], "#dbe7f5")
box(77, 25, 18, 18, "Critic: (P2) solver", ["exact convex", "time and energy", "allocation; picks", "best candidate"], "#e7f2e4")
ax.text(102.5, 34, "action\nx*_t", ha="center", va="center", fontsize=10, weight="bold")
arrow(18.6, 34, 23.4, 34); arrow(46.6, 34, 51.4, 34); arrow(71.6, 34, 76.4, 34); arrow(95.6, 34, 99.5, 34)
# training path (bottom row)
box(52, 2, 19, 15, "Swap-search teacher", ["on a fraction p of", "frames: every flip and", "swap of x*_t, scored", "by the same solver"], "#fbe9d7")
box(24, 2, 22, 15, "Replay memory", ["(state, improved label)", "trained with a ranking", "loss + a count loss"], "#f3f3f3")
arrow(86, 24.4, 71.6, 12, "x*_t", dy=0.6)
arrow(51.4, 9.5, 46.6, 9.5)
arrow(35, 17.6, 35, 24.4); ax.text(36.2, 21, "train", ha="left", va="center", fontsize=8.3, style="italic")
ax.text(1.5, 9.5, "Decision path (every frame):\nmilliseconds, K = 3 candidates\n\nTraining path (fraction p of\nframes, p decays over time)", fontsize=8.6, va="center", color="#333333")
fig.tight_layout()
fig.savefig("fig_method.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
