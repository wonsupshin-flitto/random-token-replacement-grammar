"""Figure 2 of the paper: frequency interaction against NONE at the same step, over training. Reads aggregates/trajectory.json."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "../aggregates/trajectory.json")))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fig_trajectory.pdf")
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
STY = {"replace": (ORANGE, "o", "REPLACE"), "mask": (BLUE, "s", "MASK"), "replace_mark": (AQUA, "D", "REPLACE+MARK")}
x = np.array(d["steps"]) / 1000
fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.8), sharey=True)
for ax, (sz, lab) in zip(axes, [("97m", "97M"), ("287m", "287M"), ("935m", "935M")]):
    R = d["sizes"][sz]
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    for c, (col, mk, name) in STY.items():
        I = np.array(R["I_vs_none"][c])
        for s in I:
            ax.scatter(x, s, s=5, color=col, alpha=0.4, linewidth=0, zorder=2)
        ax.plot(x, I.mean(0), color=col, lw=1.3, marker=mk, ms=2.5, zorder=3, label=name)
    for c, col in (("none", GRAY), ("replace", ORANGE)):
        ms = np.array(R["min_step"][c]) / 1000
        ax.axvspan(ms.min() - 0.15, ms.max() + 0.15, color=col, alpha=0.12, lw=0, zorder=0)
    ax.set_title(lab, fontsize=8, color=INK)
    ax.set_xlabel("Training step (thousands)")
axes[0].set_ylabel("$I$ against NONE (points)")
leg = axes[2].legend(frameon=True, fancybox=False, fontsize=6, loc="lower right", handletextpad=0.2, borderaxespad=0.3)
leg.get_frame().set_edgecolor(MUTED); leg.get_frame().set_linewidth(0.6)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(out)
print("wrote", out)
