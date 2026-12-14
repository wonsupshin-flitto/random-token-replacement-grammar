"""Figures 1 and 3 of the paper.

Figure 1 uses the final-checkpoint means of Table 1 (written below).
Figure 3 reads aggregates/fraction_sweep.json: per-seed position f (Eq. 6), BLiMP change from NONE
and loss reduction for each random fraction s, at 97M and 287M.
Palette: three validated categorical colors.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
AGG = os.path.join(HERE, "../aggregates")
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

F1 = {  # size: {cond: (loss reduction, BLiMP change)}, Table 1
    "97M":  {"replace": (0.865, -2.76), "mask": (0.776, -0.46), "mark": (0.772, 0.29)},
    "287M": {"replace": (0.946, -1.94), "mask": (0.845, 0.37), "mark": (0.828, 0.55)},
    "935M": {"replace": (0.639, -2.85), "mask": (0.627, -0.23), "mark": (0.616, -0.65)},
}
STY = {"replace": (ORANGE, "o", "REPLACE"), "mask": (BLUE, "s", "MASK"), "mark": (AQUA, "D", "REPLACE+MARK")}  # same names as the table labels
fig, ax = plt.subplots(figsize=(3.25, 2.3))
ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
for size, d in F1.items():
    (x0, y0), (x1, y1) = d["replace"], d["mark"]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.7, shrinkA=4, shrinkB=4), zorder=1)
    for c, (g, b) in d.items():
        col, mk, _ = STY[c]
        ax.scatter(g, b, s=26, color=col, marker=mk, edgecolor="#fcfcfb", linewidth=1.0, zorder=3)
    ax.annotate(size, (x0, y0), xytext=(-24 if size == "287M" else 4, -9), textcoords="offset points", fontsize=7, color=MUTED)
for c in STY:
    col, mk, lab = STY[c]
    ax.scatter([], [], s=26, color=col, marker=mk, label=lab)
ax.set_xlabel("validation-loss reduction vs. no augmentation (nats)")
ax.set_ylabel("BLiMP change (points)")
ax.set_ylim(-3.4, 1.9)
ax.set_xlim(0.58, 1.0)
ax.set_yticks([-3, -2, -1, 0, 1])
leg = ax.legend(frameon=True, fancybox=False, fontsize=6.5, loc="upper right", handletextpad=0.2, borderaxespad=0.3)
leg.get_frame().set_edgecolor(MUTED); leg.get_frame().set_linewidth(0.6)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, "fig_loss_vs_grammar.pdf"))

D = json.load(open(os.path.join(AGG, "fraction_sweep.json")))
order = ["mask", "mix9900", "mix9750", "mix9500", "mix8889", "mix075", "mix050", "mix025", "replace"]
labels = ["0", ".01", ".025", ".05", ".11", ".25", ".5", ".75", "1"]
fs = [D["97m"][c]["f"] for c in order]
dbs = [D["97m"][c]["blimp_change"] for c in order]
gains = [D["97m"][c]["loss_reduction"] for c in order]
o287 = list(range(9)); c287 = order
f287 = [D["287m"][c]["f"] for c in c287]
db287 = [D["287m"][c]["blimp_change"] for c in c287]
g287 = [D["287m"][c]["loss_reduction"] for c in c287]
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(6.75, 1.75))
xs = range(len(order))
for k, (ax, ys, y2, yl) in enumerate([(a1, fs, f287, "position $f$"), (a2, dbs, db287, "BLiMP change (points)"), (a3, gains, g287, "loss reduction (nats)")]):
    for i, y in enumerate(ys):
        ax.scatter([i] * 3, y, s=9, color=ORANGE, alpha=0.55, linewidth=0, zorder=2)
    ax.plot(xs, [sum(y) / 3 for y in ys], color=ORANGE, lw=1.4, marker="o", ms=3, zorder=3, label="97M")
    for i, y in zip(o287, y2):
        ax.scatter([i + 0.12] * 3, y, s=9, color=AQUA, alpha=0.55, linewidth=0, zorder=2)
    m2 = [sum(y) / 3 for y in y2]
    ax.plot([i + 0.12 for i in o287], m2, color=AQUA, lw=1.4, marker="D", ms=3, zorder=3, label="287M")
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=5.5, rotation=45)
    ax.set_xlabel("random fraction $s$"); ax.set_ylabel(yl)
leg = a3.legend(frameon=True, fancybox=False, fontsize=6, loc="lower right", handletextpad=0.2, borderaxespad=0.3)
leg.get_frame().set_edgecolor(MUTED); leg.get_frame().set_linewidth(0.6)
a1.axhline(0, color=BLUE, lw=0.7, ls=(0, (2, 2)), zorder=1); a1.axhline(1, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
a1.annotate("MASK", (8.4, 0.02), fontsize=6, color=BLUE, ha="right", va="bottom")
a1.annotate("REPLACE", (0, 1.02), fontsize=6, color=MUTED, ha="left", va="bottom")
a2.axhline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(os.path.join(HERE, "fig_random_fraction.pdf"))
print("ok")
