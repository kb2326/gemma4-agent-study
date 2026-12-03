"""Figures for the Medium article. Every number comes from the experiment plan (see docs/articles/sources.md).

Run with any Python that has matplotlib:  python docs/articles/make_figures.py
Writes PNGs to docs/articles/img/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "img"
OUT.mkdir(exist_ok=True)

# Validated palette (dataviz reference, light mode): slot 1 blue, slot 2 orange; neutral grays for context.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#eeeeee"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Figure 1: every experiment's change in bugs solved (of 30) against the measured noise band.
big = [("Output cap 16k→8k (kept: crashes 1-4 → 0)", 0, True), ("Thinking budget 2,048", 1, False),
       ("Prompt rewrite v2", 2, False), ("Prompt rewrite v2.1", 1, False),
       ("Helper agent finds the file first", -3, False), ("Told the right files (test)", 1, False),
       ("8 min / 28 calls (kept)", 1, True), ("Graph tools removed (kept)", -1, True),
       ("Placeholder adapter removed (kept)", 2, True), ("Earlier thinking stripped", -7, False)]
small = [("Prompt rule", 0), ("Checker helper", -2), ("Adapter, public data", 1),
         ("Thinking budget 8,192", -1), ("Thinking off", -1)]
rows = [(f"31B · {n}", v, kept) for n, v, kept in big] + [(f"E4B · {n}", v, False) for n, v in small]
fig, ax = plt.subplots(figsize=(9, 7.2))
ax.axvspan(-3, 3, color=BAND, zorder=0)
ax.text(0, len(rows) - 0.35, "noise band: identical runs differ by ~3 bugs", ha="center", va="bottom",
        color=TEXT2, fontsize=10)
ax.axvline(0, color="#bbbbbb", lw=1, zorder=1)
for i, (name, v, kept) in enumerate(reversed(rows)):
    ax.plot([0, v], [i, i], color=BLUE if name.startswith("31B") else ORANGE, lw=2, zorder=2)
    ax.scatter([v], [i], s=70, color=BLUE if name.startswith("31B") else ORANGE, zorder=3,
               edgecolor="white", linewidth=2)
    ax.text(v + (0.35 if v >= 0 else -0.35), i, f"{v:+d}", va="center",
            ha="left" if v >= 0 else "right", fontsize=10, color=TEXT)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10)
ax.set_xlim(-8.5, 4.5)
ax.set_ylim(-0.7, len(rows) + 0.4)
ax.set_xlabel("Change in bugs solved vs its reference run (out of 30)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.suptitle("Almost every change landed inside the noise", x=0.01, y=0.99, ha="left", fontsize=15,
             fontweight="bold")
fig.text(0.01, 0.935, "Blue: big model (31B). Orange: small model (E4B). One run per setting.",
         color=TEXT2, fontsize=10)
save(fig, "fig1_noise.png")

# Figure 2: the matched-data adapter, two panels, one measure each (no dual axis).
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
labels = ["Plain E4B", "Adapter\n(full strength)", "Adapter\n(half strength)"]
secs = [6.5, 14.7, 14.3]
cols = [BLUE, ORANGE, ORANGE]
b = a1.bar(labels, secs, color=cols, width=0.55)
for r, v in zip(b, secs):
    a1.text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:g} s", ha="center", fontsize=11)
a1.set_title("Seconds per step", loc="left", fontsize=12, fontweight="bold")
a1.set_ylim(0, 17)
toks = [300, 512, 933, 941]
tl = ["Big model\n(the teacher)", "Plain E4B", "Adapter\n(full)", "Adapter\n(half)"]
b = a2.bar(tl, toks, color=["#9c9c9c", BLUE, ORANGE, ORANGE], width=0.55)
for r, v, t in zip(b, toks, ["~254-341", "512", "933", "941"]):
    a2.text(r.get_x() + r.get_width() / 2, v + 15, t, ha="center", fontsize=11)
a2.set_title("Output tokens per step", loc="left", fontsize=12, fontweight="bold")
a2.set_ylim(0, 1080)
for a in (a1, a2):
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.tick_params(axis="x", labelsize=10)
fig.suptitle("The trained adapter made the small model slower and wordier, not like its teacher",
             x=0.0, ha="left", fontsize=14, fontweight="bold", y=1.04)
fig.text(0.0, 0.955, "Speed check on 8 bugs: 6 of 8 attempts hit a time or tool limit at both strengths, 0 for plain E4B.",
         color=TEXT2, fontsize=10)
fig.tight_layout()
save(fig, "fig2_adapter.png")

# Figure 3: solves per run vs bugs solved at least once.
fig, ax = plt.subplots(figsize=(8.5, 4.4))
names = ["Plain", "Prompt\nrule", "Checker\nhelper", "Thinking\n8,192", "Thinking\noff", "Solved at least\nonce (any run)"]
vals = [5, 5, 3, 4, 4, 10]
b = ax.bar(names, vals, color=[BLUE] * 5 + [ORANGE], width=0.6)
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.2, str(v), ha="center", fontsize=12)
ax.set_ylim(0, 11.5)
ax.set_ylabel("Bugs solved (out of 30)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="x", labelsize=10)
ax.set_title("Each run solved 3-5 bugs, but 10 different bugs were solved at least once", loc="left",
             fontsize=14, fontweight="bold", pad=24)
fig.text(0.0, 0.905, "Small model (E4B), five runs on the same 30 practice bugs. The runs used different settings.",
         color=TEXT2, fontsize=10)
save(fig, "fig3_picking.png")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
