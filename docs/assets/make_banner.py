"""Draws the README banner (docs/assets/Bracket_Banner.png) with Matplotlib.

The mark is a small bracket: four entries narrow to two, then to one pick.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "Bracket_Banner.png"

INK = "#1b2f45"
SLATE = "#4f6d8f"
MUTED = "#4a5868"
LINE = "#7fa6c9"
PICK = "#e2c07f"
BG = "#f6f8fb"

W, H = 16, 4
fig, ax = plt.subplots(figsize=(W, H))
fig.patch.set_facecolor(BG)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

kw = dict(color=LINE, lw=4.5, solid_capstyle="round")
ys = [3.2, 2.5, 1.5, 0.8]
x0, x1, x2, x3 = 0.9, 1.7, 2.4, 3.0
for y in ys:
    ax.plot([x0, x1], [y, y], **kw)
for a, b in ((ys[0], ys[1]), (ys[2], ys[3])):
    ax.plot([x1, x1], [a, b], **kw)
    ax.plot([x1, x2], [(a + b) / 2] * 2, **kw)
mid_top, mid_bot = (ys[0] + ys[1]) / 2, (ys[2] + ys[3]) / 2
ax.plot([x2, x2], [mid_top, mid_bot], **kw)
ax.plot([x2, x3], [2.0, 2.0], color=PICK, lw=6, solid_capstyle="round")
ax.scatter([x3 + 0.05], [2.0], s=260, color=PICK, edgecolor=INK, linewidth=2, zorder=3)

first = ax.text(3.75, 2.32, "Bracket", fontsize=58, fontweight="bold", color=INK, ha="left", va="center")
fig.canvas.draw()
right_edge = ax.transData.inverted().transform(first.get_window_extent().get_points())[1][0]
ax.text(right_edge + 0.25, 2.32, "Optimizer", fontsize=58, fontweight="bold", color=SLATE,
        ha="left", va="center")
ax.text(3.8, 1.15, "Pick the bracket most likely to win your pool",
        fontsize=21, color=MUTED, ha="left", va="center")

fig.savefig(OUT, dpi=100, facecolor=BG)
print("wrote", OUT)
