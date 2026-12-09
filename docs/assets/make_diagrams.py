"""Diagram-as-code for the bracket optimizer pipeline (Matplotlib).

Run:  python docs/assets/make_diagrams.py  ->  writes Bracket_Pipeline.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK = "#1b2f45"
MUTED = "#3f4c5e"
LINE = "#5b677a"
FILL = {
    "tool": "#deeaf4",
    "data": "#dfefe4",
    "outside": "#f8e9cb",
}


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.text(0.4, h - 0.5, title, fontsize=22, fontweight="bold", color=INK, ha="left", va="center")
    return fig, ax


def box(ax, x0, y0, x1, y1, title, body, kind, dashed=False):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0,rounding_size=0.14",
        fc=FILL[kind], ec=INK, lw=2, ls=(0, (5, 3)) if dashed else "-", zorder=2))
    ax.text(x0 + 0.22, y1 - 0.22, title, fontsize=15, fontweight="bold", color=INK,
            ha="left", va="top", zorder=3)
    ax.text(x0 + 0.22, y1 - 0.68, body, fontsize=12, color=MUTED, ha="left", va="top",
            linespacing=1.35, zorder=3)


def arrow(ax, start, end, label=None, side="above", label_at=0.5, gap=0.12):
    """Draw an arrow; its label sits right against the line on the given side."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=20,
                                 lw=2.2, color=LINE, shrinkA=0, shrinkB=0, zorder=1))
    if label:
        lx = start[0] + (end[0] - start[0]) * label_at
        ly = start[1] + (end[1] - start[1]) * label_at
        dx, dy, ha, va = {
            "above": (0, gap, "center", "bottom"),
            "below": (0, -gap, "center", "top"),
            "right": (gap, 0, "left", "center"),
            "left": (-gap, 0, "right", "center"),
        }[side]
        ax.text(lx + dx, ly + dy, label, fontsize=12, color=INK, ha=ha, va=va,
                linespacing=1.25, zorder=4)


# Four columns, 3.4 wide with 2.0 gaps.
C1, C2, C3, C4 = (0.4, 3.8), (5.8, 9.2), (11.2, 14.6), (16.6, 20.0)


def pipeline():
    fig, ax = canvas(20.4, 10.4, "How the bracket optimizer picks a bracket")

    top = (6.3, 8.8)
    mid = (2.9, 5.4)
    bar = (0.6, 1.8)

    inputs = (C1[0], top[0], C1[1], top[1])
    ingest = (C2[0], top[0], C2[1], top[1])
    features = (C3[0], top[0], C3[1], top[1])
    model = (C4[0], top[0], C4[1], top[1])
    blend = (C4[0], mid[0], C4[1], mid[1])
    simulate = (C3[0], mid[0], C3[1], mid[1])
    candidates = (C2[0], mid[0], C2[1], mid[1])
    pool = (C1[0], mid[0], C1[1], mid[1])

    box(ax, *inputs, "Inputs you supply",
        "Not included.\nKaggle game history,\nyour bracket CSV,\npublic pick rates.\nOptional: stats, odds",
        "outside", dashed=True)
    box(ax, *ingest, "Ingest + crosswalk",
        "src/ingest\nLoads each source and\ngives every team one\nID across all of them", "tool")
    box(ax, *features, "Matchup features",
        "src/features\nPregame stat gaps for\nevery possible pair of\nteams in the field", "tool")
    box(ax, *model, "Logistic model",
        "src/models\nTrained on 4,502 past\ngames, tested on 668.\nWin odds per game", "tool")
    box(ax, *blend, "Market blend",
        "Optional. Mixes in\nbetting odds: 70%\nmarket, 30% model", "tool", dashed=True)
    box(ax, *simulate, "Simulate",
        "src/sim\nPlays the tournament\n50,000 times: each\nteam's odds by round", "tool")
    box(ax, *candidates, "Candidate brackets",
        "Builds brackets in\nseveral styles, from\nsafe to contrarian", "tool")
    box(ax, *pool, "Pool evaluation",
        "Plays each bracket in\na simulated pool of\nyour size: payout and\nchance of 1st place", "tool")

    ax.add_patch(FancyBboxPatch((C1[0], bar[0]), C4[1] - C1[0], bar[1] - bar[0],
                                boxstyle="round,pad=0,rounding_size=0.14",
                                fc=FILL["data"], ec=INK, lw=2, zorder=2))
    mid_y = (bar[0] + bar[1]) / 2
    ax.text(C1[0] + 0.22, mid_y, "DuckDB  (data/march_madness.duckdb)", fontsize=15,
            fontweight="bold", color=INK, ha="left", va="center", zorder=3)
    ax.text(9.6, mid_y, "Every step saves its results here, and the next step reads them back.",
            fontsize=12, color=MUTED, ha="left", va="center", zorder=3)

    r1 = 7.55
    arrow(ax, (inputs[2], r1), (ingest[0], r1), "CSV files\nand APIs")
    arrow(ax, (ingest[2], r1), (features[0], r1), "team stats")
    arrow(ax, (features[2], r1), (model[0], r1), "features")
    arrow(ax, (18.3, model[1]), (18.3, blend[3]), "game odds", side="left")
    r2 = 4.15
    arrow(ax, (blend[0], r2), (simulate[2], r2), "game odds")
    arrow(ax, (simulate[0], r2), (candidates[2], r2), "round-by-\nround odds")
    arrow(ax, (candidates[0], r2), (pool[2], r2), "brackets")

    fig.savefig(OUT / "Bracket_Pipeline.png", dpi=120, facecolor="white",
                bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    print("wrote Bracket_Pipeline.png")
