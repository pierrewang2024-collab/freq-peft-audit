#!/usr/bin/env python3
"""Fig 6: decoding-audit dumbbell plot; the same checkpoints scored under b5/nr2 and greedy b1/nr0.

Relative to the earlier version of this figure:
  - Added the LoRA r1 (lr 5e-4) row: eval-only re-score, b5/nr2 = 29.969±0.191,
    greedy 36.287±0.256 as in the main table (sanity re-score reproduced exactly).
  - Added the LoCA-294K (specmatch, lr 1e-3) row: eval-only re-score,
    greedy = 20.146±0.208, b5/nr2 is the original 19.164±0.381 (sanity re-score reproduced exactly).
  - Removed the vertical LoRA greedy reference line (LoRA now has its own row).
Numbers are identical to tables/tab_decode_audit.tex. Run: python3 analysis/make_fig6_decode_dumbbell.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")

plt.rcParams.update({
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 11,
    "legend.fontsize": 8.8, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "axes.formatter.use_mathtext": False,
})
CLR = {"LoRA": "#1f77b4", "DoRA": "#17becf", "WaveFT": "#d62728", "LoCA": "#9467bd"}

# (label, b5/nr2 mean, sd, b1/nr0 mean, sd, method color); delta is the difference of the two means
DECODE_AUDIT = [
    ("WaveFT-98K",          30.556, 0.321, 38.743, 0.429, "WaveFT"),
    ("LoRA r1 (lr 5e-4)",   29.969, 0.191, 36.287, 0.256, "LoRA"),
    ("DoRA r1 (lr 5e-4)",   29.949, 0.183, 36.206, 0.184, "DoRA"),
    ("DoRA r1 (lr 2e-4)",   26.097, 1.062, 31.563, 4.003, "DoRA"),
    ("DoRA r1 (lr 1e-4)",   21.824, 1.008, 24.188, 1.952, "DoRA"),
    ("LoCA-98K",            20.971, 0.438, 22.957, 1.332, "LoCA"),
    ("LoCA-294K",           19.164, 0.381, 20.146, 0.208, "LoCA"),
]

fig, ax = plt.subplots(figsize=(5.6, 3.5))
ypos = np.arange(len(DECODE_AUDIT))[::-1]
for y, (lab, b_old, sd_old, b_new, sd_new, meth) in zip(ypos, DECODE_AUDIT):
    c = CLR[meth]
    dlt = b_new - b_old
    ax.plot([b_old, b_new], [y, y], color=c, lw=2.2, alpha=0.75, zorder=2, solid_capstyle="round")
    ax.errorbar(b_old, y, xerr=sd_old, fmt="o", color="#7f7f7f", ms=8, mfc="white",
                mew=1.6, capsize=2.5, lw=1.1, zorder=3)
    ax.errorbar(b_new, y, xerr=sd_new, fmt="o", color=c, ms=8, capsize=2.5,
                lw=1.1, mew=1.6, mec="white", zorder=4)
    # Delta is annotated to the right of the greedy point (at the midpoint it would overlap the marker on short rows)
    ax.annotate(f"+{dlt:.2f}", (b_new + sd_new, y), xytext=(9, 0), textcoords="offset points",
                ha="left", va="center", fontsize=9.0, color=c, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
ax.set_yticks(ypos)
ax.set_yticklabels([r[0] for r in DECODE_AUDIT], fontsize=9.2)
ax.set_xlabel("WebNLG BLEU (GPT-2-Medium, 3 seeds)")
ax.set_title("Same checkpoints, two decoding configurations", pad=8)
ax.grid(True, axis="x", alpha=0.22, lw=0.5)
ax.set_xlim(17, 45)
ax.set_ylim(-0.7, max(ypos) + 0.7)
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", mfc="white", mec="#7f7f7f", ms=8, label="beam 5, no-repeat 2"),
    Line2D([], [], marker="o", ls="", color="#333333", ms=8, label="greedy"),
], frameon=False, loc="upper left", fontsize=8.8)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"fig6_decode_dumbbell.{ext}"))
print("saved fig6_decode_dumbbell")
