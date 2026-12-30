#!/usr/bin/env python3
"""Simplified matplotlib fallback for Fig 1.

Output: paper/figs/fig1_method_overview.pdf (block diagram + formulas + arrows)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))
import _helpers as H


def main():
    plt = H.setup_matplotlib(font_size=10)
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt2
    import numpy as np

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5)
    ax.set_aspect("equal"); ax.axis("off")

    # === Left: Backbone + Fisher ===
    bx = mp.FancyBboxPatch((0.3, 0.3), 3.2, 4.4, boxstyle="round,pad=0.05",
                           ec="#4a90c2", fc="#eef4fb", lw=1.2)
    ax.add_patch(bx)
    ax.text(1.9, 4.45, "Pre-trained Backbone\n(GPT-2 / Llama3)",
            ha="center", va="center", fontsize=9, fontweight="bold")
    # 6 layer blocks
    for i, y in enumerate([3.6, 3.0, 2.4, 1.8, 1.2, 0.6]):
        c = "#5b9bd5" if i == 2 else "#cce0f4"
        ax.add_patch(mp.Rectangle((0.6, y), 1.0, 0.4, ec="#4a90c2", fc=c, lw=0.8))
        ax.text(1.1, y + 0.2, f"L{i+1}" if i < 5 else "L_N",
                ha="center", va="center", fontsize=7)
    # W heatmap
    np.random.seed(42)
    Wh = np.random.randn(8, 8)
    ax.imshow(Wh, cmap="Greys", extent=[1.9, 3.3, 2.3, 3.7], aspect="auto", alpha=0.9)
    ax.text(2.6, 3.85, "W (c_attn)", ha="center", fontsize=7, style="italic")
    # Fisher heatmap
    Fh = np.abs(np.random.randn(8, 8)) ** 1.5
    ax.imshow(Fh, cmap="Oranges", extent=[1.9, 3.3, 0.5, 1.9], aspect="auto", alpha=0.9)
    ax.text(2.6, 2.05, "Fisher I(W)", ha="center", fontsize=7, style="italic")

    # === Middle: Heuristic Search ===
    bx2 = mp.FancyBboxPatch((4.0, 0.3), 4.5, 4.4, boxstyle="round,pad=0.05",
                            ec="#d62728", fc="#fdecec", lw=1.2)
    ax.add_patch(bx2)
    ax.text(6.25, 4.45, "Heuristic Frequency Selection",
            ha="center", va="center", fontsize=9, fontweight="bold")
    for i, (label, x) in enumerate(zip(["CS", "PSO", "GA-SA"], [4.6, 5.95, 7.3])):
        ax.add_patch(mp.Rectangle((x, 3.2), 1.1, 0.7, ec="#c0392b",
                                  fc="#ffd6d6", lw=1))
        ax.text(x + 0.55, 3.55, label, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.annotate("", xy=(x + 0.55, 2.8), xytext=(x + 0.55, 3.15),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1))
    # frequency grid box
    ax.add_patch(mp.FancyBboxPatch((4.6, 0.7), 3.3, 2.0, boxstyle="round,pad=0.04",
                                    ec="#d62728", fc="white", lw=1))
    ax.text(6.25, 2.55, r"Frequency indices $S = \{(u_i, v_i)\}_{i=1}^{n_{\rm freq}}$",
            ha="center", fontsize=8)
    # 8x8 grid + red dots
    for i in range(8):
        for j in range(8):
            cx = 4.8 + j * 0.38; cy = 0.95 + i * 0.18
            ax.plot(cx, cy, "s", color="#eaeaea", ms=4)
    rng = np.random.default_rng(0)
    for _ in range(12):
        i, j = int(rng.integers(0, 8)), int(rng.integers(0, 8))
        cx = 4.8 + j * 0.38; cy = 0.95 + i * 0.18
        ax.plot(cx, cy, "o", color="#d62728", ms=6)

    # === Right: DeltaW Reconstruction ===
    bx3 = mp.FancyBboxPatch((9.0, 0.3), 3.7, 4.4, boxstyle="round,pad=0.05",
                            ec="#ff9f40", fc="#fff3e6", lw=1.2)
    ax.add_patch(bx3)
    ax.text(10.85, 4.45, r"$\Delta W$ Reconstruction",
            ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(10.85, 3.75, r"$\Delta W = \alpha \cdot \mathrm{iFFT2}(\mathrm{Spectrum}(S, \theta))$",
            ha="center", va="center", fontsize=10)
    # DeltaW heatmap (concentrated at low frequencies)
    dW = np.zeros((8, 8))
    dW[:3, :3] = np.random.rand(3, 3) * 2
    ax.imshow(dW, cmap="RdBu_r", extent=[9.3, 10.3, 1.7, 2.7], aspect="auto")
    ax.text(9.8, 2.85, r"$\Delta W$", ha="center", fontsize=8)
    ax.text(10.5, 2.2, "+", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.imshow(Wh, cmap="Greys", extent=[10.7, 11.7, 1.7, 2.7], aspect="auto", alpha=0.9)
    ax.text(11.2, 2.85, r"$W$", ha="center", fontsize=8)
    ax.text(11.9, 2.2, "=", ha="center", va="center", fontsize=14, fontweight="bold")
    Wp = Wh + dW
    ax.imshow(Wp, cmap="Greys", extent=[12.0, 12.6, 1.7, 2.7], aspect="auto", alpha=0.9)
    ax.text(12.3, 2.85, r"$W'$", ha="center", fontsize=8)

    # Large connecting arrows
    for x0, x1 in [(3.3, 4.0), (7.9, 9.0)]:
        ax.annotate("", xy=(x1, 2.5), xytext=(x0, 2.5),
                    arrowprops=dict(arrowstyle="->", color="#666", lw=2))
    # Loop arrow: from W' on the right back to the left column (dashed)
    ax.annotate("", xy=(1.6, 2.7), xytext=(12.5, 0.6),
                arrowprops=dict(arrowstyle="->", color="#888", lw=1.2,
                                connectionstyle="arc3,rad=-0.35", linestyle="dashed"))
    ax.text(7, 0.15, "(adapter integration loop)",
            ha="center", fontsize=7, color="#888", style="italic")

    plt.tight_layout()
    H.save_fig(fig, "fig1_method_overview")
    plt.close(fig)
    print("[fig1-fallback] OK")


if __name__ == "__main__":
    main()
