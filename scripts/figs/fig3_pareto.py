#!/usr/bin/env python3
"""Fig 3: Pareto scatter of BLEU vs. trainable_params (log) vs. runtime (bubble size)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))
import _helpers as H


def main():
    plt = H.setup_matplotlib(font_size=10)
    rows = H.load_aggregated()

    # Main table of GPT-2 and the Llama setting only
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    titles = ["GPT-2 Medium (webnlg)", "Llama3-8B (alpaca)"]

    for ax_idx, (cfg, task, ax, title) in enumerate(
        [("v3uni", "webnlg", axes[0], titles[0]),
         ("llama3", "alpaca", axes[1], titles[1])]):
        ax.set_xscale("log")
        ax.set_xlabel("Trainable Params (log scale)")
        ax.set_ylabel("BLEU")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)

        plotted = False
        for r in rows:
            if r["config_label"] != cfg: continue
            if r["task"] != task: continue
            if r["BLEU"] is None or r["BLEU"] < 0.5: continue
            if r["trainable_params"] is None: continue
            method = r["method"]
            color = H.COLORS.get(method, "#888")
            marker = H.MARKERS.get(method, "o")
            size = max(40, min(400, (r["time_min"] or 30) * 4))  # Bubble size follows the runtime
            ax.scatter(r["trainable_params"], r["BLEU"],
                       s=size, c=color, marker=marker,
                       alpha=0.7, edgecolors='black', linewidth=0.6,
                       label=method)
            ax.annotate(method.replace("heufouft_", "HF-").replace("_", "-"),
                        (r["trainable_params"], r["BLEU"]),
                        textcoords="offset points", xytext=(5, 3),
                        fontsize=7, alpha=0.8)
            plotted = True

        if not plotted:
            ax.text(0.5, 0.5, "(no data yet)", transform=ax.transAxes,
                    ha="center", va="center", color="gray")

    plt.suptitle("Fig 3: BLEU vs Trainable Params Pareto "
                 "(bubble size = GPU runtime in min)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    H.save_fig(fig, "fig3_pareto")
    plt.close(fig)


if __name__ == "__main__":
    main()
