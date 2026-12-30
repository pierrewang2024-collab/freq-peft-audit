#!/usr/bin/env python3
"""Fig 4: convergence of the cumulative-best fitness of the searchers."""
import json, glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))
import _helpers as H


def best_so_far(history):
    """Extract the cumulative-best sequence (fitness maximization) from a history list."""
    if not history: return []
    best = float("-inf")
    out = []
    for h in history:
        f = h.get("best_so_far") if isinstance(h, dict) else None
        if f is None:
            f = h.get("fitness") if isinstance(h, dict) else float(h)
        if f > best: best = f
        out.append(best)
    return out


def main():
    plt = H.setup_matplotlib(font_size=10)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    plotted_any = False
    for kind, color in [("pso", "#d62728"),
                         ("ga_sa", "#e74c3c"),
                         ("cs", "#c0392b")]:
        # Take the most recent run
        cands = sorted(glob.glob(str(ROOT / "results" /
            f"SOTA3_gpt2_medium_webnlg_heufouft_{kind}_seed*")))
        if not cands: continue
        sh = Path(cands[-1]) / "search_history.json"
        if not sh.exists(): continue
        try: hist = json.load(open(sh)).get("history", [])
        except Exception: continue
        bsf = best_so_far(hist)
        if not bsf: continue
        ax.plot(range(1, len(bsf) + 1), bsf,
                marker="o", markersize=4, label=f"{kind.upper()}",
                color=color, linewidth=1.5)
        plotted_any = True

    # Baseline horizontal line (random-init fitness ≈ -2.4)
    ax.axhline(-2.4, ls=":", color="gray", lw=1,
               label="Random uniform init (mean)")
    ax.set_xlabel("Fitness evaluation index")
    ax.set_ylabel(r"Cumulative-best fitness ($-\mathrm{CE}_\mathrm{val}$)")
    ax.set_title("Fig 4: Searcher convergence on WebNLG SOTA-v3", fontsize=11)
    ax.grid(True, alpha=0.3)
    if plotted_any:
        ax.legend(loc="lower right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "(no SOTA-v3 search_history.json found)",
                transform=ax.transAxes, ha="center", va="center", color="gray")

    plt.tight_layout()
    H.save_fig(fig, "fig4_search_convergence")
    plt.close(fig)


if __name__ == "__main__":
    main()
