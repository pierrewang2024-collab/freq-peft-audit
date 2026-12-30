#!/usr/bin/env python3
"""Fig 7: token-level frequency-domain attribution case study (placeholder skeleton).

Requires: (a) trained model checkpoints (lora / heufouft_pso / foura);
      (b) torch + transformers + base GPT-2 medium；
      (c) NPU/GPU。
most checkpoints were discarded by save_strategy="no", so this script outputs a placeholder PDF;
it will be filled with real attributions once a rerun keeps checkpoints.

Logic (to be enabled):
  1. Load the trained lora / heufouft_pso / foura models;
  2. Pick one sample at random from the webnlg test set and compare the three generations;
  3. For the top-3 output tokens, compute the change in output logit when each frequency (heufouft) / each (B,A) row (lora)
     is masked -> attribution heatmap;
  4. Write paper/figs/fig7_token_attribution.pdf.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))
import _helpers as H


def main():
    plt = H.setup_matplotlib(font_size=10)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.text(0.5, 0.5,
            "Fig 7 (placeholder): token-level frequency attribution\n"
            "Requires final-epoch checkpoints; will be regenerated in v3.5.",
            ha="center", va="center", fontsize=11, color="#666")
    ax.axis("off")
    H.save_fig(fig, "fig7_token_attribution")
    plt.close(fig)
    print("[fig7] placeholder generated; populate after v3.5 ckpt-aware re-runs.")


if __name__ == "__main__":
    main()
