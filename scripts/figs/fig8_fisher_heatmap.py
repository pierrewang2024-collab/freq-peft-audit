#!/usr/bin/env python3
# ============================================================================
# File: scripts/figs/fig8_fisher_heatmap.py
# Purpose: paper figure comparing GPT-2-Medium (left) and Llama-3-8B (right): Fisher spectral-energy heatmap
# of a mid-layer attention projection with the top-K selection overlaid, plus a 32×32 zoom into a central region.
# Improvements over the previous version:
# - the stats box moved from bottom-right to top-left, away from the xlabel/colorbar/axis text
# - a bottom row of 32×32 zoom panels (~30x magnification) with the selected frequencies inside the crop overlaid
# - each zoom subplot uses the same percentile color scale as its parent panel, to make clear "what the zoom shows"
# Input: results/figures/fisher_heatmap/{gpt2_medium,llama3_8b}_fisher_heatmap.npy
# and {tag}_selected_indices.npy (produced on the training machine by fig8_fisher_heatmap_probe.py)
# Output: paper/figs/fig8_fisher_heatmap.{pdf,png} (via _helpers.save_fig)
# Usage (locally): python3 scripts/figs/fig8_fisher_heatmap.py
# Dependencies: numpy, matplotlib (no torch needed)
# ============================================================================
"""Figure: Fisher spectral-energy heatmaps of two models with a local zoom."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import ROOT, setup_matplotlib, save_fig  # noqa: E402

DATA_DIR = ROOT / "results" / "figures" / "fisher_heatmap"

PANELS = [
    # Crop choice: the mid-to-high-frequency region of the shifted coordinates (near the symmetric upper-right quadrant,
    # where the densest band of selected points lies, r in [0.5,0.75]), so that the zoom contains both visible structure and top-K selections and
    # shows "energy structure + Fisher selection" together.
    dict(tag="gpt2_medium", title="GPT-2-Medium (layer 12, c_attn)",
         crop_r0=880, crop_c0=620, crop_size=32),
    dict(tag="llama3_8b", title="Llama-3-8B (layer 16, q_proj)",
         crop_r0=2960, crop_c0=2960, crop_size=32),
]
POINT_FC = "#00e5ff"
CROP_COLOR = "#ff00ff"   # frame color of the zoom crop (magenta, distinct from the cyan selection)
POINT_SIZE = 0.6
POINT_ALPHA = 0.5
ZOOM_POINT_SIZE = 18
ZOOM_POINT_EDGE = 0.6
LOW_BAND = 0.25
ZOOM_ZOOM_FACTOR = 30  # approximate effective zoom (full-panel / crop ratio)


def shifted(i: np.ndarray, d: int) -> np.ndarray:
    return (i + d // 2) % d


def main() -> None:
    plt = setup_matplotlib(font_size=9)

    # ---------------- Data loading (once per panel) ----------------
    data = []
    for p in PANELS:
        heat = np.load(DATA_DIR / f"{p['tag']}_fisher_heatmap.npy")
        if heat.size == 0:
            raise RuntimeError(
                f"the heatmap of {p['tag']} is an empty placeholder -- first run the probe on the training machine with "
                f"scripts/figs/fig8_fisher_heatmap_probe.py --model "
                f"{'gpt2' if p['tag']=='gpt2_medium' else 'llama3'} to produce the real data")
        idx = np.load(DATA_DIR / f"{p['tag']}_selected_indices.npy")
        meta = json.loads((DATA_DIR / f"{p['tag']}_meta.json").read_text())
        loge_s = np.fft.fftshift(np.log10(np.maximum(heat, 1e-30)))
        data.append(dict(p=p, heat=heat, loge_s=loge_s, idx=idx, meta=meta))

    # ---------------- Layout: two heatmaps on top + two 32×32 zooms below ----------------
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1.0], hspace=0.42, wspace=0.18)
    ax_heat = [fig.add_subplot(gs[0, i]) for i in range(2)]
    ax_zoom = [fig.add_subplot(gs[1, i]) for i in range(2)]

    # First pass: draw the main heatmaps (keep an image object for the colorbar)
    im_ref = None
    for ax, d in zip(ax_heat, data):
        H, W = d["heat"].shape
        p, idx, meta = d["p"], d["idx"], d["meta"]
        vmin, vmax = np.percentile(d["loge_s"], [0.1, 99.95])
        d["vmin"], d["vmax"] = vmin, vmax

        im = ax.imshow(d["loge_s"], cmap="inferno_r", aspect="auto",
                       vmin=vmin, vmax=vmax, interpolation="nearest",
                       rasterized=True)
        im_ref = im

        ax.axvline(W // 2, color="white", ls="--", lw=0.5, alpha=0.30)
        ax.axhline(H // 2, color="white", ls="--", lw=0.5, alpha=0.30)

        rows = shifted(idx[0].astype(np.int64), H)
        cols = shifted(idx[1].astype(np.int64), W)
        ax.scatter(cols, rows, s=POINT_SIZE, c=POINT_FC, alpha=POINT_ALPHA,
                   linewidths=0, rasterized=True)

        # Mark the zoom crop with a highlighted rectangle in the main plot (same color as the zoom-panel frame)
        from matplotlib.patches import Rectangle
        c0 = p["crop_r0"]; r0 = p["crop_c0"]; cs = p["crop_size"]
        rect = Rectangle((r0 - 0.5, c0 - 0.5), cs, cs, fill=False,
                         edgecolor=CROP_COLOR, lw=1.3, zorder=5)
        ax.add_patch(rect)

        # Radial-distribution statistics of the selected points
        fu = np.minimum(idx[0].astype(np.int64), H - idx[0])
        fv = np.minimum(idx[1].astype(np.int64), W - idx[1])
        r_sel = np.sqrt((fu / (H / 2)) ** 2 + (fv / (W / 2)) ** 2)
        r_sel = np.clip(r_sel / np.sqrt(2), 0.0, 1.0)
        frac_low = float((r_sel < LOW_BAND).mean())
        d["frac_low"] = frac_low

        # Move the stats box to the top-left corner, away from the xlabel / colorbar
        stats = (f"$K$={idx.shape[1]}\n"
                 f"probe match: {meta['topk_overlap_with_saved_indices']:.0%}\n"
                 f"low-band ($r$<{LOW_BAND}): {frac_low:.0%}")
        ax.text(0.02, 0.98, stats, transform=ax.transAxes, ha="left", va="top",
                fontsize=7.0, color="white", linespacing=1.45,
                bbox=dict(facecolor="black", alpha=0.55, pad=3, edgecolor="none"))

        ax.set_title(p["title"], fontsize=9)
        ax.set_xlabel("input-axis frequency", fontsize=8)
        ax.set_ylabel("output-axis frequency", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)

    cb = fig.colorbar(im_ref, ax=ax_heat, fraction=0.046, pad=0.02)
    cb.set_label(r"$\log_{10}$ Fisher energy (per-panel scale)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # Second pass: draw the 32×32 zooms (each inherits the color scale of its parent panel)
    for ax_z, d in zip(ax_zoom, data):
        H, W = d["heat"].shape
        p = d["p"]
        c0 = p["crop_r0"]; r0 = p["crop_c0"]; cs = p["crop_size"]
        crop = d["loge_s"][c0:c0 + cs, r0:r0 + cs]
        ax_z.imshow(crop, cmap="inferno_r", aspect="equal",
                    vmin=d["vmin"], vmax=d["vmax"],
                    interpolation="nearest", rasterized=True)

        # Selected frequencies inside the crop (shifted coordinates) -> local coordinates of the crop
        rows_s = shifted(d["idx"][0].astype(np.int64), H)
        cols_s = shifted(d["idx"][1].astype(np.int64), W)
        in_crop = ((rows_s >= c0) & (rows_s < c0 + cs) &
                   (cols_s >= r0) & (cols_s < r0 + cs))
        n_in = int(in_crop.sum())
        ax_z.scatter(cols_s[in_crop] - r0, rows_s[in_crop] - c0,
                     s=ZOOM_POINT_SIZE, c=POINT_FC, alpha=0.95,
                     edgecolors="white", linewidths=ZOOM_POINT_EDGE,
                     rasterized=True)

        ax_z.set_title(
            f"{cs}×{cs} crop, ~{ZOOM_ZOOM_FACTOR}× effective zoom  "
            f"({n_in} top-$K$ pts inside)",
            fontsize=7.5)
        ax_z.set_xticks(np.linspace(0, cs - 1, 5))
        ax_z.set_yticks(np.linspace(0, cs - 1, 5))
        ax_z.set_xticklabels([f"{int(v)}" for v in np.linspace(r0, r0 + cs - 1, 5)])
        ax_z.set_yticklabels([f"{int(v)}" for v in np.linspace(c0, c0 + cs - 1, 5)])
        ax_z.tick_params(labelsize=6)
        # The zoom-panel frame has the same color (magenta) as the crop rectangle in the main plot, to make the link visible
        for sp in ax_z.spines.values():
            sp.set_edgecolor(CROP_COLOR)
            sp.set_linewidth(1.3)

    fig.suptitle("Fisher spectral energy of weight gradients, with top-$K$ "
                 "selected frequencies (cyan)\n"
                 "Bottom row: 32×32 zoom into a mid-frequency region "
                 "inheriting the parent panel's color scale",
                 fontsize=8.5, y=1.01)

    save_fig(fig, "fig8_fisher_heatmap")
    plt.close(fig)

    for d in data:
        p = d["p"]; H, W = d["heat"].shape
        print(f"[fig8] {p['tag']}: heat {H}x{W}, K={d['idx'].shape[1]}, "
              f"probe match={d['meta']['topk_overlap_with_saved_indices']:.2%}, "
              f"low-band(r<{LOW_BAND})={d['frac_low']:.1%}")


if __name__ == "__main__":
    main()