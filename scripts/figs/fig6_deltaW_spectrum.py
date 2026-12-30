#!/usr/bin/env python3
"""Fig 6: comparison of the spectral structure of DeltaW (4 methods x 3 tasks = 12 panels).

Two input modes:
  - mode A (ideal): load the weights from a trained checkpoint, DeltaW = w_after - w_before, fft2, log-magnitude.
  - mode B (fallback): draw the "frequency-location mask" given by selected_indices.pt as a heatmap
    (i.e. the region where the spectral coefficients concentrate), showing the frequency distribution rather than the true DeltaW spectrum.

  The script detects automatically whether ckpt/ is non-empty; since most runs have an empty ckpt/,
  mode B is used by default; mode A is used automatically once a rerun keeps checkpoints.

Output: paper/figs/fig6_deltaW_spectrum.pdf
"""
from __future__ import annotations
import glob, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))
import _helpers as H


def detect_mode(run_dir: Path) -> str:
    ckpt = run_dir / "ckpt"
    if ckpt.exists() and any(ckpt.iterdir()):
        return "A"
    if (run_dir / "selected_indices.pt").exists():
        return "B"
    return "none"


def parse_run(name: str):
    rid = name
    for p in ("SOTA3_", "U3_", "SMOKE_", "PA_", "SOTA_"):
        if rid.startswith(p):
            rid = rid[len(p):]; break
    parts = rid.split("__")[0].split("_")
    if len(parts) < 4: return None
    task = parts[2]
    seed_idx = next((i for i, t in enumerate(parts) if t.startswith("seed")), -1)
    if seed_idx < 4: return None
    method_full = "_".join(parts[3:seed_idx])
    return task, method_full


def load_run_data(run_dir: Path):
    """Return (task, method, mode, data); data depends on the mode:
       mode A: dict[layer -> ΔW tensor]；
       mode B: dict[layer -> indices LongTensor[2, n_freq]]。"""
    info = parse_run(run_dir.name)
    if info is None: return None
    task, method = info
    mode = detect_mode(run_dir)
    if mode == "A":
        # TODO: load the base and final weights and take the difference
        return None
    if mode == "B":
        import torch
        try:
            d = torch.load(run_dir / "selected_indices.pt", weights_only=True, map_location="cpu")
            return (task, method, "B", d)
        except Exception:
            return None
    return None


def main():
    plt = H.setup_matplotlib(font_size=9)
    import numpy as np

    # Collect one run per (task, method)
    candidates = defaultdict(list)  # (task, method) -> [(prio, run_dir)]
    for d in sorted(ROOT.glob("results/SOTA3_*")) + sorted(ROOT.glob("results/U3_*")):
        if not d.is_dir(): continue
        info = parse_run(d.name)
        if info is None: continue
        task, method = info
        prio = 0 if d.name.startswith("SOTA3_") else 1
        candidates[(task, method)].append((prio, d))
    # Take the lowest-priority (best) run of each group
    selected = {k: sorted(v)[0][1] for k, v in candidates.items()}

    methods = ["heufouft_pso", "vanilla_fourierft", "random_uniform", "lora"]
    tasks = ["webnlg", "dart", "e2e"]

    fig, axes = plt.subplots(len(methods), len(tasks),
                              figsize=(3.0 * len(tasks), 2.5 * len(methods)),
                              squeeze=False)

    GRID = 64  # Resolution of the frequency heatmap

    for r, method in enumerate(methods):
        for c, task in enumerate(tasks):
            ax = axes[r, c]
            rd = selected.get((task, method))
            if rd is None:
                ax.text(0.5, 0.5, "(no run)", ha="center", va="center",
                        fontsize=8, color="gray", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            data = load_run_data(rd)
            if data is None or data[2] == "none":
                ax.text(0.5, 0.5, "(no ckpt/idx)", ha="center", va="center",
                        fontsize=8, color="gray", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            _, _, mode, payload = data

            if mode == "B":
                # mode B: project the indices of all layers onto a GRID x GRID spectral grid
                heat = np.zeros((GRID, GRID), dtype=float)
                for layer_name, t in payload.items():
                    if not hasattr(t, "shape") or len(t.shape) != 2: continue
                    rows = t[0].numpy(); cols = t[1].numpy()
                    rmax = max(rows.max(), 1); cmax = max(cols.max(), 1)
                    ru = ((rows.astype(float) / rmax) * (GRID - 1)).astype(int)
                    cu = ((cols.astype(float) / cmax) * (GRID - 1)).astype(int)
                    for u, v in zip(ru, cu):
                        heat[u, v] += 1
                # log-scale + fftshift (DC centered, as is customary in the paper)
                heat = np.log1p(heat)
                heat = np.fft.fftshift(heat)
                im = ax.imshow(heat, cmap="viridis", aspect="auto", origin="lower")
            elif mode == "A":
                # TODO: load the real DeltaW
                pass

            if r == 0:
                ax.set_title(task, fontsize=10, fontweight='bold')
            if c == 0:
                ax.set_ylabel(method.replace("heufouft_", "HF-").replace("vanilla_", "V-"),
                              fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

    plt.suptitle("Fig 6: Frequency-domain selection density "
                 r"(log-counts on $64{\times}64$ shifted FFT grid)",
                 fontsize=11, y=1.005)
    plt.tight_layout()
    H.save_fig(fig, "fig6_deltaW_spectrum")
    plt.close(fig)
    print(f"[fig6] mode B (indices density). For real ΔW spectrum, re-run with "
          "save_strategy=\"epoch\" + save_total_limit=1 to retain ckpts.")


if __name__ == "__main__":
    main()
