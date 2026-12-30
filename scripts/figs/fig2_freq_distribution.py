#!/usr/bin/env python3
"""Fig 2: visualization of the frequency distribution (task x strategy grid + Jaccard similarity matrix).

Input: results/<run_id>/selected_indices.pt  (dict[layer_name -> LongTensor[2, n_freq]])
Output:
  - paper/figs/fig2_freq_distribution.pdf  (grid scatter plot)
  - paper/tables/tab_a1_jaccard.tex       (Jaccard similarity appendix table)
"""
from __future__ import annotations
import glob, re, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))

import _helpers as H


def parse_run(run_dir: str):
    """Extract (task, method, search_kind, config_label) from a run_dir name."""
    name = Path(run_dir).name
    # Strip the prefixes SOTA3_ / U3_ / SMOKE_ / PA_ / SOTA_
    rid = name
    for p in ("SOTA3_", "U3_", "SMOKE_", "PA_", "SOTA_"):
        if rid.startswith(p):
            rid = rid[len(p):]; break
    parts = rid.split("__")[0].split("_")
    # gpt2_medium_<task>_<method...>_seedXX
    if len(parts) < 4: return None
    task = parts[2]
    seed_idx = next((i for i, t in enumerate(parts) if t.startswith("seed")), -1)
    if seed_idx < 4: return None
    method_full = "_".join(parts[3:seed_idx])
    sk = method_full[len("heufouft_"):] if method_full.startswith("heufouft_") else None
    return task, method_full, sk, name


def load_indices(pt_path):
    import torch
    try:
        return torch.load(pt_path, weights_only=True, map_location="cpu")
    except Exception as e:
        print(f"[skip] {pt_path}: {e}")
        return None


def collect_all():
    """Return {(task, method): list of [(layer_name, u_arr, v_arr), ...]}"""
    data = defaultdict(list)
    for pt in glob.glob(str(ROOT / "results" / "*" / "selected_indices.pt")):
        rd = Path(pt).parent
        info = parse_run(str(rd))
        if info is None: continue
        task, method, sk, run_name = info
        idx_dict = load_indices(pt)
        if idx_dict is None: continue
        layers = []
        for layer_name, t in idx_dict.items():
            if not hasattr(t, "shape") or len(t.shape) != 2: continue
            layers.append((layer_name, t[0].numpy(), t[1].numpy()))
        data[(task, method)].append((run_name, layers))
    return data


def jaccard(a: set, b: set) -> float:
    if not a and not b: return 1.0
    return len(a & b) / max(1, len(a | b))


def to_index_set(layers):
    """[(layer_name, u_arr, v_arr)] -> set[(layer, u, v)]"""
    s = set()
    for ln, u, v in layers:
        for ui, vi in zip(u, v):
            s.add((ln, int(ui), int(vi)))
    return s


def main():
    plt = H.setup_matplotlib(font_size=9)
    import numpy as np

    data = collect_all()
    print(f"[info] collected {len(data)} (task, method) groups")
    if not data:
        print("[err] no selected_indices.pt found")
        return

    # Rows = strategies, columns = tasks
    strategies = ["heufouft_pso", "heufouft_ga_sa", "heufouft_cs",
                  "vanilla_fourierft", "random_uniform", "gaussian_bandpass"]
    tasks = ["webnlg", "dart", "e2e"]

    # Missing data is left blank
    fig, axes = plt.subplots(len(strategies), len(tasks),
                              figsize=(3.2 * len(tasks), 2.2 * len(strategies)),
                              squeeze=False)
    for r, strat in enumerate(strategies):
        for c, task in enumerate(tasks):
            ax = axes[r, c]
            entries = data.get((task, strat), [])
            if not entries:
                ax.text(0.5, 0.5, "(no data)", ha="center", va="center",
                        fontsize=8, color="gray", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            run_name, layers = entries[0]
            # Overlay the frequencies of all layers
            all_u, all_v = [], []
            for ln, u, v in layers:
                all_u.extend(u.tolist()); all_v.extend(v.tolist())
            ax.scatter(all_v, all_u, s=2, alpha=0.4,
                       c=H.COLORS.get(strat, "#888"), edgecolors='none')
            # Titles (top row + left column only)
            if r == 0:
                ax.set_title(task, fontsize=10, fontweight='bold')
            if c == 0:
                ax.set_ylabel(strat.replace("heufouft_", "HF-"), fontsize=8)
            ax.set_xlim(0, None); ax.set_ylim(0, None)
            ax.grid(True, alpha=0.2, linewidth=0.3)

    plt.suptitle("Fig 2: Selected frequency points (u, v) "
                 "per task × strategy",
                 fontsize=11, y=1.005)
    plt.tight_layout()
    H.save_fig(fig, "fig2_freq_distribution")
    plt.close(fig)

    # === Jaccard similarity matrix (appendix table A1) ===
    print("\n[jaccard] computing Jaccard on webnlg ...")
    sets = {}
    for strat in strategies:
        entries = data.get(("webnlg", strat), [])
        if not entries: continue
        sets[strat] = to_index_set(entries[0][1])

    if not sets:
        print("[warn] no webnlg data; skip Jaccard matrix")
        return

    keys = list(sets.keys())
    n = len(keys)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i][j] = jaccard(sets[keys[i]], sets[keys[j]])

    # Write the LaTeX appendix table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Jaccard similarity of selected frequency points across "
        r"strategies on \textsc{webnlg} (single seed). "
        r"PSO/GA-SA/CS collapse to identical solutions (Jaccard = 1.0).}",
        r"\label{tab:jaccard}",
        r"\small",
        r"\begin{tabular}{l" + "r" * n + "}",
        r"\toprule",
        " & " + " & ".join(k.replace("_", r"\_") for k in keys) + r" \\",
        r"\midrule",
    ]
    for i, ki in enumerate(keys):
        row = [ki.replace("_", r"\_")] + [f"{M[i][j]:.3f}" for j in range(n)]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    H.write_latex_table("\n".join(lines), "tab_a1_jaccard")

    print(f"\n[Jaccard matrix on webnlg]")
    print("  " + "  ".join(f"{k:>22}" for k in keys))
    for i, ki in enumerate(keys):
        print(f"  {ki:>22}  " + "  ".join(f"{M[i][j]:>22.3f}" for j in range(n)))


if __name__ == "__main__":
    main()
