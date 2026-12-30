#!/usr/bin/env python3
# ============================================================================
# File: scripts/figs/fig8_fisher_heatmap_probe.py
# Purpose: export the single-layer empirical-Fisher heatmap for the figure that compares GPT-2 and Llama-3-8B.
# The original training runs saved only selected_indices.pt;
# the energy heatmap itself was never saved, so this script recomputes it with exactly the probe protocol of the original run:
# GPT-2-Medium : transformer.h.12.attn.c_attn, 8 batches x batch size 8  = 64 samples, FP32
# Llama-3-8B   : model.layers.16.self_attn.q_proj, 32 batches x batch size 2 = 64 samples, FP32
# (the protocol mirrors the config_snapshot.json of the corresponding Fisher runs)
# Output: <out_dir>/{tag}_fisher_heatmap.pt / .npy (an [out,in] grid, in the same coordinate system as the FourierFT
# indices) + {tag}_selected_indices.npy (the actual selection of that layer in the original run,
# for the overlay in the figure) + {tag}_meta.json
# Usage (on the training machine):
#   ASCEND_RT_VISIBLE_DEVICES=0 PYTHON_EXEC=/usr/local/bin/python \
#     /usr/local/bin/python scripts/figs/fig8_fisher_heatmap_probe.py --model gpt2
#   ASCEND_RT_VISIBLE_DEVICES=0 /usr/local/bin/python \
#     scripts/figs/fig8_fisher_heatmap_probe.py --model llama3
# Upstream dependencies: torch, transformers, experiments/{data_loaders,utils_device},
#           code/heuristics/freq_fisher_heatmap.compute_freq_fisher
# Downstream users: scripts/figs/fig8_fisher_heatmap.py (plotting)
# ============================================================================
"""Export the Fisher heatmap probe (data preparation for the figure; no training)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "code"))

# Configuration identical to the original run (mirrors the corresponding config_snapshot.json)
SPECS = {
    "gpt2": {
        "tag": "gpt2_medium",
        "layer": "transformer.h.12.attn.c_attn",
        "model_name": str(
            ROOT / ".hf_cache/hub/models--gpt2-medium/snapshots/"
            "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"),
        "family": "gpt2",
        "n_batches": 8, "probe_bs": 8,
        "grad_chunk_size": None,
        # Original run: FISHER96K_B64 seed 42
        "indices_run_dir": str(ROOT / "results/FISHER96K_B64_gpt2_medium_webnlg_seed42__"
                                      "20260824-150512__10eecb__evalfix_main_fish96k_s42"),
        "is_conv1d": True,  # GPT-2 c_attn is Conv1D; the heatmap must be transposed to [out,in]
    },
    "llama3": {
        "tag": "llama3_8b",
        "layer": "model.layers.16.self_attn.q_proj",
        "model_name": "local_models/meta-llama__Meta-Llama-3-8B",
        "family": "llama3",
        "n_batches": 32, "probe_bs": 2,
        "grad_chunk_size": 1,  # 8B: freeze all parameters except this layer to avoid a full-gradient OOM
        # Original run: LLAMA3_FISHER426K seed 42 (lr 1e-3)
        "indices_run_dir": str(ROOT / "results/LLAMA3_FISHER426K_webnlg_seed42__"
                                      "20260901-221833__47c0c4__llama3_lrgrid_0901_fisher_lr1e-3_s42"),
        "is_conv1d": False,
    },
}


def load_selected_indices(run_dir: Path, layer_name: str):
    """Extract the [2, K] selection of the given layer from selected_indices.pt of the original run."""
    import torch
    obj = torch.load(run_dir / "selected_indices.pt", map_location="cpu")
    if isinstance(obj, dict) and "indices_per_module" in obj:
        obj = obj["indices_per_module"]
    if isinstance(obj, dict):
        if layer_name in obj:
            t = obj[layer_name]
        else:  # Loose suffix matching
            cands = [k for k in obj if layer_name in k or k in layer_name]
            if not cands:
                raise KeyError(f"layer {layer_name} not found in selected_indices.pt; "
                               f"example keys: {list(obj.keys())[:5]}")
            t = obj[cands[0]]
    elif isinstance(obj, (list, tuple)):
        t = obj  # Assume a single layer
    else:
        raise TypeError(f"unknown selected_indices structure: {type(obj)}")
    return t.cpu().long()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPECS), required=True)
    ap.add_argument("--out_dir", default=str(ROOT / "results/figures/fisher_heatmap"))
    args = ap.parse_args()

    spec = SPECS[args.model]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch  # noqa: F401
    from run import _load_base_model_and_tokenizer, _load_dataset
    from torch.utils.data import DataLoader
    from heuristics.freq_fisher_heatmap import compute_freq_fisher
    from utils_device import empty_cache

    # Reuse the config_snapshot.json of the original run directly (model/task/tokenizer/data are identical)
    src_cfg = json.loads(
        (Path(spec["indices_run_dir"]) / "config_snapshot.json").read_text())
    cfg = {"model": src_cfg["model"], "task": src_cfg["task"]}
    assert cfg["task"]["dataset"] == "web_nlg", cfg["task"]

    model, tokenizer, device = _load_base_model_and_tokenizer(cfg)
    train_ds, _, _, _, collator, info = _load_dataset(cfg, tokenizer)
    loader = DataLoader(train_ds, batch_size=spec["probe_bs"],
                        collate_fn=collator, shuffle=False)

    print(f"[probe] layer={spec['layer']}  n_batches={spec['n_batches']}  "
          f"probe_bs={spec['probe_bs']}  chunk={spec['grad_chunk_size']}")
    heatmaps = compute_freq_fisher(
        model, loader, [spec["layer"]],
        n_batches=spec["n_batches"], device=device,
        grad_chunk_size=spec["grad_chunk_size"],
        use_gradient_checkpointing=True,
    )
    heat = heatmaps[spec["layer"]].float().cpu()

    # The FourierFT grid is [out, in]; the weight/heatmap of Conv1D is [in, out], so it must be transposed
    if spec["is_conv1d"]:
        heat = heat.T.contiguous()

    # Actual selection of the original run (for the overlay)
    idx = load_selected_indices(Path(spec["indices_run_dir"]), spec["layer"])
    assert idx.dim() == 2 and idx.shape[0] == 2, f"unexpected indices shape: {idx.shape}"
    assert idx[0].max() < heat.shape[0] and idx[1].max() < heat.shape[1], \
        f"indices out of range: heat {tuple(heat.shape)} vs idx max " \
        f"({int(idx[0].max())},{int(idx[1].max())})"

    tag = spec["tag"]
    torch.save({"heatmap": heat, "layer": spec["layer"], "spec": spec},
               out_dir / f"{tag}_fisher_heatmap.pt")
    import numpy as np
    np.save(out_dir / f"{tag}_fisher_heatmap.npy", heat.numpy().astype(np.float64))
    np.save(out_dir / f"{tag}_selected_indices.npy", idx.numpy())

    # Consistency check: the top-K of the recomputed heatmap should overlap strongly with the selection of the original run
    flat = heat.flatten().clone()
    flat[0] = -float("inf")
    k = idx.shape[1]
    top = torch.topk(flat, k).indices
    saved = set((idx[0] * heat.shape[1] + idx[1]).tolist())
    overlap = len(saved & set(top.tolist())) / k

    meta = {
        "layer": spec["layer"], "tag": tag,
        "heatmap_shape": list(heat.shape),
        "n_batches": spec["n_batches"], "probe_bs": spec["probe_bs"],
        "samples": spec["n_batches"] * spec["probe_bs"],
        "k_selected": int(k),
        "topk_overlap_with_saved_indices": round(overlap, 4),
        "indices_run_dir": spec["indices_run_dir"],
        "energy_total": float(heat.sum()),
        "energy_dc": float(heat[0, 0]),
    }
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[probe] done.  overlap between top-K and the selection of the original run = {overlap:.2%}")
    print(f"[probe] outputs: {out_dir}/{tag}_fisher_heatmap.{{pt,npy}} / "
          f"{tag}_selected_indices.npy / {tag}_meta.json")
    empty_cache()


if __name__ == "__main__":
    main()
