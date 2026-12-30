# ============================================================================
# File: code/analysis/export_fisher_probe_indices.py
# Purpose: estimate the empirical Fisher map from a reproducible, non-default WebNLG training-sample window and
# export a frequency-index dictionary that experiments/run.py --external_indices_path can consume directly.
# Use: check whether the full training performance of Fisher selection is robust to the probe data window.
# Protocol: GPT-2-Medium / WebNLG / FP32 / eval / batch=8 / 96 target layers.
# Important: DC is not excluded by default, exactly matching the current semantics of heufouft_simple._select_indices().
# Output: <output_dir>/fisher_indices.pt  (Dict[full_layer_name, LongTensor[2,K]])
# <output_dir>/fisher_probe_metadata.json (auditable sample IDs, protocol, statistics)
# ============================================================================
"""Export FourierFT indices from an independent Fisher probe window."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))


def _setup_hf_env() -> None:
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / ".hf_cache" / "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(ROOT / ".hf_cache" / "hub"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")


_setup_hf_env()

from data_loaders import load_task  # noqa: E402
from heuristics.freq_fisher_heatmap import compute_freq_fisher  # noqa: E402
from utils_device import describe, get_device  # noqa: E402

DEFAULT_MODEL = (
    "local_models/gpt2-medium/"
    "snapshots/6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
)
TARGET_MODULES = ["c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]


def _matched_target_layers(model):
    """Exact layer matching, identical to `heufouft_simple._build_search_space_and_heatmaps`."""
    try:
        from transformers.pytorch_utils import Conv1D
    except Exception:
        Conv1D = ()

    matched, seen = [], set()
    for name, module in model.named_modules():
        if name in seen or not any(name.endswith(t) for t in TARGET_MODULES):
            continue
        if not isinstance(module, (torch.nn.Linear, Conv1D)):
            continue
        seen.add(name)
        matched.append((name, module, isinstance(module, Conv1D)))
    if not matched:
        raise RuntimeError("no target layer matched")
    return matched


def _select_topk(heatmap: torch.Tensor, k: int, exclude_dc: bool) -> torch.Tensor:
    """Return a [2,K] LongTensor in FourierFT coordinate semantics."""
    flat = heatmap.flatten().clone()
    if exclude_dc:
        flat[0] = -float("inf")
    if k > flat.numel() - int(exclude_dc):
        raise ValueError(f"k={k} exceeds the number of selectable frequencies in this layer {flat.numel() - int(exclude_dc)}")
    top = torch.topk(flat, k=k, largest=True).indices
    width = heatmap.shape[1]
    return torch.stack([(top // width).long(), (top % width).long()], dim=0).cpu()


def _choose_sample_ids(n_train: int, n_samples: int, mode: str, seed: int,
                       start_batch: int, batch_size: int) -> list[int]:
    if n_samples > n_train:
        raise ValueError(f"requested {n_samples} samples, but the training set has only {n_train}")
    if mode == "random":
        g = torch.Generator().manual_seed(seed)
        return torch.randperm(n_train, generator=g)[:n_samples].tolist()
    start = start_batch * batch_size
    stop = start + n_samples
    if stop > n_train:
        raise ValueError(f"offset window [{start}:{stop}) is outside the training set of length {n_train}")
    return list(range(start, stop))


def main() -> None:
    p = argparse.ArgumentParser(description="Export frequency indices from an independent Fisher probe window")
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--n_frequency", type=int, required=True)
    p.add_argument("--probe_mode", choices=("random", "offset"), default="random")
    p.add_argument("--probe_seed", type=int, default=20260825,
                   help="random mode only; independent of the training seed and the frequency-location seed")
    p.add_argument("--start_batch", type=int, default=8,
                   help="offset mode only; default [8:16), disjoint from the current [0:8) protocol window")
    p.add_argument("--probe_batch_size", type=int, default=8)
    p.add_argument("--fisher_n_batches", type=int, default=8)
    p.add_argument("--max_length", type=int, default=192)
    p.add_argument("--exclude_dc", action="store_true",
                   help="only for a future main run that also excludes DC; do not pass this under the current protocol")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    if args.probe_batch_size != 8 or args.fisher_n_batches != 8:
        print("[WARN] non-default probe setting; the robustness comparison in the paper fixes batch_size=8, n_batches=8")
    n_samples = args.probe_batch_size * args.fisher_n_batches
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from torch.utils.data import DataLoader, Subset
    from transformers import AutoModelForCausalLM, AutoTokenizer, default_data_collator

    device = get_device()
    print(f"[device] {describe()}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.float32,
    ).to(device)
    model.eval()

    train_ds, *_ = load_task(
        {"kind": "nlg", "dataset": "web_nlg", "max_length": args.max_length}, tokenizer,
    )
    sample_ids = _choose_sample_ids(
        len(train_ds), n_samples, args.probe_mode, args.probe_seed,
        args.start_batch, args.probe_batch_size,
    )
    if len(set(sample_ids)) != n_samples:
        raise RuntimeError("duplicate sample IDs in the probe")
    protocol_ids = set(range(n_samples))
    overlap = len(protocol_ids.intersection(sample_ids))
    subset = Subset(train_ds, sample_ids)
    loader = DataLoader(subset, batch_size=args.probe_batch_size, shuffle=False,
                        collate_fn=default_data_collator)
    print(f"[probe] mode={args.probe_mode} n_samples={n_samples} "
          f"seed={args.probe_seed if args.probe_mode == 'random' else 'N/A'} "
          f"overlap_with_default_head64={overlap}")

    matched = _matched_target_layers(model)
    layer_names = [name for name, _, _ in matched]
    conv1d_flags = {name: is_conv1d for name, _, is_conv1d in matched}
    print(f"[layers] matched={len(layer_names)}")

    heatmaps = compute_freq_fisher(
        model, loader, layer_names, n_batches=args.fisher_n_batches,
        device=device, dtype=torch.float32, verbose=True,
    )
    indices = {}
    for name in layer_names:
        heat = heatmaps[name]
        # Consistent with `_build_search_space_and_heatmaps` in the main training code: Conv1D is converted from [in,out] to [out,in].
        if conv1d_flags[name]:
            heat = heat.T.contiguous()
        indices[name] = _select_topk(heat, args.n_frequency, args.exclude_dc)

    out_pt = out_dir / "fisher_indices.pt"
    torch.save(indices, out_pt)
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "independent Fisher probe-window robustness full-training control",
        "model": args.model_name,
        "dataset": "web_nlg/release_v3.0_en train",
        "train_size": len(train_ds),
        "probe_mode": args.probe_mode,
        "probe_seed": args.probe_seed if args.probe_mode == "random" else None,
        "start_batch": args.start_batch if args.probe_mode == "offset" else None,
        "probe_batch_size": args.probe_batch_size,
        "fisher_n_batches": args.fisher_n_batches,
        "n_samples": n_samples,
        "sample_ids": sample_ids,
        "overlap_with_default_head64": overlap,
        "shuffle": False,
        "model_dtype": "fp32",
        "model_mode": "eval",
        "target_modules": TARGET_MODULES,
        "n_layers": len(indices),
        "n_frequency_per_layer": args.n_frequency,
        "total_trainable_spectral_params": len(indices) * args.n_frequency,
        "exclude_dc": args.exclude_dc,
        "selection_semantics": "strict top-k empirical Fisher; Conv1D heatmaps transposed to [out,in]",
        "indices_file": str(out_pt.resolve()),
        "wall_time_sec": round(time.time() - t0, 3),
    }
    out_json = out_dir / "fisher_probe_metadata.json"
    out_json.write_text(json.dumps(metadata, indent=2))
    print(f"[done] indices={out_pt} layers={len(indices)}")
    print(f"[done] metadata={out_json} elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
