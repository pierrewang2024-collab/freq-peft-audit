# ============================================================================
# File: code/analysis/fisher_window_ablation.py
# Purpose: ablation of the sensitivity of Fisher frequency selection to the batch-sampling window,
# providing data and a figure for the sensitivity analysis in the paper. It answers two questions:
# (A) With n_batches fixed at 8, how much does the per-layer top-k set change when the probe window is
# moved to other 8-batch windows of the training set? Pairwise IoU@k over disjoint 8-batch windows.
# (B) As n_batches grows from 1 to 64, how does the IoU@k against a large-sample reference (512 samples,
# disjoint from the protocol window) converge? Has the 8-batch protocol already saturated?
# The protocol matches the FISHER runs of the main table exactly: WebNLG train, batch_size=8,
# shuffle=False, GPT-2-Medium fp32 in eval mode (from_pretrained default),
# 96 target layers (c_attn/attn.c_proj/mlp.c_fc/mlp.c_proj × 24 blocks),
# Conv1D heatmaps transposed to [out,in], DC excluded from top-k.
# Input: --model_name (default: the gpt2-medium snapshot inside the project)
# --n_total 128 (first 128 batches = 1024 samples)
# --k_list "250,500,1000,2000" (per-layer counts for the 24K/48K/96K/192K total budgets)
# --quick (smoke test with a smaller window matrix, about 1/3 of the compute)  --layer_stride 1 (>1 subsamples layers)
# Output: results/theory/fisher_window_ablation/
# ├── ablation_results.json            # all numbers (source for the paper table)
# ├── fisher_window_ablation.pdf/.png  # two-panel main figure
# Upstream dependencies: torch, transformers, datasets, matplotlib,
#           code/heuristics/freq_fisher_heatmap.py、code/data_loaders.py、
#           code/utils_device.py
# Downstream users: sensitivity analysis in the paper (text cites the JSON numbers and the figure)
# Version: v1.0 (window-sensitivity ablation)
# Authors: HeuFouFT team
#
# Design notes:
# - A window heatmap is the mean over the window of per-batch |FFT2(grad)|^2 (squared first, then averaged,
# consistent with compute_freq_fisher). To keep memory at O(one window),
# windows are processed serially: per batch inside a window, call compute_freq_fisher(n_batches=1).
# - For each window and layer only the top-K_MAX flat indices by Fisher value are kept
# (top-k sets are nested: top-250 ⊂ top-500 ⊂ ... ⊂ top-2000,
# so IoU@k is computed directly from prefixes of the same array).
# - Random baseline (two independent uniform random k-subsets), analytic approximation: E[IoU] ≈ k/(2M-k),
# where M is the number of frequencies in the layer.
# ============================================================================
"""Sensitivity of Fisher frequency selection to the batch-sampling window (experiment A: window consistency; experiment B: convergence in the number of batches)."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]  # Project root (analysis/ -> code/ -> root)
sys.path.insert(0, str(ROOT / "code"))

# ---- HF cache environment variables (mirrors _setup_hf_env in experiments/run.py)------------
# Must run before importing transformers / datasets: defaults to the in-project .hf_cache in offline mode.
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

from utils_device import get_device, describe  # noqa: E402
from heuristics.freq_fisher_heatmap import compute_freq_fisher  # noqa: E402

DEFAULT_MODEL = (
    "local_models/gpt2-medium/"
    "snapshots/6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
)
TARGET_MODULES = ["c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]

# VS_REF window spec: n_batches -> list of start positions (None reuses the pairwise windows).
# All windows are drawn from batches [0, 64), disjoint from REF (the large-sample reference, drawn from batches [64, 128)).
VS_REF_SPEC = {
    1:  [0, 16, 32, 48],
    2:  [0, 16, 32, 48],
    4:  [0, 16, 32, 48],
    8:  None,  # = pairwise windows (8 disjoint 8-batch windows over batches 0-63)
    16: [0, 32],
    32: [0],
    64: [0],
}
VS_REF_SPEC_QUICK = {
    1:  [0, 16],
    8:  None,  # = quick pairwise windows (4 windows over batches 0-31)
    32: [0],
}


# ----------------------------------------------------------------------------
# Section 1. Build the window matrix
# ----------------------------------------------------------------------------
def build_windows(n_total: int, quick: bool):
    """Return (pairwise_windows, ref_range, vs_ref_windows)

    pairwise_windows: [(name, start, end)], disjoint 8-batch windows;
                      the first name in sorted order (batch [0,8)) is the current protocol window.
    ref_range:        (start, end) large-sample reference window (64 batches = 512 samples).
    vs_ref_windows:   [(name, n_batches, start, end)] windows that need to be computed;
                      the n=8 group is excluded (the statistics stage reuses the pairwise window names).
    """
    if quick:
        pairwise = [(f"pair_w{i}", 8 * i, 8 * i + 8) for i in range(4)]
        ref = (32, n_total)
        spec = VS_REF_SPEC_QUICK
    else:
        n_pair = 8
        pairwise = [(f"pair_w{i}", 8 * i, 8 * i + 8) for i in range(n_pair)]
        ref = (64, n_total)
        spec = VS_REF_SPEC
    vs_ref = []
    for n, starts in spec.items():
        if starts is None:
            continue
        for j, s in enumerate(starts):
            e = s + n
            if e > ref[0]:
                raise ValueError(f"VS_REF window [{s}:{e}) overlaps REF {ref}")
            vs_ref.append((f"vsref_n{n}_{chr(97 + j)}", n, s, e))
    return pairwise, ref, vs_ref


# ----------------------------------------------------------------------------
# Section 2. Per-window top-K indices
# ----------------------------------------------------------------------------
def window_topk_indices(model, batches, target_layers, conv1d_flags, device, k_max):
    """For one window: per-batch forward/backward + FFT, averaged, then top-k_max flat indices per layer.

    Returns dict[layer_name -> LongTensor(k_max)] (sorted by Fisher value, DC excluded).
    """
    acc = None
    for b in batches:
        hm = compute_freq_fisher(
            model, [b], target_layers, n_batches=1, device=device, verbose=False,
        )
        if acc is None:
            acc = {n: t.detach().clone() for n, t in hm.items()}
        else:
            for n in acc:
                acc[n] += hm[n]
    for n in acc:
        acc[n] /= len(batches)

    out = {}
    for name in target_layers:
        h = acc[name]
        if conv1d_flags[name]:
            # Conv1D weights are [in, out]; consistent with the selection pipeline in heufouft_simple,
            # they are transposed to [out, in] before top-k (affects only coordinate semantics, not the IoU values).
            h = h.T.contiguous()
        flat = h.flatten().clone()
        flat[0] = -float("inf")  # Exclude DC (the FFT is not shifted, so DC is flat[0])
        out[name] = torch.topk(flat, k=k_max, largest=True).indices.long()
    del acc
    return out


# ----------------------------------------------------------------------------
# Section 3. IoU statistics
# ----------------------------------------------------------------------------
def iou_at_k(idx_a: torch.Tensor, idx_b: torch.Tensor, k: int) -> float:
    sa = set(idx_a[:k].tolist())
    sb = set(idx_b[:k].tolist())
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def layer_iou_list(window_topk, layer_names, wa: str, wb: str, k: int):
    """IoU@k over all layers for two windows."""
    return [iou_at_k(window_topk[wa][ln], window_topk[wb][ln], k)
            for ln in layer_names]


def agg_by_type(vals: list, layer_names, layer_type):
    by_type = {}
    for ln, v in zip(layer_names, vals):
        by_type.setdefault(layer_type[ln], []).append(v)
    return {t: float(np.mean(v)) for t, v in sorted(by_type.items())}


# ----------------------------------------------------------------------------
# Section 4. Visualization
# ----------------------------------------------------------------------------
def plot_main(results, ks, out_pdf: Path, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    colors = [cmap(x) for x in np.linspace(0.12, 0.85, len(ks))]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # ---- (a) IoU vs n_batches (convergence to the large-sample reference) ----
    ax = axes[0]
    ns_sorted = sorted(int(n) for n in results["vs_ref"]["per_k"][str(ks[0])].keys())
    all_lower = 1.0
    for c, k in zip(colors, ks):
        per_n = results["vs_ref"]["per_k"][str(k)]
        means = [per_n[str(n)]["mean"] for n in ns_sorted]
        stds = [per_n[str(n)]["std"] for n in ns_sorted]
        ax.errorbar(ns_sorted, means, yerr=stds, marker="o", ms=4.5, capsize=2.5,
                    lw=1.7, color=c, label=f"k={k}")
        all_lower = min(all_lower, min(m - s for m, s in zip(means, stds)))
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns_sorted)
    ax.set_xticklabels([str(n) for n in ns_sorted])
    ax.minorticks_off()
    ax.set_ylim(max(0.0, all_lower - 0.08), 1.02)
    ax.axvline(8, color="gray", ls="--", lw=1.0)
    ax.text(8.2, max(0.0, all_lower - 0.08) + 0.015, "protocol\nn=8", fontsize=8,
            color="gray", va="bottom")
    ax.set_xlabel("# batches used for Fisher probe (n)")
    ax.set_ylabel(f"IoU@k vs {results['meta']['ref_n_samples']}-sample reference")
    ax.set_title("(a) Convergence of frequency-selection stability")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.5)

    # ---- (b) pairwise agreement among the n=8 windows ----
    ax = axes[1]
    data = [results["pairwise"]["per_k"][str(k)]["all_values"] for k in ks]
    bp = ax.boxplot(data, positions=range(len(ks)), widths=0.55,
                    showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.4)
    for i, k in enumerate(ks):
        pk = results["pairwise"]["per_k"][str(k)]
        pm = np.asarray(pk["pair_means"], dtype=float)
        proto = np.asarray(pk["protocol_pair_means"], dtype=float)
        ax.scatter(np.full(len(pm), i) + 0.30, pm, s=9, color=colors[i],
                   zorder=3, alpha=0.85)
        ax.scatter(np.full(len(proto), i) + 0.30, proto, s=30, marker="D",
                   color="crimson", zorder=4,
                   label="protocol window vs other windows" if i == 0 else None)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("top-k (frequencies per layer)")
    ax.set_ylabel("Pairwise IoU@k (n=8 windows)")
    ax.set_title("(b) Window-to-window consistency (protocol n=8)")
    lo = min(min(d) for d in data)
    ax.set_ylim(max(0.0, lo - 0.08), 1.02)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.5, axis="y")

    fig.tight_layout()
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[figure] saved: {out_pdf}")
    print(f"[figure] saved: {out_png}")


# ----------------------------------------------------------------------------
# Section 5. Main driver
# ----------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Ablation of the sensitivity of Fisher frequency selection to the probe window")
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--dataset", default="webnlg")
    p.add_argument("--max_length", type=int, default=192)
    p.add_argument("--batch_size", type=int, default=8,
                   help="batch size of the Fisher probe loader (fixed at 8 by the protocol)")
    p.add_argument("--n_total", type=int, default=None,
                   help="materialize the first N batches (default: 128 for the full run = 1024 samples; 64 for --quick)")
    p.add_argument("--k_list", default="250,500,1000,2000",
                   help="per-layer top-k values, comma-separated (for the 24K/48K/96K/192K total budgets)")
    p.add_argument("--quick", action="store_true",
                   help="smoke mode: smaller window matrix (~1/3 of the compute), only checks the pipeline and magnitudes")
    p.add_argument("--layer_stride", type=int, default=1,
                   help="sample every n-th target layer when >1 (smoke-test speedup; must be 1 for the real experiment)")
    p.add_argument("--output_dir", default="results/theory/fisher_window_ablation")
    args = p.parse_args()

    ks = sorted(int(x) for x in args.k_list.split(",") if x.strip())
    k_max = max(ks)
    n_total = args.n_total if args.n_total is not None else (64 if args.quick else 128)
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    device = get_device()
    print(f"[device] {describe()}")

    # ---- Model (fp32 + eval, consistent with the FISHER protocol of the main table)----
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[model] loading: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.float32,
    ).to(device)
    model.eval()

    # ---- Target-layer matching (mirrors the matching logic of heufouft_simple)----
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
    except Exception:
        _HFConv1D = None
    matched, seen = [], set()
    for name, module in model.named_modules():
        if name in seen or not any(name.endswith(tm) for tm in TARGET_MODULES):
            continue
        is_lin = isinstance(module, torch.nn.Linear) or (
            _HFConv1D is not None and isinstance(module, _HFConv1D)
        )
        if not is_lin:
            continue
        seen.add(name)
        matched.append((name, module))
    if not matched:
        raise RuntimeError("no target layer matched; check TARGET_MODULES against the model structure")
    if args.layer_stride > 1:
        matched = matched[:: args.layer_stride]
    target_layers = [n for n, _ in matched]
    conv1d_flags = {n: (_HFConv1D is not None and isinstance(m, _HFConv1D))
                    for n, m in matched}
    layer_numel = {n: int(m.weight.numel()) for n, m in matched}
    layer_type = {n: ".".join(n.split(".")[-2:]) for n, _ in matched}
    n_conv1d = sum(conv1d_flags.values())
    print(f"[layers] matched {len(target_layers)} target layers "
          f"({n_conv1d} Conv1D), stride={args.layer_stride}")

    # ---- Data (identical to the fitness loader in run.py)----
    from data_loaders import load_task
    from torch.utils.data import DataLoader
    from transformers import default_data_collator
    task_cfg = {"kind": "nlg", "dataset": args.dataset,
                "max_length": args.max_length}
    train_ds, *_rest = load_task(task_cfg, tokenizer)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=default_data_collator)
    batches = list(itertools.islice(iter(loader), n_total))
    if len(batches) < n_total:
        print(f"[WARN] only {len(batches)} batches available ({n_total} requested); "
              f"continuing with what is available", flush=True)
    print(f"[data] {args.dataset} train={len(train_ds)}  "
          f"materialized {len(batches)} batches x {args.batch_size} samples")

    # ---- Window matrix ----
    pairwise, ref_range, vs_ref_windows = build_windows(len(batches), args.quick)
    max_end = max([e for _, _, e in pairwise] + [ref_range[1]]
                  + [e for _, _, _, e in vs_ref_windows])
    if max_end > len(batches):
        raise RuntimeError(f"the window matrix needs {max_end} batches, but only {len(batches)} are available")
    n_pair = len(pairwise)
    print(f"[windows] pairwise={n_pair}  REF={ref_range}  "
          f"vs_ref_new={len(vs_ref_windows)}  (quick={args.quick})", flush=True)

    # ---- Per-window top-K indices ----
    window_topk = {}
    jobs = [(name, s, e) for name, s, e in pairwise] \
        + [("REF", ref_range[0], ref_range[1])] \
        + [(name, s, e) for name, _, s, e in vs_ref_windows]
    for wi, (name, s, e) in enumerate(jobs):
        t0 = time.time()
        window_topk[name] = window_topk_indices(
            model, batches[s:e], target_layers, conv1d_flags, device, k_max,
        )
        print(f"[window {wi + 1}/{len(jobs)}] {name:<14} batch[{s}:{e}) "
              f"n={e - s:<3d} done in {time.time() - t0:.1f}s "
              f"(total {time.time() - t_start:.0f}s)", flush=True)

    # ---- Statistics: experiment A (pairwise) ----
    pair_names = [n for n, _, _ in pairwise]
    n_pairs = n_pair * (n_pair - 1) // 2
    pairwise_stats = {"n_windows": n_pair, "n_pairs": n_pairs, "per_k": {}}
    for k in ks:
        all_vals, pair_means, proto_means = [], [], []
        for i, j in itertools.combinations(range(n_pair), 2):
            vals = layer_iou_list(window_topk, target_layers,
                                  pair_names[i], pair_names[j], k)
            all_vals.extend(vals)
            m = float(np.mean(vals))
            pair_means.append(m)
            if i == 0:  # the protocol window pair_w0 (batch [0:8)) against the other windows
                proto_means.append(m)
        pairwise_stats["per_k"][str(k)] = {
            "all": {"mean": float(np.mean(all_vals)),
                    "std": float(np.std(all_vals)),
                    "min": float(np.min(all_vals)),
                    "max": float(np.max(all_vals))},
            "pair_mean_over_layers": {"mean": float(np.mean(pair_means)),
                                      "std": float(np.std(pair_means)),
                                      "min": float(np.min(pair_means)),
                                      "max": float(np.max(pair_means))},
            "protocol_vs_others": {"mean": float(np.mean(proto_means)),
                                   "std": float(np.std(proto_means)),
                                   "n_pairs": len(proto_means)},
            "by_layer_type": agg_by_type(all_vals, target_layers, layer_type),
            "pair_means": pair_means,
            "protocol_pair_means": proto_means,
            "all_values": all_vals,
        }

    # ---- Statistics: experiment B (vs REF) ----
    spec = VS_REF_SPEC_QUICK if args.quick else VS_REF_SPEC
    grouped = {}
    for n, starts in spec.items():
        if starts is not None:
            grouped[n] = [f"vsref_n{n}_{chr(97 + j)}" for j in range(len(starts))]
    grouped[8] = list(pair_names)  # n=8 reuses the pairwise windows
    vs_ref_stats = {"ref_window": list(ref_range), "per_k": {}}
    protocol_vs_ref = {}
    for k in ks:
        per_n = {}
        for n in sorted(grouped):
            means = [float(np.mean(layer_iou_list(window_topk, target_layers,
                                                  w, "REF", k)))
                     for w in grouped[n]]
            per_n[str(n)] = {"mean": float(np.mean(means)),
                             "std": float(np.std(means)),
                             "n_windows": len(means)}
        vs_ref_stats["per_k"][str(k)] = per_n
        protocol_vs_ref[str(k)] = float(np.mean(
            layer_iou_list(window_topk, target_layers, pair_names[0], "REF", k)))

    # ---- Random baseline ----
    random_baseline = {}
    for k in ks:
        vals = [k / (2.0 * layer_numel[ln] - k) for ln in target_layers]
        random_baseline[str(k)] = {
            "mean": float(np.mean(vals)),
            "by_layer_type": agg_by_type(vals, target_layers, layer_type),
        }

    # ---- Save summary ----
    results = {
        "meta": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": args.model_name,
            "dataset": args.dataset,
            "max_length": args.max_length,
            "probe_batch_size": args.batch_size,
            "shuffle": False,
            "model_dtype": "fp32",
            "model_mode": "eval",
            "n_total_batches": len(batches),
            "n_samples_probe_total": len(batches) * args.batch_size,
            "protocol_window": [0, 8],
            "protocol_n_batches": 8,
            "ref_window": list(ref_range),
            "ref_n_samples": (ref_range[1] - ref_range[0]) * args.batch_size,
            "target_modules": TARGET_MODULES,
            "n_layers": len(target_layers),
            "layer_stride": args.layer_stride,
            "ks": ks,
            "quick": args.quick,
            "device": str(device),
            "wall_time_sec": round(time.time() - t_start, 1),
        },
        "ks": ks,
        "pairwise": pairwise_stats,
        "vs_ref": vs_ref_stats,
        "protocol_vs_ref": protocol_vs_ref,
        "random_baseline": random_baseline,
    }
    json_path = out_dir / "ablation_results.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"[json] saved: {json_path}")

    plot_main(results, ks, out_dir / "fisher_window_ablation.pdf",
              out_dir / "fisher_window_ablation.png")

    # ---- Key results (cited by the sensitivity paragraph of the paper)----
    k_main = 250  # the 24K protocol of the main table
    ref_n = results["meta"]["ref_n_samples"]
    print("\n" + "=" * 72)
    print("Key results (for the sensitivity analysis in the paper; k=250 corresponds to the 24K main protocol)")
    print("=" * 72)
    for k in ks:
        pk = pairwise_stats["per_k"][str(k)]
        print(f"[k={k}] pairwise window IoU: {pk['all']['mean']:.3f} ± {pk['all']['std']:.3f} "
              f"(min {pk['all']['min']:.3f}) | protocol window vs. others: "
              f"{pk['protocol_vs_others']['mean']:.3f} ± "
              f"{pk['protocol_vs_others']['std']:.3f} | "
              f"protocol window vs. {ref_n}-sample reference: {protocol_vs_ref[str(k)]:.3f} | "
              f"random baseline: {random_baseline[str(k)]['mean']:.1e}")
    conv_a = vs_ref_stats["per_k"][str(k_main)]["1"]["mean"]
    conv_b = vs_ref_stats["per_k"][str(k_main)]["8"]["mean"]
    print(f"\n[n=1 -> n=8 vs reference, k={k_main}] IoU {conv_a:.3f} -> {conv_b:.3f} "
          f"(marginal gain of raising the batch count from 1 to 8)")
    print(f"[DONE] total time {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
