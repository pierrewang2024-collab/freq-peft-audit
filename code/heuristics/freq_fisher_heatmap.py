# ============================================================================
# File: heuristics/freq_fisher_heatmap.py
# Purpose: frequency-domain Fisher information (heatmap) computation, the core of the zeroth-order prior of HeuFouFT.
# For each target weight W of each layer, given a small downstream batch of data:
# (1) backpropagate to obtain ∇_W L;
# (2) apply a 2D-DFT to ∇_W L;
# (3) average |.|^2 over n_batches to obtain the empirical Fisher of every frequency of that layer.
# The heatmap serves as the prior for initializing the metaheuristic (GA-SA / PSO / CS) search.
# Input: model (any nn.Module), dataloader (yields a batch dict or (input_ids, labels)),
# target_layers (list of nn.Linear layer names to analyze), n_batches.
# Output: dict[layer_name -> torch.Tensor of shape (out, in)] holding the mean of |F(∇W)|^2.
# Upstream dependencies: torch; transformers / peft are used only by the callers
# Downstream users: population initialization in code/heuristics/{ga_sa,pso,cs}.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
#
# Complexity notes:
# - GPT-2-Medium (d=1024): one FFT2 per batch costs O(d^2 log d) ≈ 1.0e7; with n_batches=8
# the total is < 60 s (CPU) / < 5 s (GPU). The whole model needs 24 layers × 1 c_attn = 24 FFT2 calls, which is acceptable.
# - Llama-3-8B (d=4096): one FFT2 ≈ 4096^2·log(4096^2) ≈ 4.0e8,
# and there are 32 layers × 4 (q/k/v/o) = 128 calls. Use sparse_freq_fisher_chunked(), a chunked + fp16
# path that splits each layer into 4×4 blocks of 1024×1024, applies FFT2 to each block independently, and accumulates the magnitudes directly (trading a little spectral leakage for memory).
# ============================================================================
"""
Zeroth-order frequency-domain Fisher prior of HeuFouFT.

Theoretical anchor (see the HeuFouFT paper for the statement and proof):
    near ΔW = 0, the Fisher information at Fourier coefficient c_p is
        I(c_p) = E[ |F(∇_W L)(u_p, v_p)| ² ]  + O(α)
    where α is the scaling of FourierFT. This module implements the sample estimate of this empirical Fisher.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

# HuggingFace GPT-2 uses transformers.pytorch_utils.Conv1D as a "pseudo Linear"
# (weight shape = [in, out], transposed relative to nn.Linear). For the frequency-domain Fisher computation
# the dimension semantics do not affect the 2D-FFT |.|^2 (callers rely on weight.shape).
try:
    from transformers.pytorch_utils import Conv1D as _HFConv1D
    _LINEAR_LIKE = (nn.Linear, _HFConv1D)
except Exception:
    _LINEAR_LIKE = (nn.Linear,)


# ----------------------------------------------------------------------------
# Section: standard implementation (for the GPT-2-Medium scale)
# ----------------------------------------------------------------------------
def _resolve_module(model: nn.Module, dotted_name: str) -> nn.Module:
    cur = model
    for tok in dotted_name.split("."):
        cur = getattr(cur, tok)
    return cur


def _to_loss(model_output, batch) -> torch.Tensor:
    """Generic loss extraction: ModelOutput.loss of HuggingFace or a manually computed cross-entropy."""
    if hasattr(model_output, "loss") and model_output.loss is not None:
        return model_output.loss
    logits = getattr(model_output, "logits", model_output)
    # Use duck typing to support dict / BatchEncoding (a UserDict subclass)
    labels = batch.get("labels") if hasattr(batch, "get") else None
    if labels is None:
        raise ValueError("the batch has no labels and the output has no loss field")
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


@torch.enable_grad()
def compute_freq_fisher(
    model: nn.Module,
    dataloader: Iterable,
    target_layers: List[str],
    n_batches: int = 8,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    verbose: bool = True,
    grad_chunk_size: Optional[int] = None,
    use_gradient_checkpointing: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute the frequency-domain empirical Fisher heatmap of every target layer.

    Arguments
    ----
    model:          nn.Module with pretrained weights loaded (frozen or not; only grads are read here)
    dataloader:     iterable of batches; each batch is a dict (with 'input_ids' etc.) or an object accepted by model
    target_layers:  layer names (dotted paths) to analyze, usually nn.Linear names
    n_batches:      number of batches to average over; default 8
    device:         device of the model/inputs; defaults to the current device of model
    dtype:          dtype of the intermediate FFT; default fp32 (use sparse_freq_fisher_chunked with fp16 on large models)
    verbose:        print progress
    grad_chunk_size: added for the 8B OOM fix. Default None = old behavior (a single full-parameter
                    backward allocates gradients for all requires_grad parameters, which always
                    runs out of memory in 8B FP32: 32GB weights + 32GB full-model gradients). A positive integer N enables
                    chunked backward: the target layers are split in order into groups of N matrices, and each group goes through
                    [freeze everything -> unfreeze this group -> forward+backward per batch -> collect gradients],
                    allocating gradients only for the current group. This is exactly equivalent to a single full-parameter backward
                    (the ∂L/∂W of different parameters are independent), at the cost of
                    (number of groups) × n_batches forward passes, where the number of groups is ceil(len(target)/N). The dataloader must be
                    sequential (shuffle=False); otherwise the groups would see different samples and break the equivalence.
    use_gradient_checkpointing: added as a probe memory optimization. Default False.
                    When True, the function temporarily calls
                    model.gradient_checkpointing_enable() on entry and
                    model.gradient_checkpointing_disable() at the end of the probe (in finally).
                    Gradient checkpointing only replaces cached activations with recomputation during the backward pass
                    and does not change the gradient values (mathematically equivalent), while Fisher reads only .grad,
                    so the Fisher heatmap is completely unchanged; in exchange, activation memory drops sharply,
                    which allows a larger probe batch (and markedly fewer of the 896 forward/backward passes
                    or less time per group). Takes effect only when model supports
                    gradient_checkpointing_enable (all HF models do).

    Returns
    ----
    Dict[layer_name -> Tensor of shape (out_features, in_features)]
        The mean over n_batches of |F(∇W)|^2 for each layer.
    """
    if device is None:
        device = next(model.parameters()).device

    # Probe memory optimization: temporarily enable gradient checkpointing (recompute activations instead of
    # caching them; gradient values unchanged) and restore the previous state when the probe ends. Applies to the whole function scope (the old and new
    # backward paths share the same forward pass).
    _gc_enabled = False
    if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        _gc_enabled = True
        if verbose:
            print("[freq_fisher] gradient checkpointing ENABLED for probe "
                  "(activation recompute; grads numerically unchanged)")

    target_modules: Dict[str, nn.Module] = {}
    for name in target_layers:
        m = _resolve_module(model, name)
        if not isinstance(m, _LINEAR_LIKE):
            raise TypeError(
                f"Every element of target_layers must be an nn.Linear or a transformers Conv1D, "
                f"but {name} is a {type(m)}"
            )
        if not hasattr(m, "weight"):
            raise TypeError(f"{name} has no weight attribute")
        target_modules[name] = m

    # Accumulators (kept on CPU to avoid GPU OOM); follow weight.shape, so Conv1D ([in,out]) and Linear ([out,in]) both work
    heatmaps: Dict[str, torch.Tensor] = {
        n: torch.zeros(*m.weight.shape, dtype=dtype)
        for n, m in target_modules.items()
    }

    # Make the weights of the target layers require grad so that .grad is available
    for m in target_modules.values():
        m.weight.requires_grad_(True)

    def _forward_one_batch(batch):
        """One forward pass on a batch; returns (loss, batch_dev). Duck typing supports BatchEncoding."""
        if hasattr(batch, "items") and hasattr(batch, "keys"):
            batch_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            output = model(**batch_dev)
            return _to_loss(output, batch_dev), batch_dev
        elif isinstance(batch, (tuple, list)):
            batch_dev = tuple(v.to(device) if torch.is_tensor(v) else v for v in batch)
            output = model(*batch_dev)
            return _to_loss(output, {}), batch_dev
        raise TypeError(f"unknown batch type: {type(batch)}")

    def _accumulate_grad_ffts(group_modules):
        """For the layers that currently have .grad, accumulate |FFT2(grad)|^2 into heatmaps.
        On Ascend 910B, aclnnAbs does not support complex64 and aclnnFft does not support bf16.
        The Fisher map is computed only once, so running this sub-procedure on CPU in fp32 is safe and acceptable."""
        for name, m in group_modules.items():
            g = m.weight.grad
            if g is None:
                if verbose:
                    print(f"[WARN] layer {name} has no grad after backward; skipped")
                continue
            g_cpu = g.detach().to("cpu", dtype=torch.float32)
            G = torch.fft.fft2(g_cpu)
            heatmaps[name] += (G.abs() ** 2).to(dtype)

    counted = 0
    t0 = time.time()

    if grad_chunk_size is None:
        # ---------- Old behavior: a single full-parameter backward (safe at the GPT-2 scale) ----------
        for batch_idx, batch in enumerate(dataloader):
            if counted >= n_batches:
                break
            loss, _ = _forward_one_batch(batch)
            model.zero_grad(set_to_none=True)
            loss.backward()
            _accumulate_grad_ffts(target_modules)
            counted += 1
            if verbose:
                print(f"  [batch {counted}/{n_batches}] loss={float(loss.item()):.4f}  "
                      f"elapsed={time.time()-t0:.1f}s")
    else:
        # ---------- Chunked backward (fix for the 8B OOM; mathematically equivalent) ----------
        # Motivation: a single loss.backward() allocates gradients for all requires_grad parameters. In 8B FP32,
        # weights 32GB + full-model gradients 32GB exceed the 61GB limit regardless of batch size (the batch only determines
        # the activations). With chunking, each backward allocates gradients only for the current group (for Llama-3-8B, 8 matrices per group
        # ≈ 1.2GB), and peak memory drops from ~62GB to ~36GB.
        # Equivalence: by the chain rule the ∂L/∂W_i are independent of each other, so chunked backward yields the same per-parameter gradients as a full
        # backward, and the batch average of the Fisher map is unchanged.
        # Requirement: the dataloader must be sequential (shuffle=False); otherwise the groups would see different samples.
        if getattr(dataloader, "shuffle", False):
            raise ValueError(
                "[freq_fisher] grad_chunk_size mode requires a sequential dataloader (shuffle=False); "
                "otherwise the groups would see different samples in backward, breaking the equivalence with a full-parameter backward."
            )
        chunk = max(1, int(grad_chunk_size))
        names = list(target_modules.keys())
        groups = [names[i:i + chunk] for i in range(0, len(names), chunk)]
        # Record the requires_grad snapshot of all parameters on entry and restore it when the probe ends
        _rg_snapshot = {n: p.requires_grad for n, p in model.named_parameters()}
        if verbose:
            print(f"[freq_fisher] chunked mode: {len(names)} targets -> {len(groups)} groups "
                  f"of <= {chunk}; {n_batches} batches per group "
                  f"(fwd passes = {len(groups) * n_batches})")
        try:
            for gi, group_names in enumerate(groups):
                group_modules = {n: target_modules[n] for n in group_names}
                # Fix of a matching bug: the keys of target_modules are module paths (e.g.
                # "transformer.h.0.attn.q_proj"), whereas named_parameters() returns
                # parameter paths ("transformer.h.0.attn.q_proj.weight"). The earlier exact test
                # `pname in set(module names)` was therefore always False, the whole model stayed frozen,
                # and the loss had no grad_fn ("does not require grad"). A substring match is used instead:
                # a parameter is unfrozen whenever its path contains the path of any module in this group (the module and its sub-parameters).
                # Parameters outside the group (embeddings, LayerNorm, other layers) stay frozen to save gradient memory;
                # frozen parameters do not affect the grad_fn of the loss (they enter the graph as constants and do not block the gradient
                # flow to the unfrozen weights of this group).
                group_patterns = tuple(group_names)
                for pname, p in model.named_parameters():
                    p.requires_grad_(any(pat in pname for pat in group_patterns))
                g_counted = 0
                for batch_idx, batch in enumerate(dataloader):
                    if g_counted >= n_batches:
                        break
                    loss, _ = _forward_one_batch(batch)
                    model.zero_grad(set_to_none=True)
                    loss.backward()
                    _accumulate_grad_ffts(group_modules)
                    g_counted += 1
                    if verbose:
                        print(f"  [group {gi+1}/{len(groups)} batch {g_counted}/{n_batches}] "
                              f"loss={float(loss.item()):.4f} elapsed={time.time()-t0:.1f}s")
                counted = max(counted, g_counted)
        finally:
            # Restore the requires_grad snapshot
            for pname, p in model.named_parameters():
                if pname in _rg_snapshot:
                    p.requires_grad_(_rg_snapshot[pname])
        counted = n_batches  # In chunked mode each group consumes n_batches in full

    # 4. Compute the mean
    for k in heatmaps:
        heatmaps[k] /= max(1, counted)

    # Restore the gradient-checkpointing state (if this function enabled it)
    if _gc_enabled and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
        if verbose:
            print("[freq_fisher] gradient checkpointing DISABLED (restored)")

    if verbose:
        print(f"[freq_fisher] done, {counted} batches, total time {time.time()-t0:.1f}s, "
              f"{len(heatmaps)} layers covered")
    return heatmaps


# ----------------------------------------------------------------------------
# Section: sparse estimation for large models: chunked FFT + fp16
# ----------------------------------------------------------------------------
@torch.enable_grad()
def sparse_freq_fisher_chunked(
    model: nn.Module,
    dataloader: Iterable,
    target_layers: List[str],
    n_batches: int = 4,
    chunk: int = 1024,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    """Sparse estimation path for large models such as Llama-3-8B (d=4096):

    the gradient of each layer is split into non-overlapping chunk×chunk blocks, each block is 2D-FFT'd independently and |.|^2 taken,
    and the blocks are placed back into the original grid. Only one full-resolution |F|^2 heatmap is kept per layer,
    while the intermediate memory stays at O(chunk^2).

    Complexity: (d/chunk)^2 FFT2 calls per layer, each O(chunk^2 log chunk);
            in total O(d^2 log chunk), barely less than the original O(d^2 log d),
            but the peak memory drops from O(d^2) to O(chunk^2), which is the key for large models.

    Note: chunked FFT is not strictly equivalent to full-grid FFT; there is some spectral leakage at block boundaries.
    This is fully acceptable for a metaheuristic prior (the prior only needs relative magnitudes in rank order).
    """
    if device is None:
        device = next(model.parameters()).device

    target_modules: Dict[str, nn.Module] = {n: _resolve_module(model, n) for n in target_layers}
    for m in target_modules.values():
        if not isinstance(m, _LINEAR_LIKE):
            raise TypeError(f"target must be an nn.Linear or a transformers Conv1D, got {type(m)}")
        m.weight.requires_grad_(True)

    heatmaps: Dict[str, torch.Tensor] = {
        n: torch.zeros(*m.weight.shape, dtype=torch.float32)
        for n, m in target_modules.items()
    }

    counted = 0
    t0 = time.time()
    for batch in dataloader:
        if counted >= n_batches:
            break
        # Also use duck typing to support BatchEncoding
        if hasattr(batch, "items") and hasattr(batch, "keys"):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            output = model(**batch)
        else:
            batch = tuple(v.to(device) if torch.is_tensor(v) else v for v in batch)
            output = model(*batch)
        loss = _to_loss(output, batch if hasattr(batch, "keys") else {})
        model.zero_grad(set_to_none=True)
        loss.backward()

        for name, m in target_modules.items():
            g = m.weight.grad
            if g is None:
                continue
            # Also run on CPU + fp32 to avoid the aclnnFft / aclnnAbs(complex) limitations on Ascend
            g_cpu = g.detach().to("cpu", dtype=torch.float32)
            H, W = g_cpu.shape
            heat = heatmaps[name]
            # Chunked FFT2
            for i in range(0, H, chunk):
                for j in range(0, W, chunk):
                    sub = g_cpu[i:i + chunk, j:j + chunk]
                    if sub.numel() == 0:
                        continue
                    Gs = torch.fft.fft2(sub)
                    heat[i:i + Gs.shape[0], j:j + Gs.shape[1]] += (Gs.abs() ** 2)
        counted += 1
        if verbose:
            print(f"  [chunked batch {counted}/{n_batches}] loss={float(loss.item()):.4f}  "
                  f"elapsed={time.time()-t0:.1f}s")

    for k in heatmaps:
        heatmaps[k] /= max(1, counted)
    if verbose:
        print(f"[sparse_freq_fisher_chunked] done, {counted} batches, "
              f"total time {time.time()-t0:.1f}s")
    return heatmaps


# ----------------------------------------------------------------------------
# Section: sample top-k frequencies from a heatmap (for search initialization)
# ----------------------------------------------------------------------------
def sample_topk_indices_from_heatmap(
    heatmap: torch.Tensor, k: int, exclude_dc: bool = True,
    return_2d: bool = True,
) -> torch.Tensor:
    """Select the top-k frequencies from a frequency-domain heatmap.

    Args:
        heatmap:    (H, W) real tensor; a larger value means the frequency "should be modeled" more strongly
        k:          number of frequencies to select (i.e. n_frequency of FourierFT)
        exclude_dc: whether to exclude the (0, 0) DC component (after merging into W0 it is equivalent to a bias term, so there is little point in modeling it separately)
        return_2d:  when True, return [2, k] integer (row, col) indices (the interface of fourier_ft.layer);
                    when False, return (k,) flat indices.

    Returns:
        A torch.LongTensor with the shape described under return_2d.
    """
    H, W = heatmap.shape
    flat = heatmap.flatten().clone()
    if exclude_dc:
        flat[0] = -float("inf")  # In an unshifted FFT the DC component sits at (0, 0)
    if k > flat.numel():
        raise ValueError(f"k={k} exceeds the total number of frequencies {flat.numel()}")
    top_vals, top_idx = torch.topk(flat, k=k, largest=True)
    if return_2d:
        rows = (top_idx // W).long()
        cols = (top_idx % W).long()
        return torch.stack([rows, cols], dim=0)
    return top_idx.long()


# ----------------------------------------------------------------------------
# Section: convenience utilities
# ----------------------------------------------------------------------------
def heatmap_to_density(heatmap: torch.Tensor) -> torch.Tensor:
    """Normalize to a density map (sums to 1), for similarity comparison or visualization."""
    s = heatmap.sum().clamp_min(1e-30)
    return heatmap / s


def heatmap_overlap_iou(h1: torch.Tensor, h2: torch.Tensor, k: int) -> float:
    """IoU of the top-k frequencies of two heatmaps (used for the RF-vs-Fisher heatmap comparison figure)."""
    s1 = set(sample_topk_indices_from_heatmap(h1, k, return_2d=False).tolist())
    s2 = set(sample_topk_indices_from_heatmap(h2, k, return_2d=False).tolist())
    if not s1 and not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)
