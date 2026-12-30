# ============================================================================
# File: tests/test_freq_fisher.py
# Purpose: unit tests of freq_fisher_heatmap on a small synthetic model:
# (1) the output heatmap has the correct shape;
# (2) the heatmap is non-negative;
# (3) sample_topk_indices_from_heatmap returns the correct shape without duplicates;
# (4) sparse_freq_fisher_chunked approximates the full-grid version;
# (5) a GPT-2-Medium-scale simulation over 8 batches takes < 60s (synthetic data, no network).
# Input: none
# Output: terminal output + exit code (0 = PASS)
# Upstream dependencies: torch, code/heuristics/freq_fisher_heatmap.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Unit tests of freq_fisher_heatmap."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # = code/
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from heuristics.freq_fisher_heatmap import (
    compute_freq_fisher,
    sparse_freq_fisher_chunked,
    sample_topk_indices_from_heatmap,
    heatmap_overlap_iou,
)


# ------------------- helpers --------------------
class _ToyModel(nn.Module):
    """A two-layer MLP + a simple LM head, for offline testing."""

    def __init__(self, vocab=100, d=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.l1 = nn.Linear(d, d)
        self.l2 = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab)
        self.vocab = vocab

    def forward(self, input_ids, labels=None):
        x = self.embed(input_ids)
        x = torch.relu(self.l1(x))
        x = torch.relu(self.l2(x))
        logits = self.head(x)
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.vocab), labels.view(-1), ignore_index=-100,
            )
            class _Out: pass
            o = _Out(); o.loss = loss; o.logits = logits
            return o
        return logits


def _toy_dataloader(n_batches=8, B=4, T=16, vocab=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_batches):
        ids = torch.randint(0, vocab, (B, T), generator=g)
        labels = torch.randint(0, vocab, (B, T), generator=g)
        yield {"input_ids": ids, "labels": labels}


# ------------------- tests --------------------
def test_shape_and_nonneg():
    torch.manual_seed(0)
    model = _ToyModel(d=64)
    heat = compute_freq_fisher(model, _toy_dataloader(8), ["l1", "l2"], n_batches=4, verbose=False)
    assert set(heat.keys()) == {"l1", "l2"}
    for n, h in heat.items():
        assert h.shape == (64, 64), f"{n} shape mismatch: {h.shape}"
        assert (h >= 0).all().item(), f"{n} contains negative values"
    print("[PASS] test_shape_and_nonneg")


def test_topk_selection():
    H = torch.zeros(32, 32)
    H[5, 7] = 9.0; H[10, 11] = 8.0; H[2, 3] = 7.0
    idx2d = sample_topk_indices_from_heatmap(H, k=3)
    assert idx2d.shape == (2, 3)
    pairs = set((int(idx2d[0, i]), int(idx2d[1, i])) for i in range(3))
    assert pairs == {(5, 7), (10, 11), (2, 3)}, f"got {pairs}"
    # exclude_dc test
    H2 = torch.zeros(32, 32); H2[0, 0] = 100; H2[1, 1] = 5
    idx2 = sample_topk_indices_from_heatmap(H2, k=1, exclude_dc=True)
    assert int(idx2[0, 0]) == 1 and int(idx2[1, 0]) == 1
    print("[PASS] test_topk_selection")


def test_chunked_close_to_full():
    """Chunked FFT and full-grid FFT should be highly correlated in energy rank (high top-k IoU)."""
    torch.manual_seed(1)
    model = _ToyModel(d=64)
    full = compute_freq_fisher(model, _toy_dataloader(4, seed=1),
                               ["l1"], n_batches=4, verbose=False)
    # Rebuild the same model + the same dataloader and run the chunked version
    torch.manual_seed(1)
    model2 = _ToyModel(d=64)
    chunked = sparse_freq_fisher_chunked(model2, _toy_dataloader(4, seed=1),
                                         ["l1"], n_batches=4, chunk=32, verbose=False)
    iou = heatmap_overlap_iou(full["l1"], chunked["l1"], k=200)
    print(f"  IoU(top-200, full vs chunked) = {iou:.3f}")
    assert iou > 0.30, f"IoU between chunked and full top-200 is too low ({iou:.3f}); the logic may be wrong"
    print("[PASS] test_chunked_close_to_full")


def test_gpt2_scale_runtime():
    """8 batches on a single (1024, 1024)-scale layer should take < 60s (CPU)."""
    torch.manual_seed(2)
    d = 1024
    model = nn.Sequential(nn.Linear(d, d, bias=False))  # A single Linear, a scaled-down imitation of attn.c_attn
    model.eval()
    # Note: nn.Sequential cannot be called directly as model(**batch); wrap it
    class _W(nn.Module):
        def __init__(self): super().__init__(); self.lin0 = nn.Linear(d, d, bias=False)
        def forward(self, x, labels=None):
            y = self.lin0(x)
            loss = (y - x).pow(2).mean()
            class _O: pass
            o = _O(); o.loss = loss; o.logits = y
            return o
    m = _W()

    def _gen():
        for _ in range(8):
            yield {"x": torch.randn(2, d)}

    t0 = time.time()
    heat = compute_freq_fisher(m, _gen(), ["lin0"], n_batches=8, verbose=False)
    dt = time.time() - t0
    print(f"  scale runtime: {dt:.2f}s, heat shape = {heat['lin0'].shape}")
    assert heat["lin0"].shape == (d, d)
    assert dt < 60.0, f"time {dt:.1f}s exceeds the 60s threshold"
    print("[PASS] test_gpt2_scale_runtime")


# ------------------- main --------------------
def main():
    test_shape_and_nonneg()
    test_topk_selection()
    test_chunked_close_to_full()
    test_gpt2_scale_runtime()
    print("\n[ALL PASS] freq_fisher_heatmap unit tests")


if __name__ == "__main__":
    main()
