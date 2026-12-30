# ============================================================================
# File: heuristics/end_to_end.py
# Purpose: end-to-end smoke test of HeuFouFT (Fisher prior -> heuristic search -> final training).
# It shows the complete calling pattern of CEFitnessEvaluator + the three searchers (GA-SA/PSO/CS)
# and is a simplified precursor of experiments/run.py.
# Input:
#   --search {ga_sa, pso, cs}
#   --n_iter 20
#   --pop 8
#   --n_freq 1000
#   --device cpu/cuda
#   --output_dir results/smoke_test/
# Output:
#   - results/smoke_test/best_solution.pt
#   - results/smoke_test/search_history.json
# - training log (stdout)
# Upstream dependencies: torch, code/fourier_ft/, code/heuristics/*
# Downstream users: experiments/run.py (which re-expresses the same pipeline in yaml form)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
#
# Note: this smoke entry uses a toy model + toy data by default, to verify the pipeline end to end without a GPU or HF datasets;
# switching to the real GPT-2-Medium + E2E only requires replacing model_factory
# and train_subset / val_subset.
# ============================================================================
"""End-to-end smoke test: Fisher heatmap -> search -> save the best solution."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # = code/
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import numpy as np

from heuristics import (
    LayerSpec, SearchSpace,
    GASASearcher, PSOSearcher, CSSearcher,
    CEFitnessEvaluator,
    compute_freq_fisher,
)


# ---------------------- toy model & data ----------------------
class _ToyLM(nn.Module):
    """A small LM with the same structure as in test_freq_fisher.py; attn_q imitates GPT-2's c_attn."""

    def __init__(self, vocab=100, d=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.attn_q = nn.Linear(d, d)  # <-- the target layer we inject
        self.head = nn.Linear(d, vocab)
        self.vocab = vocab

    def forward(self, input_ids, labels=None):
        x = self.embed(input_ids)
        x = torch.relu(self.attn_q(x))
        logits = self.head(x)
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.vocab), labels.view(-1), ignore_index=-100,
            )
            class _Out: pass
            o = _Out(); o.loss = loss; o.logits = logits
            return o
        return logits


def _toy_dataloader(n=20, B=4, T=16, vocab=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        out.append({
            "input_ids": torch.randint(0, vocab, (B, T), generator=g),
            "labels":    torch.randint(0, vocab, (B, T), generator=g),
        })
    return out


# ---------------------- main ----------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--search", choices=["ga_sa", "pso", "cs"], default="ga_sa")
    p.add_argument("--n_iter", type=int, default=10)
    p.add_argument("--pop", type=int, default=6)
    p.add_argument("--n_freq", type=int, default=200)
    p.add_argument("--max_steps", type=int, default=30)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output_dir", default="results/smoke_test")
    args = p.parse_args()

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # 1. Build the base-model factory
    def model_factory():
        torch.manual_seed(0)
        m = _ToyLM(d=64)
        return m

    # 2. Data
    train = _toy_dataloader(n=20, seed=1)
    val = _toy_dataloader(n=5, seed=2)

    # 3. Compute the Fisher heatmap (zeroth-order prior)
    print("[Step 1] computing freq Fisher heatmap...")
    fisher_model = model_factory().to(device)
    fisher_train = [{k: v.to(device) for k, v in b.items()} for b in train[:8]]
    heat = compute_freq_fisher(
        fisher_model, fisher_train, target_layers=["attn_q"],
        n_batches=4, device=device, verbose=False,
    )
    del fisher_model
    print(f"  → fisher heatmap shapes: {[ (k, v.shape) for k, v in heat.items() ]}")

    # 4. Define the search space
    space = SearchSpace(layers=[
        LayerSpec(name="attn_q", out_features=64, in_features=64, n_freq=args.n_freq),
    ])

    # 5. Build the fitness evaluator
    evaluator = CEFitnessEvaluator(
        model_factory=model_factory,
        train_subset=train, val_subset=val,
        scaling=0.1, max_steps=args.max_steps, lr=2e-3,
        device=device, deterministic_seed=True, verbose=False,
    )

    # 6. Run the search
    print(f"[Step 2] running {args.search} ...")
    cls = {"ga_sa": GASASearcher, "pso": PSOSearcher, "cs": CSSearcher}[args.search]
    kw = {"pop_size" if args.search == "ga_sa" else "n_particles" if args.search == "pso" else "n_nests": args.pop}
    searcher = cls(
        space=space, fitness_fn=evaluator,
        n_iter=args.n_iter, seed=0, heatmaps=heat, log_every=1, **kw,
    )
    t0 = time.time()
    res = searcher.run()
    print(f"\n[Done] best fitness = {res.fitness:.4f}    elapsed = {time.time()-t0:.1f}s")

    # 7. Save
    torch.save({"solution": res.solution, "fitness": res.fitness}, out_dir / "best_solution.pt")
    (out_dir / "search_history.json").write_text(json.dumps({
        "search": args.search, "n_iter": args.n_iter, "pop": args.pop,
        "n_freq": args.n_freq, "best_fitness": res.fitness,
        "history": [{"iter": h["iter"], "fitness": h["fitness"]} for h in searcher.history],
    }, indent=2))
    print(f"[saved] {out_dir/'best_solution.pt'}  /  {out_dir/'search_history.json'}")


if __name__ == "__main__":
    main()
