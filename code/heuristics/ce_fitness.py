# ============================================================================
# File: heuristics/ce_fitness.py
# Purpose: CEFitnessEvaluator, the core fitness evaluator of HeuFouFT.
# Given a candidate solution (a frequency-selection scheme per layer), its fitness is evaluated as follows:
# (1) build a FourierFT fine-tuning model from the candidate (external_indices injection);
# (2) run a small-batch fine-tune of at most 200 steps on a subset of at most 2% of the training data;
# (3) compute the mean cross-entropy on a fixed validation subset of 500 examples;
# (4) return -CE (larger is better).
# Input: model_factory / fourier_config / train_subset / val_subset / max_steps<=200
# Output: float (-mean CE)
# Upstream dependencies: torch, code/fourier_ft/
# Downstream users: code/heuristics/{ga_sa,pso,cs}.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Fitness evaluator based on a real small-batch CE loss."""
from __future__ import annotations

import random
import time
from statistics import mean, stdev
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from utils_device import empty_cache

Solution = Dict[str, torch.Tensor]   # layer_name -> [2, n_freq] LongTensor


def _resolve(model: nn.Module, dotted: str) -> nn.Module:
    cur = model
    for tok in dotted.split("."):
        cur = getattr(cur, tok)
    return cur


def _set_parent_attr(model: nn.Module, dotted: str, new_module: nn.Module):
    parts = dotted.split(".")
    parent = model
    for tok in parts[:-1]:
        parent = getattr(parent, tok)
    setattr(parent, parts[-1], new_module)


def inject_fourierft_with_indices(
    model: nn.Module, solution: Solution, scaling: float, init_weights: bool = True,
    adapter_name: str = "default", random_loc_seed: int = 0,
) -> nn.Module:
    """For every layer specified by solution in model (nn.Linear or transformers.Conv1D),
    wrap it as a FourierFTLinear (external_indices injection).

    GPT-2's c_attn / c_proj / mlp.c_fc / mlp.c_proj are all transformers.pytorch_utils.Conv1D,
    whose weight.shape = [in_features, out_features] (transposed relative to nn.Linear).
    FourierFTLayer stores indices on a [out, in] grid internally; solution was normalized by _compute_fisher_for_module
    in heufouft_simple.py, so the indices arriving here are already [2, n] as [out_row, in_col].
    The base_layer of FourierFTLinear accepts any layer with a weight attribute; update_layer infers in/out from
    base_layer.weight.shape (Conv1D is handled inside fourier_ft/layer.py).
    """
    from fourier_ft.layer import FourierFTLinear  # Defer the import to avoid a circular dependency
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
    except Exception:
        _HFConv1D = None
    _LINEAR_LIKE = (nn.Linear,) + ((_HFConv1D,) if _HFConv1D is not None else ())

    for name, indices in solution.items():
        target = _resolve(model, name)
        if not isinstance(target, _LINEAR_LIKE):
            raise TypeError(
                f"target {name} is not an nn.Linear / transformers Conv1D ({type(target)})"
            )
        n_freq = int(indices.shape[1])
        new_layer = FourierFTLinear(
            base_layer=target, adapter_name=adapter_name, n_frequency=n_freq,
            scaling=scaling, init_weights=init_weights, random_loc_seed=random_loc_seed,
        )
        # Override the default randperm indices with the external_indices argument of update_layer
        new_layer.update_layer(
            adapter_name=adapter_name, n_frequency=n_freq, scaling=scaling,
            init_weights=init_weights, random_loc_seed=random_loc_seed,
            external_indices=indices,
        )
        _set_parent_attr(model, name, new_layer)
    return model


class CEFitnessEvaluator:
    """Multi-seed, variable-fidelity CE fitness evaluator with common random numbers.

    All candidates use the same initialization, data order, and dropout RNG under the same ``seeds``,
    so that evaluation order is not confounded with candidate quality. ``evaluate`` returns the mean, standard error, and a conservative score;
    ``__call__`` keeps the float interface required by the older searchers.
    """

    def __init__(
        self,
        model_factory: Callable[[], nn.Module],
        train_subset: List,
        val_subset: List,
        scaling: float = 0.1,
        max_steps: int = 150,
        lr: float = 2e-4,
        device: Optional[torch.device] = None,
        deterministic_seed: bool = True,
        seeds: Sequence[int] = (42,),
        uncertainty_penalty: float = 0.0,
        verbose: bool = False,
    ):
        if not 1 <= max_steps <= 200:
            raise ValueError("max_steps must be in [1, 200]")
        if not seeds:
            raise ValueError("seeds must not be empty")
        self.model_factory = model_factory
        self.train_subset = list(train_subset)
        self.val_subset = list(val_subset)
        self.scaling = scaling
        self.max_steps = max_steps
        self.lr = lr
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.deterministic_seed = deterministic_seed
        self.seeds = tuple(int(s) for s in seeds)
        self.uncertainty_penalty = float(uncertainty_penalty)
        self.verbose = verbose
        self._call_count = 0
        self.last_result: Optional[dict] = None

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "npu"):
            try:
                torch.npu.manual_seed_all(seed)
            except Exception:
                pass

    def _train_then_eval(self, model: nn.Module, max_steps: int) -> float:
        for p in model.parameters():
            p.requires_grad = False
        n_train = 0
        for n, p in model.named_parameters():
            if "fourierft_spectrum" in n:
                p.requires_grad = True
                n_train += p.numel()
        if n_train == 0:
            raise RuntimeError("no fourierft_spectrum parameter found; the inject stage failed")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=self.lr)

        model.train()
        train_iter = iter(self.train_subset)
        for _ in range(max_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_subset)
                batch = next(train_iter)
            batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss if hasattr(out, "loss") and out.loss is not None else _ce_from_logits(out, batch)
            loss.backward()
            opt.step()

        model.eval()
        ce_total, n_chunks = 0.0, 0
        with torch.no_grad():
            for batch in self.val_subset:
                batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                out = model(**batch)
                if hasattr(out, "loss") and out.loss is not None:
                    bsz = batch["input_ids"].shape[0] if "input_ids" in batch else 1
                    ce_total += float(out.loss.item()) * bsz
                    n_chunks += bsz
                else:
                    ce_total += float(_ce_from_logits(out, batch).item())
                    n_chunks += 1
        return ce_total / max(1, n_chunks)

    def evaluate(
        self,
        solution: Solution,
        max_steps: Optional[int] = None,
        seeds: Optional[Sequence[int]] = None,
    ) -> dict:
        steps = int(max_steps if max_steps is not None else self.max_steps)
        if not 1 <= steps <= 200:
            raise ValueError("the evaluation fidelity must be in [1, 200] steps")
        eval_seeds = tuple(int(s) for s in (seeds if seeds is not None else self.seeds))
        if not eval_seeds:
            raise ValueError("the evaluation seeds must not be empty")

        t0 = time.time()
        fitnesses = []
        for seed in eval_seeds:
            if self.deterministic_seed:
                self._set_seed(seed)
            model = self.model_factory().to(self.device)
            inject_fourierft_with_indices(
                model, solution, scaling=self.scaling, init_weights=True,
                adapter_name="default", random_loc_seed=seed,
            )
            avg_ce = self._train_then_eval(model, max_steps=steps)
            fitnesses.append(-avg_ce)
            del model
            empty_cache()

        fitness_mean = float(mean(fitnesses))
        fitness_se = float(stdev(fitnesses) / len(fitnesses) ** 0.5) if len(fitnesses) > 1 else 0.0
        result = {
            "fitness": fitness_mean - self.uncertainty_penalty * fitness_se,
            "fitness_mean": fitness_mean,
            "fitness_se": fitness_se,
            "per_seed": dict(zip(eval_seeds, fitnesses)),
            "max_steps": steps,
            "elapsed_sec": time.time() - t0,
        }
        self._call_count += 1
        self.last_result = result
        if self.verbose:
            print(
                f"  [CEFit #{self._call_count}] steps={steps} mean={fitness_mean:.4f} "
                f"se={fitness_se:.4f} elapsed={result['elapsed_sec']:.1f}s"
            )
        return result

    def __call__(self, solution: Solution) -> float:
        return float(self.evaluate(solution)["fitness"])


def _ce_from_logits(out, batch) -> torch.Tensor:
    logits = out.logits if hasattr(out, "logits") else out
    labels = batch.get("labels")
    if labels is None:
        raise ValueError("the batch has no labels")
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1), ignore_index=-100,
    )
