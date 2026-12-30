# ============================================================================
# File: heuristics/search_base.py
# Purpose: common base of the HeuFouFT search algorithms:
# 1. SearchSolution: a candidate solution (a set of [2, n_freq] frequency indices per layer)
# 2. SearchSpace: search-space metadata (H/W dimensions per layer, how many k to select)
# 3. BaseSearcher: abstract iterative searcher defining the shared init/step/log interface
# Input: search space + fitness function
# Output: best SearchSolution
# Upstream dependencies: torch, numpy, code/heuristics/freq_fisher_heatmap.py
# Downstream users: code/heuristics/{ga_sa,pso,cs}.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Common abstractions of the HeuFouFT search algorithms.

Notation (aligned with the HeuFouFT paper):
    the solution of layer ℓ is E^(ℓ) ∈ Z^{2 × k_ℓ} (rows = row coordinates of the frequencies, columns = column coordinates);
    an individual (candidate) is the dictionary that string together the E of all layers.
"""
from __future__ import annotations

import abc
import dataclasses as dc
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


# ----------------------------------------------------------------------------
# Section: data structures
# ----------------------------------------------------------------------------
@dc.dataclass
class LayerSpec:
    name: str          # e.g. "transformer.h.0.attn.c_attn"
    out_features: int
    in_features: int
    n_freq: int  # Number of frequencies to select in this layer

    @property
    def total_grid(self) -> int:
        return self.out_features * self.in_features


@dc.dataclass
class SearchSpace:
    layers: List[LayerSpec]

    @property
    def total_n_freq(self) -> int:
        return sum(l.n_freq for l in self.layers)


# One solution: dict[layer_name -> LongTensor[2, n_freq]]
Solution = Dict[str, torch.Tensor]


@dc.dataclass
class Evaluated:
    solution: Solution
    fitness: float  # Larger is better (CE is a negative loss)
    aux: Optional[dict] = None


# ----------------------------------------------------------------------------
# Section: random generation of candidates / initialization from a heatmap
# ----------------------------------------------------------------------------
def random_solution(space: SearchSpace, rng: np.random.Generator) -> Solution:
    sol: Solution = {}
    for ls in space.layers:
        flat = rng.choice(ls.total_grid, size=ls.n_freq, replace=False)
        rows = flat // ls.in_features
        cols = flat % ls.in_features
        sol[ls.name] = torch.from_numpy(np.stack([rows, cols], axis=0)).long()
    return sol


def heatmap_seeded_solution(
    space: SearchSpace,
    heatmaps: Dict[str, torch.Tensor],
    rng: np.random.Generator,
    p_topk: float = 0.7,
) -> Solution:
    """Mixed strategy: a fraction p_topk of each layer is taken from the top-k of the heatmap, the rest is drawn at random.

    p_topk=1.0 -> fully greedy; p_topk=0.0 -> equivalent to random_solution.
    """
    from .freq_fisher_heatmap import sample_topk_indices_from_heatmap
    sol: Solution = {}
    for ls in space.layers:
        n_top = int(round(ls.n_freq * p_topk))
        n_rand = ls.n_freq - n_top
        if ls.name in heatmaps:
            top = sample_topk_indices_from_heatmap(heatmaps[ls.name], k=n_top)
            taken = set((int(top[0, i]), int(top[1, i])) for i in range(top.shape[1]))
        else:
            top = torch.zeros(2, 0, dtype=torch.long)
            taken = set()
        # Fill up randomly
        added = 0
        rest_rows, rest_cols = [], []
        while added < n_rand:
            need = n_rand - added
            cand_flat = rng.choice(ls.total_grid, size=need * 2, replace=False)  # Draw a few extra to avoid collisions
            for f in cand_flat:
                if added >= n_rand:
                    break
                r, c = int(f // ls.in_features), int(f % ls.in_features)
                if (r, c) in taken:
                    continue
                taken.add((r, c))
                rest_rows.append(r); rest_cols.append(c)
                added += 1
        rest_idx = torch.tensor([rest_rows, rest_cols], dtype=torch.long) if rest_rows \
            else torch.zeros(2, 0, dtype=torch.long)
        full = torch.cat([top, rest_idx], dim=1) if top.shape[1] > 0 else rest_idx
        # Truncate/extend to n_freq
        full = full[:, : ls.n_freq]
        sol[ls.name] = full
    return sol


# ----------------------------------------------------------------------------
# Section: neighborhood operations (shared by GA-SA / PSO / CS)
# ----------------------------------------------------------------------------
def perturb_solution(sol: Solution, space: SearchSpace, rng: np.random.Generator,
                     swap_ratio: float = 0.05) -> Solution:
    """Randomly replace a fraction of the frequencies of each layer to obtain a neighboring solution."""
    new: Solution = {}
    for ls in space.layers:
        cur = sol[ls.name]
        k = cur.shape[1]
        n_swap = max(1, int(round(k * swap_ratio)))
        # Which positions to replace
        swap_pos = rng.choice(k, size=n_swap, replace=False)
        existing = set(map(tuple, cur.t().tolist()))
        cur = cur.clone()
        for p in swap_pos:
            for _ in range(8):  # Retry at most 8 times
                f = int(rng.integers(0, ls.total_grid))
                r, c = f // ls.in_features, f % ls.in_features
                if (r, c) not in existing:
                    existing.discard((int(cur[0, p].item()), int(cur[1, p].item())))
                    cur[0, p] = r; cur[1, p] = c
                    existing.add((r, c))
                    break
        new[ls.name] = cur
    return new


def crossover_solutions(s1: Solution, s2: Solution, space: SearchSpace,
                        rng: np.random.Generator) -> Solution:
    """Uniform crossover per layer: each frequency is taken from s1 / s2 with 50% probability, then deduplicated and filled up."""
    new: Solution = {}
    for ls in space.layers:
        a, b = s1[ls.name], s2[ls.name]
        k = ls.n_freq
        mask = rng.random(k) < 0.5
        cand_pairs = []
        for i in range(k):
            src = a if mask[i] else b
            cand_pairs.append((int(src[0, i].item()), int(src[1, i].item())))
        # Deduplicate
        seen = set()
        uniq = []
        for p in cand_pairs:
            if p not in seen:
                seen.add(p); uniq.append(p)
        # Fill up to k
        while len(uniq) < k:
            f = int(rng.integers(0, ls.total_grid))
            r, c = f // ls.in_features, f % ls.in_features
            if (r, c) not in seen:
                seen.add((r, c)); uniq.append((r, c))
        new[ls.name] = torch.tensor(uniq, dtype=torch.long).t().contiguous()
    return new


# ----------------------------------------------------------------------------
# Section: abstract base class
# ----------------------------------------------------------------------------
FitnessFn = Callable[[Solution], float]


class BaseSearcher(abc.ABC):
    """Base class of all metaheuristic searchers.

    v3.5 additions:
      - init_strategy: controls whether PSO/GA-SA/CS share a heatmap-seeded initial solution.
        Default "heatmap" (the previous behavior),
        with "random" (fully random init) and "random_heatmap_30" as options.
      - history: records best_so_far in addition to the child fitness.
    """

    def __init__(
        self,
        space: SearchSpace,
        fitness_fn: FitnessFn,
        n_iter: int = 30,
        seed: int = 0,
        heatmaps: Optional[Dict[str, torch.Tensor]] = None,
        log_every: int = 1,
        init_strategy: str = "heatmap",
    ):
        self.space = space
        self.fitness_fn = fitness_fn
        self.n_iter = n_iter
        self.rng = np.random.default_rng(seed)
        self.heatmaps = heatmaps or {}
        self.log_every = log_every
        self.init_strategy = init_strategy
        self.history: List[dict] = []
        self._best_so_far: Optional[float] = None  # cumulative-best fitness tracker

    def _eval(self, sol: Solution) -> float:
        t = time.time()
        f = float(self.fitness_fn(sol))
        # Track the cumulative best (larger fitness is better, as in PSO/GA-SA/CS)
        if self._best_so_far is None or f > self._best_so_far:
            self._best_so_far = f
        self.history.append({
            "t": time.time() - t,
            "fitness": f,
            "best_so_far": self._best_so_far,
            "iter": len(self.history),
        })
        return f

    def _seed_solution(self) -> Solution:
        """Return a Solution allowed as an initial solution (controlled by init_strategy).

        - "heatmap" (default): heatmap-seeded if a heatmap is available, otherwise random.
        - "random": fully random init (no heatmap, maximum diversity).
        - "random_heatmap_30": 30% probability of sampling from the heatmap top-K, 70% random
          (a mild prior, to avoid the degenerate case of identical solutions across searchers).
        """
        s = (self.init_strategy or "heatmap").lower()
        if s == "random" or not self.heatmaps:
            return random_solution(self.space, self.rng)
        if s == "random_heatmap_30":
            if float(self.rng.random()) < 0.3:
                return heatmap_seeded_solution(self.space, self.heatmaps, self.rng)
            return random_solution(self.space, self.rng)
        # default: heatmap
        return heatmap_seeded_solution(self.space, self.heatmaps, self.rng)

    @abc.abstractmethod
    def run(self) -> Evaluated:
        ...
