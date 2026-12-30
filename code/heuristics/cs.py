# ============================================================================
# File: heuristics/cs.py
# Purpose: Cuckoo Search searcher (the third of the three HeuFouFT variants)
# Input: SearchSpace + FitnessFn + optional heatmaps
# Output: Evaluated
# Upstream dependencies: search_base.py
# Downstream users: experiments/run.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Discrete Cuckoo Search:

  - a population of N nests (solutions);
  - each generation creates new solutions with Levy-flight-style heavy-tailed perturbations (a large swap_ratio with low probability);
  - some of the worst nests are replaced at random;
  - better nests have a higher probability of being kept.
"""
from __future__ import annotations

import math

import numpy as np

from .search_base import (
    BaseSearcher, Evaluated, perturb_solution, random_solution,
)


def _levy_swap_ratio(rng: np.random.Generator, scale: float = 0.05, alpha: float = 1.5) -> float:
    """Levy-like step: mostly small moves, occasionally a long one."""
    u = rng.standard_normal()
    v = abs(rng.standard_normal()) + 1e-6
    step = scale * (u / (v ** (1.0 / alpha)))
    return float(min(0.4, max(0.005, abs(step))))


class CSSearcher(BaseSearcher):
    def __init__(self, *args, n_nests: int = 10, pa: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_nests = n_nests
        self.pa = pa

    def run(self) -> Evaluated:
        nests = []
        fits = []
        for i in range(self.n_nests):
            sol = self._seed_solution() if i == 0 else random_solution(self.space, self.rng)
            f = self._eval(sol)
            nests.append(sol); fits.append(f)
        order = sorted(range(self.n_nests), key=lambda i: -fits[i])
        best_idx = order[0]
        best_sol = nests[best_idx]; best_fit = fits[best_idx]

        for it in range(self.n_iter):
            # Levy flight: perturb from the best to produce a cuckoo
            sr = _levy_swap_ratio(self.rng)
            cuckoo = perturb_solution(best_sol, self.space, self.rng, swap_ratio=sr)
            cf = self._eval(cuckoo)
            # Compare with a randomly chosen nest; replace it if the cuckoo is better
            j = int(self.rng.integers(0, self.n_nests))
            if cf > fits[j]:
                nests[j] = cuckoo; fits[j] = cf
                if cf > best_fit:
                    best_sol, best_fit = cuckoo, cf

            # Replace some of the worst nests with probability pa
            n_replace = max(1, int(self.n_nests * self.pa))
            worst_idx_list = sorted(range(self.n_nests), key=lambda i: fits[i])[:n_replace]
            for w in worst_idx_list:
                new_nest = random_solution(self.space, self.rng)
                nf = self._eval(new_nest)
                nests[w] = new_nest; fits[w] = nf
                if nf > best_fit:
                    best_sol, best_fit = new_nest, nf

            if (it + 1) % self.log_every == 0:
                print(f"[CS iter {it+1}/{self.n_iter}] best_fit={best_fit:.4f}")

        return Evaluated(solution=best_sol, fitness=best_fit, aux={"history": self.history})
