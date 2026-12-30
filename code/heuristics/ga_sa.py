# ============================================================================
# File: heuristics/ga_sa.py
# Purpose: hybrid Genetic Algorithm + Simulated Annealing search (one of the three HeuFouFT variants)
# Input: SearchSpace + FitnessFn + optional heatmaps (Fisher prior)
# Output: Evaluated (best solution + fitness)
# Upstream dependencies: search_base.py, freq_fisher_heatmap.py
# Downstream users: experiments/run.py, code/heuristics/end_to_end.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""GA-SA searcher: population + crossover + temperature annealing + elitism.

The simplified version follows the original paper:
  - random pairing and crossover in every generation;
  - offspring replace/are kept under the SA acceptance rule;
  - the temperature decays as t_i = T_0 * cooling^i;
  - the heatmap prior affects initialization and mutation density.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .search_base import (
    BaseSearcher, Evaluated, Solution, perturb_solution, crossover_solutions,
    random_solution,
)


class GASASearcher(BaseSearcher):
    def __init__(self, *args, pop_size: int = 12, T0: float = 1.0, cooling: float = 0.92,
                 swap_ratio: float = 0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.pop_size = pop_size
        self.T0 = T0
        self.cooling = cooling
        self.swap_ratio = swap_ratio

    def run(self) -> Evaluated:
        # Initialize the population: population[0] comes from _seed_solution (controlled by init_strategy),
        # all other positions are always random (to keep population diversity)
        population: list[tuple[Solution, float]] = []
        for i in range(self.pop_size):
            sol = self._seed_solution() if i == 0 else random_solution(self.space, self.rng)
            population.append((sol, self._eval(sol)))
        population.sort(key=lambda x: -x[1])
        best_sol, best_fit = population[0]
        T = self.T0

        for it in range(self.n_iter):
            # Pick two parents (roulette-wheel selection simplified to a random choice from the top 2/3)
            top_n = max(2, int(self.pop_size * 0.66))
            parents_idx = self.rng.choice(top_n, size=2, replace=False)
            p1 = population[parents_idx[0]][0]; p2 = population[parents_idx[1]][0]
            child = crossover_solutions(p1, p2, self.space, self.rng)
            child = perturb_solution(child, self.space, self.rng, swap_ratio=self.swap_ratio)
            child_fit = self._eval(child)

            # SA acceptance: accept if better than the worst parent; otherwise accept with probability exp((Δ)/T)
            worst_idx = max(range(self.pop_size), key=lambda i: -population[i][1])
            worst_fit = population[worst_idx][1]
            delta = child_fit - worst_fit
            accept = (delta > 0) or (self.rng.random() < math.exp(min(0.0, delta) / max(T, 1e-6)))
            if accept:
                population[worst_idx] = (child, child_fit)
                if child_fit > best_fit:
                    best_sol, best_fit = child, child_fit

            T *= self.cooling
            if (it + 1) % self.log_every == 0:
                print(f"[GA-SA iter {it+1}/{self.n_iter}] best_fit={best_fit:.4f} T={T:.4f}")

        # Warning: a history much shorter than expected (pop_size + n_iter) suggests an external early stop
        expected_evals = self.pop_size + self.n_iter
        if len(self.history) < expected_evals * 0.5:
            print(f"[GA-SA WARN] history length {len(self.history)} < expected {expected_evals} "
                  f"(possibly terminated early by the caller or misconfigured by the caller; please check)")

        return Evaluated(solution=best_sol, fitness=best_fit, aux={"history": self.history})
