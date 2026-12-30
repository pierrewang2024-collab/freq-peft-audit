# ============================================================================
# File: heuristics/pso.py
# Purpose: Particle Swarm Optimization searcher (the second of the three HeuFouFT variants)
# Input: SearchSpace + FitnessFn + optional heatmaps
# Output: Evaluated
# Upstream dependencies: search_base.py
# Downstream users: experiments/run.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""PSO searcher (discrete-index version):

Since the solution is a discrete set of frequencies, there is no true "velocity vector". Here the "velocity" is modeled as
the "fraction of frequencies willing to be replaced per generation", a real number in [0, swap_max] updated by the inertia / cognitive /
social terms.
"""
from __future__ import annotations

import numpy as np

from .search_base import BaseSearcher, Evaluated, perturb_solution, random_solution


class PSOSearcher(BaseSearcher):
    def __init__(self, *args, n_particles: int = 10,
                 w: float = 0.5, c1: float = 1.0, c2: float = 1.0,
                 swap_min: float = 0.01, swap_max: float = 0.20, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_particles = n_particles
        self.w = w; self.c1 = c1; self.c2 = c2
        self.swap_min = swap_min; self.swap_max = swap_max

    def run(self) -> Evaluated:
        # Particle state: current position (Solution) + personal best + its fitness + "velocity" v_i
        positions = []
        pbest = []
        pbest_fit = []
        velocities = []
        for i in range(self.n_particles):
            sol = self._seed_solution() if i == 0 else random_solution(self.space, self.rng)
            f = self._eval(sol)
            positions.append(sol); pbest.append(sol); pbest_fit.append(f)
            v = float(self.rng.uniform(self.swap_min, self.swap_max))
            velocities.append(v)
        gbest_idx = max(range(self.n_particles), key=lambda i: pbest_fit[i])
        gbest = pbest[gbest_idx]
        gbest_fit = pbest_fit[gbest_idx]

        for it in range(self.n_iter):
            for i in range(self.n_particles):
                r1 = float(self.rng.random()); r2 = float(self.rng.random())
                v_new = self.w * velocities[i] \
                        + self.c1 * r1 * (self.swap_min) \
                        + self.c2 * r2 * (self.swap_max - self.swap_min) * (1 - it / max(1, self.n_iter))
                v_new = float(np.clip(v_new, self.swap_min, self.swap_max))
                velocities[i] = v_new
                # Discrete position update: perturb the current position with swap_ratio = v_new; a high r1 leans toward pbest, a high r2 toward gbest
                source = pbest[i] if r1 > r2 else gbest
                # Use part of the frequencies of source + perturbation as the current position
                from .search_base import crossover_solutions
                cand = crossover_solutions(positions[i], source, self.space, self.rng)
                cand = perturb_solution(cand, self.space, self.rng, swap_ratio=v_new)
                f = self._eval(cand)
                positions[i] = cand
                if f > pbest_fit[i]:
                    pbest[i] = cand; pbest_fit[i] = f
                    if f > gbest_fit:
                        gbest = cand; gbest_fit = f
            if (it + 1) % self.log_every == 0:
                print(f"[PSO iter {it+1}/{self.n_iter}] gbest_fit={gbest_fit:.4f}")

        return Evaluated(solution=gbest, fitness=gbest_fit, aux={"history": self.history})
