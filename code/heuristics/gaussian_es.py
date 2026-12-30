"""Multi-fidelity (mu+lambda) discrete evolution strategy on fixed-cardinality 2D frequency sets."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .search_base import (
    BaseSearcher,
    Evaluated,
    SearchSpace,
    Solution,
    heatmap_seeded_solution,
    random_solution,
)


def solution_key(solution: Solution) -> Tuple:
    """A stable candidate key that does not depend on the order of the frequency columns."""
    return tuple(
        (name, tuple(sorted(map(tuple, indices.t().cpu().tolist()))))
        for name, indices in sorted(solution.items())
    )


def solution_jaccard(a: Solution, b: Solution) -> float:
    values = []
    for name in a:
        sa = set(map(tuple, a[name].t().cpu().tolist()))
        sb = set(map(tuple, b[name].t().cpu().tolist()))
        values.append(len(sa & sb) / max(1, len(sa | sb)))
    return float(np.mean(values)) if values else 1.0


def gaussian_swap_solution(
    solution: Solution,
    space: SearchSpace,
    rng: np.random.Generator,
    sigma: float,
    swap_ratio: float,
    uniform_point_prob: float = 0.2,
) -> Solution:
    """Apply toroidal 2D Gaussian displacements to a few selected points, with a small probability of global uniform replacement."""
    mutated: Solution = {}
    for layer in space.layers:
        current = solution[layer.name].clone().cpu()
        k = current.shape[1]
        n_swap = min(k, max(1, int(round(k * swap_ratio))))
        positions = rng.choice(k, size=n_swap, replace=False)
        occupied = set(map(tuple, current.t().tolist()))

        for pos in positions:
            old = (int(current[0, pos]), int(current[1, pos]))
            occupied.discard(old)
            replacement = None
            for _ in range(32):
                if rng.random() < uniform_point_prob:
                    row = int(rng.integers(layer.out_features))
                    col = int(rng.integers(layer.in_features))
                else:
                    dr, dc = np.rint(rng.normal(0.0, sigma, size=2)).astype(np.int64)
                    if dr == 0 and dc == 0:
                        dr = 1 if rng.random() < 0.5 else -1
                    row = (old[0] + int(dr)) % layer.out_features
                    col = (old[1] + int(dc)) % layer.in_features
                if (row, col) not in occupied:
                    replacement = (row, col)
                    break
            if replacement is None:
                available = np.setdiff1d(
                    np.arange(layer.total_grid),
                    np.fromiter((r * layer.in_features + c for r, c in occupied), dtype=np.int64),
                    assume_unique=False,
                )
                flat = int(rng.choice(available))
                replacement = (flat // layer.in_features, flat % layer.in_features)
            current[0, pos], current[1, pos] = replacement
            occupied.add(replacement)
        mutated[layer.name] = current.long()
    return mutated


class DiscreteGaussianESSearcher(BaseSearcher):
    """Discrete (mu+lambda)-ES with multi-fidelity elimination, adaptive step size, and stagnation restarts."""

    def __init__(
        self,
        space: SearchSpace,
        fitness_fn,
        n_iter: int = 10,
        seed: int = 0,
        heatmaps: Optional[Dict[str, torch.Tensor]] = None,
        log_every: int = 1,
        mu: int = 4,
        lambda_: int = 16,
        fidelities: Sequence[int] = (20, 80, 200),
        promotion_fraction: float = 1 / 3,
        fitness_seeds: Sequence[int] = (42,),
        final_seeds: Sequence[int] = (42, 43, 44),
        sigma: float = 8.0,
        sigma_min: float = 1.0,
        sigma_max: float = 64.0,
        sigma_growth: float = 1.5,
        sigma_decay: float = 0.82,
        swap_ratio: float = 0.05,
        uniform_child_prob: float = 0.2,
        restart_child_prob: float = 0.1,
        uniform_point_prob: float = 0.2,
        stagnation_patience: int = 4,
        novelty_weight: float = 0.0,
        init_strategy: str = "mixed",
    ):
        super().__init__(space, fitness_fn, n_iter, seed, heatmaps, log_every, init_strategy)
        if mu < 1 or lambda_ < mu:
            raise ValueError("1 <= mu <= lambda is required")
        if not fidelities or sorted(set(fidelities)) != list(fidelities):
            raise ValueError("fidelities must be strictly increasing and distinct")
        if any(not 1 <= int(v) <= 200 for v in fidelities):
            raise ValueError("all fidelities must lie in [1, 200]")
        self.mu = int(mu)
        self.lambda_ = int(lambda_)
        self.fidelities = tuple(int(v) for v in fidelities)
        self.promotion_fraction = float(promotion_fraction)
        self.fitness_seeds = tuple(int(v) for v in fitness_seeds)
        self.final_seeds = tuple(int(v) for v in final_seeds)
        self.sigma = float(sigma)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_growth = float(sigma_growth)
        self.sigma_decay = float(sigma_decay)
        self.swap_ratio = float(swap_ratio)
        self.uniform_child_prob = float(uniform_child_prob)
        self.restart_child_prob = float(restart_child_prob)
        self.uniform_point_prob = float(uniform_point_prob)
        self.stagnation_patience = int(stagnation_patience)
        self.novelty_weight = float(novelty_weight)
        self._cache: Dict[Tuple, dict] = {}
        self._solutions: Dict[Tuple, Solution] = {}
        self._records: Dict[Tuple, List[dict]] = {}

    def _mixed_seed(self, index: int) -> Solution:
        if index == 0 and self.heatmaps:
            return heatmap_seeded_solution(self.space, self.heatmaps, self.rng, p_topk=0.3)
        return random_solution(self.space, self.rng)

    def _evaluate(self, solution: Solution, fidelity: int, final: bool = False) -> Evaluated:
        return self._evaluate_many([solution], fidelity, final=final)[0]

    def _evaluate_many(
        self, solutions: List[Solution], fidelity: int, final: bool = False,
    ) -> List[Evaluated]:
        """Evaluate candidates in batches; use the parallel path when fitness_fn supports evaluate_batch.

        Cache hits are reused directly, misses are collected and evaluated in one batch,
        then everything is archived and best_so_far is updated.
        """
        seeds = self.final_seeds if final else self.fitness_seeds
        results: List[Optional[dict]] = [None] * len(solutions)
        pending: List[tuple] = []
        for idx, sol in enumerate(solutions):
            key = (solution_key(sol), int(fidelity), tuple(seeds))
            if key in self._cache:
                hit = dict(self._cache[key])
                hit["cached"] = True
                results[idx] = hit
            else:
                pending.append((idx, sol, key))

        if pending:
            import time as _time
            started = _time.time()
            if hasattr(self.fitness_fn, "evaluate_batch"):
                stats_list = self.fitness_fn.evaluate_batch(
                    [sol for _, sol, _ in pending], int(fidelity), seeds,
                )
            else:
                stats_list = []
                for _, sol, _ in pending:
                    if hasattr(self.fitness_fn, "evaluate"):
                        stats_list.append(
                            self.fitness_fn.evaluate(sol, max_steps=fidelity, seeds=seeds)
                        )
                    else:
                        value = float(self.fitness_fn(sol))
                        stats_list.append(
                            {"fitness": value, "fitness_mean": value, "fitness_se": 0.0}
                        )
            elapsed = _time.time() - started
            for (idx, sol, key), stats in zip(pending, stats_list):
                stats = dict(stats)
                stats["cached"] = False
                stats["wall_sec"] = stats.get("wall_sec", elapsed / max(1, len(pending)))
                self._cache[key] = stats
                fresh = dict(stats)
                fresh["cached"] = True
                results[idx] = fresh

        evaluated: List[Evaluated] = []
        for sol, stats in zip(solutions, results):
            assert stats is not None
            candidate_key = solution_key(sol)
            self._solutions[candidate_key] = {
                name: indices.detach().cpu().clone() for name, indices in sol.items()
            }
            record = {k: v for k, v in stats.items() if k != "per_seed"}
            record["per_seed"] = dict(stats.get("per_seed", {}))
            if record not in self._records.setdefault(candidate_key, []):
                self._records[candidate_key].append(record)
            value = float(stats["fitness"])
            if self._best_so_far is None or value > self._best_so_far:
                self._best_so_far = value
            evaluated.append(Evaluated(solution=sol, fitness=value, aux=stats))
        return evaluated

    def _successive_halving(
        self, solutions: List[Solution], final_confirmation: bool = False,
    ) -> List[Evaluated]:
        active = list({solution_key(s): s for s in solutions}.values())
        evaluated: List[Evaluated] = []
        for stage, fidelity in enumerate(self.fidelities):
            final_stage = stage == len(self.fidelities) - 1
            evaluated = self._evaluate_many(
                active, fidelity, final=final_confirmation and final_stage,
            )
            evaluated.sort(key=lambda item: item.fitness, reverse=True)
            self.history.extend({
                "iter": len(self.history) + 1,
                "fidelity": fidelity,
                "fitness": item.fitness,
                "fitness_mean": item.aux.get("fitness_mean", item.fitness),
                "fitness_se": item.aux.get("fitness_se", 0.0),
                "best_so_far": self._best_so_far,
                "sigma": self.sigma,
            } for item in evaluated)
            if not final_stage:
                keep = max(self.mu, int(math.ceil(len(evaluated) * self.promotion_fraction)))
                active = [item.solution for item in evaluated[:keep]]
        return evaluated

    def _select_parents(self, candidates: List[Evaluated]) -> List[Evaluated]:
        unique = {solution_key(item.solution): item for item in candidates}
        remaining = sorted(unique.values(), key=lambda item: item.fitness, reverse=True)
        selected: List[Evaluated] = []
        while remaining and len(selected) < self.mu:
            if not selected or self.novelty_weight <= 0:
                chosen = remaining[0]
            else:
                chosen = max(
                    remaining,
                    key=lambda item: item.fitness + self.novelty_weight * (
                        1.0 - max(solution_jaccard(item.solution, p.solution) for p in selected)
                    ),
                )
            selected.append(chosen)
            remaining = [item for item in remaining if item is not chosen]
        return selected

    def _child(self, parent: Solution) -> Solution:
        draw = self.rng.random()
        if draw < self.restart_child_prob:
            return random_solution(self.space, self.rng)
        if draw < self.restart_child_prob + self.uniform_child_prob:
            return gaussian_swap_solution(
                parent, self.space, self.rng, self.sigma, self.swap_ratio,
                uniform_point_prob=1.0,
            )
        return gaussian_swap_solution(
            parent, self.space, self.rng, self.sigma, self.swap_ratio,
            uniform_point_prob=self.uniform_point_prob,
        )

    def candidate_archive(self) -> List[dict]:
        """Return the candidates and multi-fidelity statistics, suitable for ``torch.save``."""
        archive = []
        for key, solution in self._solutions.items():
            records = sorted(
                self._records.get(key, []),
                key=lambda item: (int(item.get("max_steps", 0)), float(item.get("fitness", -math.inf))),
            )
            archive.append({"solution": solution, "records": records})
        archive.sort(
            key=lambda item: max(
                (float(r.get("fitness", -math.inf)) for r in item["records"]),
                default=-math.inf,
            ),
            reverse=True,
        )
        return archive

    def run(self) -> Evaluated:
        parents = self._select_parents(
            self._successive_halving([self._mixed_seed(i) for i in range(self.lambda_)])
        )
        best = parents[0]
        stagnation = 0

        for generation in range(1, self.n_iter + 1):
            children = [self._child(parents[i % len(parents)].solution) for i in range(self.lambda_)]
            offspring = self._successive_halving(children)
            next_parents = self._select_parents(parents + offspring)
            next_best = next_parents[0]
            improved = next_best.fitness > best.fitness + 1e-12
            if improved:
                best = next_best
                stagnation = 0
                self.sigma = max(self.sigma_min, self.sigma * self.sigma_decay)
            else:
                stagnation += 1
                self.sigma = min(self.sigma_max, self.sigma * self.sigma_growth)

            if stagnation >= self.stagnation_patience:
                restart_count = max(1, self.mu // 2)
                restarts = self._successive_halving(
                    [random_solution(self.space, self.rng) for _ in range(restart_count)]
                )
                next_parents = self._select_parents(next_parents + restarts)
                stagnation = 0
            parents = next_parents
            if self.log_every and generation % self.log_every == 0:
                print(
                    f"  [GaussianES] gen={generation}/{self.n_iter} "
                    f"best={best.fitness:.6f} sigma={self.sigma:.2f} cache={len(self._cache)}"
                )

        confirmed = self._successive_halving(
            [parent.solution for parent in parents], final_confirmation=True,
        )
        if self.log_every:
            print(
                f"  [GaussianES] final confirmation done: "
                f"best={max(item.fitness for item in confirmed):.6f} "
                f"candidates={len(self._solutions)} cache={len(self._cache)}"
            )
        return max(confirmed, key=lambda item: item.fitness)
