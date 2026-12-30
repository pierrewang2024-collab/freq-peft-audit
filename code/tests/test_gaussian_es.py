"""Offline unit tests of the discrete Gaussian evolution searcher."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from heuristics.gaussian_es import (  # noqa: E402
    DiscreteGaussianESSearcher,
    gaussian_swap_solution,
    solution_key,
)
from heuristics.search_base import LayerSpec, SearchSpace, random_solution  # noqa: E402


class _QuadraticFitness:
    def __init__(self):
        self.calls = []

    def evaluate(self, solution, max_steps, seeds):
        self.calls.append((solution_key(solution), max_steps, tuple(seeds)))
        distance = 0.0
        for indices in solution.values():
            distance += float((indices.float() ** 2).sum())
        value = -distance
        return {
            "fitness": value,
            "fitness_mean": value,
            "fitness_se": 0.0,
            "max_steps": max_steps,
        }


def _space():
    return SearchSpace([
        LayerSpec("layer_a", 16, 12, 8),
        LayerSpec("layer_b", 9, 11, 6),
    ])


def test_gaussian_mutation_invariants():
    space = _space()
    rng = np.random.default_rng(7)
    original = random_solution(space, rng)
    mutated = gaussian_swap_solution(original, space, rng, sigma=3.0, swap_ratio=0.5)
    assert solution_key(original) != solution_key(mutated)
    for layer in space.layers:
        indices = mutated[layer.name]
        assert indices.shape == (2, layer.n_freq)
        assert len(set(map(tuple, indices.t().tolist()))) == layer.n_freq
        assert (indices[0] >= 0).all() and (indices[0] < layer.out_features).all()
        assert (indices[1] >= 0).all() and (indices[1] < layer.in_features).all()


def test_multifidelity_and_determinism():
    kwargs = dict(
        space=_space(), n_iter=2, seed=11, mu=2, lambda_=4,
        fidelities=(2, 4, 6), promotion_fraction=0.5,
        fitness_seeds=(42,), final_seeds=(42, 43),
        sigma=2.0, swap_ratio=0.25, stagnation_patience=2,
    )
    f1 = _QuadraticFitness()
    r1 = DiscreteGaussianESSearcher(fitness_fn=f1, **kwargs).run()
    f2 = _QuadraticFitness()
    r2 = DiscreteGaussianESSearcher(fitness_fn=f2, **kwargs).run()
    assert solution_key(r1.solution) == solution_key(r2.solution)
    assert r1.fitness == r2.fitness
    fidelities = {call[1] for call in f1.calls}
    assert fidelities == {2, 4, 6}
    assert any(call[2] == (42, 43) for call in f1.calls if call[1] == 6)


def main():
    test_gaussian_mutation_invariants()
    test_multifidelity_and_determinism()
    print("[ALL PASS] gaussian_es unit tests")


if __name__ == "__main__":
    main()
