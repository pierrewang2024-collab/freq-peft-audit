# ============================================================================
# File: heuristics/__init__.py
# Purpose: entry of the HeuFouFT heuristic-search package
# Input: package import
# Output: package-level symbols
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
from .freq_fisher_heatmap import (
    compute_freq_fisher,
    sample_topk_indices_from_heatmap,
    sparse_freq_fisher_chunked,
    heatmap_overlap_iou,
)
from .search_base import (
    LayerSpec, SearchSpace, Solution, Evaluated, BaseSearcher,
    random_solution, heatmap_seeded_solution,
    perturb_solution, crossover_solutions,
)
from .ce_fitness import CEFitnessEvaluator, inject_fourierft_with_indices
from .ga_sa import GASASearcher
from .pso import PSOSearcher
from .cs import CSSearcher
from .gaussian_es import DiscreteGaussianESSearcher, gaussian_swap_solution, solution_key
from .parallel_fitness import ParallelCEFitnessEvaluator

__all__ = [
    "compute_freq_fisher", "sample_topk_indices_from_heatmap",
    "sparse_freq_fisher_chunked", "heatmap_overlap_iou",
    "LayerSpec", "SearchSpace", "Solution", "Evaluated", "BaseSearcher",
    "random_solution", "heatmap_seeded_solution",
    "perturb_solution", "crossover_solutions",
    "CEFitnessEvaluator", "inject_fourierft_with_indices",
    "GASASearcher", "PSOSearcher", "CSSearcher", "DiscreteGaussianESSearcher",
    "gaussian_swap_solution", "solution_key", "ParallelCEFitnessEvaluator",
]
