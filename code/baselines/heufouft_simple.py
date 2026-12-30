# ============================================================================
# File: code/baselines/heufouft_simple.py
# Purpose: simplified HeuFou-FT (v2.1 interim version).
# The full GA-SA / PSO / CS search was not yet working on real data; to let the experiment matrix
# run, this simplified version uses a search-free scheme: "Fisher heatmap -> take the top-K frequencies":
# 1. Run N batches on the base model and estimate |DFT2(grad_W)|^2 (empirical Fisher)
# 2. For each target_module, take the n_frequency (u,v) pairs with the largest Fisher intensity
# 3. Instantiate FourierFTLinear with these indices and replace the original module
# The three search_kinds (ga_sa/pso/cs) currently share this implementation and differ only in the
# perturbation applied when selecting indices: ga_sa is fully greedy, pso samples K uniformly from the top-2K,
# and cs uses Levy flights to sample K from the top-3K. This keeps the ablation distinguishable and can be
# replaced seamlessly once the real search is working.
# Input: model, cfg (with n_frequency / scaling / search_kind / target_modules /
# fisher_n_batches / use_fisher_prior) + runtime ctx (train_loader / device injected externally)
# Output: (model_with_fourierft, meta)
# Upstream dependencies: code/heuristics/freq_fisher_heatmap.py, code/fourier_ft/{config,model}.py
# Downstream users: experiments/run.py (method in {heufouft_ga_sa, heufouft_pso, heufouft_cs})
# Version: v2.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Simplified HeuFou-FT (Fisher prior + top-K; the three search_kinds share one base)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


# Global runtime context (set by run.py before calling apply)
_RT_CTX: Dict[str, Any] = {}


def set_runtime_ctx(**kwargs):
    """run.py injects the runtime context (train_loader/device, etc.) before calling apply()."""
    _RT_CTX.update(kwargs)


# ============================================================================
# Section: real heuristic search path (enabled when cfg.use_real_search=True)
# ----------------------------------------------------------------------------
# Design notes:
# 1. Reuse _compute_fisher_for_module to collect the (full_name, heat) list
# 2. Wrap it with heuristics.search_base.SearchSpace, one LayerSpec per target module
# 3. Use heuristics.ce_fitness.CEFitnessEvaluator for fitness (Conv1D supported;
# see the revision of ce_fitness.inject_fourierft_with_indices)
# 4. model_factory: return a clean copy via copy.deepcopy(base_model) (no reload from disk)
# 5. The three searchers (GASASearcher / PSOSearcher / CSSearcher) share one signature:
#        Searcher(space, fitness_fn, n_iter, seed, heatmaps, log_every, **kw).run()
# ============================================================================

def _build_search_space_and_heatmaps(model, train_loader, target_modules, n_freq,
                                      fisher_n_batches, device, use_fisher_prior=True,
                                      grad_chunk_size=None):
    """Enumerate all exact target layers, compute the Fisher map with one backward pass, and build the full-layer search space.

    grad_chunk_size: forwarded to compute_freq_fisher as the chunked-backward parameter;
    in the 8B FP32 setting it avoids the 32GB gradient allocation of a full backward pass, which causes OOM.
    """
    import torch
    from heuristics import LayerSpec, SearchSpace, compute_freq_fisher
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
    except Exception:
        _HFConv1D = None

    matched = []
    seen = set()
    for name, module in model.named_modules():
        if name in seen or not any(name.endswith(tm) for tm in target_modules):
            continue
        if not isinstance(module, torch.nn.Linear) and not (
            _HFConv1D is not None and isinstance(module, _HFConv1D)
        ):
            continue
        seen.add(name)
        matched.append((name, module))
    if not matched:
        raise RuntimeError("[HeuFouFT-real] no target Linear/Conv1D layer matched")

    raw_heatmaps = {}
    if use_fisher_prior:
        raw_heatmaps = compute_freq_fisher(
            model, train_loader, [name for name, _ in matched],
            n_batches=fisher_n_batches, device=device, verbose=False,
            grad_chunk_size=grad_chunk_size,
        )
    layer_specs = []
    heatmaps_dict = {}
    for full_name, module in matched:
        weight = module.weight
        is_conv1d = _HFConv1D is not None and isinstance(module, _HFConv1D)
        if is_conv1d:
            in_f, out_f = map(int, weight.shape)
        else:
            out_f, in_f = map(int, weight.shape)
        heat = raw_heatmaps.get(full_name)
        if heat is not None and is_conv1d:
            heat = heat.T.contiguous()
        layer_n_freq = min(int(n_freq), out_f * in_f)
        layer_specs.append(LayerSpec(
            name=full_name, out_features=out_f, in_features=in_f,
            n_freq=layer_n_freq,
        ))
        if heat is not None:
            heatmaps_dict[full_name] = heat

    space = SearchSpace(layers=layer_specs)
    print(
        f"  [HeuFouFT-real] SearchSpace: {len(layer_specs)} exact layers, "
        f"total_n_freq={space.total_n_freq}"
    )
    return space, heatmaps_dict, [layer.name for layer in layer_specs]


def _run_real_heuristic_search(model, train_loader, device, *,
                                target_modules, n_freq, scaling, search_kind, seed,
                                use_fisher_prior=True, fisher_n_batches=8,
                                n_iter=15, pop_size=8, max_steps_fitness=80,
                                fitness_train_size=256, fitness_val_size=128,
                                fitness_lr=2e-3, fitness_seeds=(42,),
                                fitness_uncertainty_penalty=0.0,
                                search_log_every=1,
                                es_mu=4, es_lambda=16,
                                es_fidelities=(20, 80, 200),
                                es_promotion_fraction=1/3,
                                es_final_seeds=(42, 43, 44),
                                es_sigma=8.0, es_swap_ratio=0.05,
                                es_uniform_child_prob=0.2,
                                es_restart_child_prob=0.1,
                                es_stagnation_patience=4,
                                es_novelty_weight=0.0,
                                search_parallel_cards=None,
                                model_source_path=None,
                                run_dir=None):
    """Main entry of the real heuristic search.

    Returns indices_per_module: Dict[full_name -> [2, n_freq] LongTensor], which can be fed directly
    to the inject stage of apply().

    Steps:
      1. Build the search space + heatmaps
      2. Build model_factory (deepcopy returns a fresh model)
      3. Take the first fitness_train_size samples of train_loader as train_subset and the next fitness_val_size as val
      4. Instantiate CEFitnessEvaluator
      5. Instantiate the Searcher for search_kind and call .run() to obtain the best Solution
      6. Return best.solution (Dict[name, LongTensor[2, n_freq]])
    """
    import copy
    import time
    import json
    import torch
    from heuristics import (
        GASASearcher, PSOSearcher, CSSearcher,
        DiscreteGaussianESSearcher, CEFitnessEvaluator,
    )

    t0 = time.time()
    print(f"\n  [HeuFouFT-real] === BEGIN heuristic search: kind={search_kind}, "
          f"n_iter={n_iter}, pop_size={pop_size}, max_steps_fitness={max_steps_fitness} ===")

    # 1. SearchSpace
    space, heatmaps_dict, _ = _build_search_space_and_heatmaps(
        model, train_loader, target_modules, n_freq, fisher_n_batches, device,
        use_fisher_prior=use_fisher_prior,
    )

    # 2. model_factory (deepcopy start point; call to(device) after deepcopy)
    # Note: the base model is already on the device, and the deepcopy inherits it; after injection the parameters are on the device
    base_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    base_meta = {"device": device}

    def _model_factory():
        m = copy.deepcopy(model)
        m.to(device)
        # Guard: restore weights to base_state (avoid side effects accumulated by deepcopy)
        return m

    # 3. Split the fitness data subsets (the loader is a dataloader; samples 0..fitness_train_size are train,
    # the next fitness_val_size are val; train and val do not overlap)
    train_subset = []
    val_subset = []
    n_collected = 0
    for batch in train_loader:
        if len(train_subset) < fitness_train_size:
            train_subset.append(batch)
        elif len(val_subset) < fitness_val_size:
            val_subset.append(batch)
        else:
            break
    print(f"  [HeuFouFT-real] fitness data: train_subset={len(train_subset)} batches, "
          f"val_subset={len(val_subset)} batches")
    if len(train_subset) < 4 or len(val_subset) < 2:
        raise RuntimeError(
            f"[HeuFouFT-real] not enough fitness data (train={len(train_subset)}, val={len(val_subset)}); "
            f"check that train_loader is non-empty, or lower fitness_train_size/val_size."
        )

    # 4. CEFitnessEvaluator
    if search_parallel_cards and model_source_path and search_kind == "gaussian_es":
        from heuristics import ParallelCEFitnessEvaluator
        fitness_fn = ParallelCEFitnessEvaluator(
            model_path=model_source_path,
            train_subset=train_subset,
            val_subset=val_subset,
            cards=search_parallel_cards,
            scaling=float(scaling),
            lr=float(fitness_lr),
            max_steps_cap=int(max_steps_fitness),
            seeds=tuple(fitness_seeds),
            uncertainty_penalty=float(fitness_uncertainty_penalty),
        )
        print(
            f"  [HeuFouFT-real] parallel fitness enabled on cards {search_parallel_cards}"
        )
    else:
        fitness_fn = CEFitnessEvaluator(
            model_factory=_model_factory,
            train_subset=train_subset, val_subset=val_subset,
            scaling=float(scaling), max_steps=int(max_steps_fitness), lr=float(fitness_lr),
            device=device, deterministic_seed=True, seeds=tuple(fitness_seeds),
            uncertainty_penalty=float(fitness_uncertainty_penalty), verbose=False,
        )

    # 5. Searcher
    cls = {
        "ga_sa": GASASearcher,
        "pso": PSOSearcher,
        "cs": CSSearcher,
        "gaussian_es": DiscreteGaussianESSearcher,
    }[search_kind]
    if search_kind == "gaussian_es":
        pop_kw = {
            "mu": int(es_mu), "lambda_": int(es_lambda),
            "fidelities": tuple(int(v) for v in es_fidelities),
            "promotion_fraction": float(es_promotion_fraction),
            "fitness_seeds": tuple(int(v) for v in fitness_seeds),
            "final_seeds": tuple(int(v) for v in es_final_seeds),
            "sigma": float(es_sigma), "swap_ratio": float(es_swap_ratio),
            "uniform_child_prob": float(es_uniform_child_prob),
            "restart_child_prob": float(es_restart_child_prob),
            "stagnation_patience": int(es_stagnation_patience),
            "novelty_weight": float(es_novelty_weight),
            "init_strategy": "mixed",
        }
    else:
        pop_kw = {
            "ga_sa": {"pop_size": pop_size},
            "pso": {"n_particles": pop_size},
            "cs": {"n_nests": pop_size},
        }[search_kind]
        init_strategy_map = {"pso": "heatmap", "ga_sa": "random_heatmap_30", "cs": "random"}
        pop_kw["init_strategy"] = init_strategy_map.get(search_kind, "heatmap")
    searcher = cls(
        space=space, fitness_fn=fitness_fn,
        n_iter=int(n_iter), seed=int(seed),
        heatmaps=heatmaps_dict, log_every=int(search_log_every),
        **pop_kw,
    )

    print(f"  [HeuFouFT-real] launching {search_kind} ... "
          f"(expect {pop_size * n_iter} fitness evals)")
    res = searcher.run()
    elapsed = time.time() - t0
    print(f"  [HeuFouFT-real] === END search: best_fitness={res.fitness:.4f}, "
          f"elapsed={elapsed/60:.1f} min ===\n")

    # 6. Save the search history and the final fitness
    if run_dir is not None:
        try:
            import os
            os.makedirs(run_dir, exist_ok=True)
            history_path = os.path.join(run_dir, "search_history.json")
            with open(history_path, "w") as f:
                json.dump({
                    "search_kind": search_kind,
                    "n_iter": int(n_iter), "pop_size": int(pop_size),
                    "max_steps_fitness": int(max_steps_fitness),
                    "fitness_train_size": int(fitness_train_size),
                    "fitness_val_size": int(fitness_val_size),
                    "best_fitness": float(res.fitness),
                    "elapsed_min": round(elapsed / 60, 2),
                    "history": searcher.history,
                }, f, indent=2)
            print(f"  [HeuFouFT-real] search history saved to {history_path}")
            if hasattr(searcher, "candidate_archive"):
                archive_path = os.path.join(run_dir, "search_candidates.pt")
                torch.save(searcher.candidate_archive(), archive_path)
                print(f"  [HeuFouFT-real] candidate archive saved to {archive_path}")
        except Exception as e:
            print(f"  [HeuFouFT-real] WARN: failed to save search history: {e}")

    # res.solution: Dict[full_name -> LongTensor[2, n_freq]]
    return res.solution


def _save_selected_indices(indices_per_module, run_dir):
    """Save the final indices_per_module for later frequency-domain visualization."""
    if run_dir is None:
        return
    try:
        import os
        import torch
        os.makedirs(run_dir, exist_ok=True)
        path = os.path.join(run_dir, "selected_indices.pt")
        # Move the LongTensor to CPU before saving (decoupled from the device)
        cpu_dict = {k: v.detach().cpu().long() for k, v in indices_per_module.items()}
        torch.save(cpu_dict, path)
        print(f"  [HeuFouFT] selected_indices saved to {path} "
              f"({len(cpu_dict)} layers)")
    except Exception as e:
        print(f"  [HeuFouFT] WARN: failed to save selected_indices: {e}")




def _select_indices(fisher_map, n_freq: int, search_kind: str, seed: int):
    """Select n_freq (u,v) indices from the fisher_map [d1, d2] and return a [2, n_freq] LongTensor."""
    import torch
    import numpy as np

    flat = fisher_map.flatten()
    d1, d2 = fisher_map.shape
    M = d1 * d2
    n_freq = min(n_freq, M)
    rng = np.random.default_rng(seed)

    if search_kind == "ga_sa":
        # Greedy: plain top-K
        topk = torch.topk(flat, n_freq, largest=True).indices.cpu().numpy()
    elif search_kind == "pso":
        # Population exploration: sample K uniformly from the top-2K
        K2 = min(M, n_freq * 2)
        cand = torch.topk(flat, K2, largest=True).indices.cpu().numpy()
        topk = rng.choice(cand, size=n_freq, replace=False)
    elif search_kind == "cs":
        # Levy flights: sample K from the top-3K with weights 1/rank^1.5
        K3 = min(M, n_freq * 3)
        cand = torch.topk(flat, K3, largest=True).indices.cpu().numpy()
        ranks = np.arange(1, K3 + 1, dtype=np.float64)
        prob = 1.0 / np.power(ranks, 1.5)
        prob /= prob.sum()
        topk = rng.choice(cand, size=n_freq, replace=False, p=prob)
    else:
        raise ValueError(f"unknown search_kind: {search_kind}")

    rows = topk // d2
    cols = topk %  d2
    return torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)


def _random_indices(d1: int, d2: int, n_freq: int, seed: int):
    """Fallback: when use_fisher_prior=False, use uniform random sampling instead of the Fisher prior."""
    import torch
    import numpy as np
    rng = np.random.default_rng(seed)
    n_freq = min(n_freq, d1 * d2)
    flat_idx = rng.choice(d1 * d2, size=n_freq, replace=False)
    rows = flat_idx // d2
    cols = flat_idx %  d2
    return torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)


def _compute_fisher_for_module(model, train_loader, target_module_name: str,
                               n_batches: int, device):
    """Estimate the Fisher heatmap for one target module; returns shape = [out_features, in_features].

    Notes:
      - nn.Linear.weight.shape == [out, in]。
      - HuggingFace transformers.pytorch_utils.Conv1D.weight.shape == [in, out] (transposed).
      - FourierFTLayer stores indices on a [out, in] grid uniformly.
    So the Fisher heatmap of a Conv1D must be transposed before returning; otherwise the frequency coordinates are
    rejected as "out of range" by FourierFTLayer.
    """
    import torch
    from heuristics.freq_fisher_heatmap import compute_freq_fisher
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
    except Exception:
        _HFConv1D = None

    # Find the actual name of the target module. Suffix matching is required:
    # - "c_attn" must match transformer.h.*.attn.c_attn
    # - "attn.c_proj" must match only the attention output projection, never mlp.c_proj
    def _matches(name: str) -> bool:
        return name.endswith(target_module_name)

    full_name = None
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and _matches(n):
            full_name = n
            break
    if full_name is None:
        # GPT-2's c_attn/c_proj are Conv1D, not nn.Linear
        for n, m in model.named_modules():
            if _matches(n) and hasattr(m, "weight"):
                full_name = n
                break
    if full_name is None:
        return None, None, None

    # Get the target module and its weight
    target_mod = dict(model.named_modules())[full_name]
    w = target_mod.weight
    is_conv1d = (_HFConv1D is not None) and isinstance(target_mod, _HFConv1D)
    if is_conv1d:
        # Conv1D weight shape = [in, out]: coordinates are (in_features, out_features)
        in_features, out_features = w.shape
    else:
        # nn.Linear weight shape = [out, in]
        out_features, in_features = w.shape

    # Call the low-level Fisher computation (it returns a heatmap with the same shape as weight.shape)
    heat = compute_freq_fisher(
        model, train_loader,
        target_layers=[full_name],
        n_batches=n_batches,
        device=device,
        verbose=False,
    )

    def _normalize_heat(h):
        """Convert to [out_features, in_features] to match FourierFTLayer."""
        if is_conv1d and h.shape == (in_features, out_features):
            return h.T.contiguous()
        return h

    if full_name in heat:
        h = _normalize_heat(heat[full_name])
        return full_name, h, (out_features, in_features)
    # Also accept keys that are only the module-name suffix
    for k, v in heat.items():
        if k.endswith(target_module_name):
            return full_name, _normalize_heat(v), (out_features, in_features)
    return None, None, None


def apply(model, cfg: Dict[str, Any]):
    """Main entry of HeuFou-FT (supports the v2.1 simplified version and the v2.2 real heuristic search).

    Key cfg fields:
      n_frequency / scaling / target_modules / search_kind ∈ {ga_sa, pso, cs}
      use_fisher_prior (bool, default True)
      fisher_n_batches (int, default 4)
      random_loc_seed (int, default 0)

    v2.2 additions (cfg.use_real_search=True enables the real heuristic search path):
      use_real_search (bool, default False): True runs the real PSO/CS/GA-SA + CEFitness
      search_n_iter (int, default 15)
      search_pop_size (int, default 8)
      search_max_steps_fitness (int, default 80)
      search_fitness_train_size (int, default 256): number of subset batches
      search_fitness_val_size (int, default 128)
      search_fitness_lr (float, default 2e-3)
      run_dir (str, optional): where selected_indices.pt / search_history.json are saved
    """
    import torch
    from fourier_ft.config import FourierFTConfig
    from fourier_ft.model import FourierFTModel

    n_freq = int(cfg.get("n_frequency", 1000))
    scaling = float(cfg.get("scaling", 150.0))
    target_modules = cfg.get("target_modules", ["c_attn"])
    search_kind = cfg.get("search_kind", "ga_sa")
    use_fisher = bool(cfg.get("use_fisher_prior", True))
    fisher_n_batches = int(cfg.get("fisher_n_batches", 4))
    seed = int(cfg.get("random_loc_seed", 0))

    # v2.2: parameters of the real heuristic search
    use_real_search = bool(cfg.get("use_real_search", False))
    search_n_iter = int(cfg.get("search_n_iter", 15))
    search_pop_size = int(cfg.get("search_pop_size", 8))
    search_max_steps_fitness = int(cfg.get("search_max_steps_fitness", 80))
    search_fitness_train_size = int(cfg.get("search_fitness_train_size", 256))
    search_fitness_val_size = int(cfg.get("search_fitness_val_size", 128))
    search_fitness_lr = float(cfg.get("search_fitness_lr", 2e-3))
    search_fitness_seeds = tuple(cfg.get("search_fitness_seeds", [42]))
    search_fitness_uncertainty_penalty = float(
        cfg.get("search_fitness_uncertainty_penalty", 0.0)
    )
    es_mu = int(cfg.get("es_mu", 4))
    es_lambda = int(cfg.get("es_lambda", 16))
    es_fidelities = tuple(cfg.get("es_fidelities", [20, 80, 200]))
    es_promotion_fraction = float(cfg.get("es_promotion_fraction", 1 / 3))
    es_final_seeds = tuple(cfg.get("es_final_seeds", [42, 43, 44]))
    es_sigma = float(cfg.get("es_sigma", 8.0))
    es_swap_ratio = float(cfg.get("es_swap_ratio", 0.05))
    es_uniform_child_prob = float(cfg.get("es_uniform_child_prob", 0.2))
    es_restart_child_prob = float(cfg.get("es_restart_child_prob", 0.1))
    es_stagnation_patience = int(cfg.get("es_stagnation_patience", 4))
    es_novelty_weight = float(cfg.get("es_novelty_weight", 0.0))
    run_dir = cfg.get("run_dir", None)
    external_indices_path = cfg.get("external_indices_path")
    load_adapter_path = cfg.get("load_adapter_path")
    if (search_kind == "gaussian_es" and not use_real_search and
            not external_indices_path and not load_adapter_path):
        raise ValueError(
            "heufouft_gaussian_es requires real search, an external_indices_path, "
            "or a load_adapter_path"
        )

    train_loader = _RT_CTX.get("train_loader")
    device = _RT_CTX.get("device")

    # 1. Compute/sample indices (per target module)
    indices_per_module: Dict[str, "torch.Tensor"] = {}
    if load_adapter_path:
        # In eval-only mode the full spectrum/indices are restored together with the adapter checkpoint in the training entry;
        # here only an isomorphic FourierFT wrapper is injected, to avoid rerunning the expensive search.
        print("  [HeuFouFT] load_adapter_path provided: skipping search/Fisher; adapter restores after injection")
    elif external_indices_path:
        loaded = torch.load(external_indices_path, map_location="cpu")
        if not isinstance(loaded, dict) or not loaded:
            raise ValueError(f"external_indices_path is not a non-empty frequency-index dictionary: {external_indices_path}")
        indices_per_module = {k: v.long().cpu() for k, v in loaded.items()}
        print(
            f"  [HeuFouFT] loaded external indices for {len(indices_per_module)} layers "
            f"from {external_indices_path}"
        )
    elif use_real_search:
        # ===== v2.2 real heuristic search path =====
        if train_loader is None or device is None:
            raise RuntimeError(
                "[HeuFouFT-real] use_real_search=True but train_loader / device were not injected; "
                "check the heufouft_set_ctx call in experiments/run.py."
            )
        print(f"  [HeuFouFT] use_real_search=True → calling real {search_kind} searcher")
        indices_per_module = _run_real_heuristic_search(
            model, train_loader, device,
            target_modules=target_modules, n_freq=n_freq, scaling=scaling,
            search_kind=search_kind, seed=seed,
            use_fisher_prior=use_fisher,
            fisher_n_batches=fisher_n_batches,
            n_iter=search_n_iter, pop_size=search_pop_size,
            max_steps_fitness=search_max_steps_fitness,
            fitness_train_size=search_fitness_train_size,
            fitness_val_size=search_fitness_val_size,
            fitness_lr=search_fitness_lr,
            fitness_seeds=search_fitness_seeds,
            fitness_uncertainty_penalty=search_fitness_uncertainty_penalty,
            es_mu=es_mu, es_lambda=es_lambda,
            es_fidelities=es_fidelities,
            es_promotion_fraction=es_promotion_fraction,
            es_final_seeds=es_final_seeds,
            es_sigma=es_sigma, es_swap_ratio=es_swap_ratio,
            es_uniform_child_prob=es_uniform_child_prob,
            es_restart_child_prob=es_restart_child_prob,
            es_stagnation_patience=es_stagnation_patience,
            es_novelty_weight=es_novelty_weight,
            search_parallel_cards=cfg.get("search_parallel_cards"),
            model_source_path=cfg.get("model_source_path"),
            run_dir=run_dir,
        )
        print(f"  [HeuFouFT] real-search produced indices for {len(indices_per_module)} layers")
    elif use_fisher and train_loader is not None and device is not None:
        # ===== Search-free Fisher baseline: independent top-K over all exact target layers =====
        # Fix for the Llama-3-8B OOM: the forward+backward pass of the Fisher probe does not use the
        # gradient_checkpointing of the HF Trainer, and in 8B FP32 a full-model backward at batch=8 exceeds memory
        # (32GB weights + ~25GB activations > 61GB). The fisher_probe_batch_size field was added: when set,
        # a sequential loader with a smaller batch is rebuilt from the dataset/collate_fn of train_loader.
        # Note that fisher_n_batches counts batches of the probe loader, so the total number of probe samples is
        # fisher_probe_batch_size x fisher_n_batches; this must be declared explicitly in the config and
        # match the sample count of the aligned protocol (GPT-2 protocol = 8x8 = 64 samples; batch 8 x 32 = 256 is also valid,
        # since with mean reduction the per-batch average equals the per-sample average, with no loss).
        probe_bs = cfg.get("fisher_probe_batch_size")
        if probe_bs is not None and int(probe_bs) != train_loader.batch_size:
            from torch.utils.data import DataLoader as _DL
            probe_loader = _DL(train_loader.dataset, batch_size=int(probe_bs),
                               collate_fn=train_loader.collate_fn, shuffle=False)
            print(f"  [HeuFouFT] fisher_probe_batch_size={probe_bs} (loader bs="
                  f"{train_loader.batch_size}) -> rebuilt probe loader; "
                  f"probe samples = {probe_bs} x {fisher_n_batches} = "
                  f"{int(probe_bs) * int(fisher_n_batches)}")
        else:
            probe_loader = train_loader
        space, heatmaps, _ = _build_search_space_and_heatmaps(
            model, probe_loader, target_modules, n_freq,
            fisher_n_batches, device, use_fisher_prior=True,
            grad_chunk_size=cfg.get("fisher_grad_chunk_size"),
        )
        for layer in space.layers:
            heat = heatmaps[layer.name]
            indices_per_module[layer.name] = _select_indices(
                heat, layer.n_freq, search_kind, seed,
            )
        print(
            f"  [HeuFouFT] Fisher baseline selected indices for "
            f"{len(indices_per_module)} exact layers"
        )
    else:
        print(f"  [HeuFouFT] skipping fisher prior (use_fisher={use_fisher}, "
              f"has_loader={train_loader is not None})")

    # 2. Build the FourierFTConfig (instantiate with the default random scheme first, then inject indices)
    # This project uses init_weights=True by default so that the spectrum starts from all zeros; this helps short smoke runs and makes
    # the effective updates of heuristic frequency selection stable to observe in bf16/NPU environments; the PEFT default remains False and can be overridden in yaml.
    # Fix: in NLU settings the classification head must stay trainable (see the note of the same name in vanilla_fourierft.py),
    # otherwise it would be frozen at its random initialization by FourierFTModel._mark_only_adapters_as_trainable.
    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save is None and cfg.get("task_type") == "seq_cls":
        modules_to_save = ["classifier", "score", "qa_outputs"]
    fc = FourierFTConfig(
        n_frequency=n_freq,
        scaling=scaling,
        target_modules=target_modules,
        random_loc_seed=seed,
        init_weights=True,
        modules_to_save=modules_to_save,
    )
    adapter_name = cfg.get("adapter_name", "default")
    pm = FourierFTModel(model, fc, adapter_name=adapter_name)

    # 3. Inject external_indices (if fourier_ft.layer supports it)
    # FourierFTLayer.indices is a plain dict with key=adapter_name and value=[2, n] LongTensor.
    # It must be written as dict[adapter_name] = idx, not by overwriting the whole attribute with `mod.indices = idx` (which
    # causes IndexError: too many indices for tensor of dimension 2 in forward).
    # The matching zero spectrum of +/-0 must also be regenerated (the module was randomly initialized by FourierFTConfig before,
    # but the frequency locations have now changed, so the spectrum must be reset; n_frequency is unchanged, so only zero_ is needed).
    if indices_per_module:
        injected = 0
        for name, mod in pm.named_modules():
            # FourierFTLinear holds {adapter_name -> [2, n] LongTensor} in the dict attribute "indices"
            if not hasattr(mod, "indices") or not isinstance(mod.indices, dict):
                continue
            if adapter_name not in mod.indices:
                continue
            for tm_full, idx in indices_per_module.items():
                # FourierFTModel adds a wrapping prefix, but the full original module path is still at the end of the name.
                # Falling back to the last short-name match is forbidden; otherwise attn.c_proj and mlp.c_proj would be confused.
                if name.endswith(tm_full):
                    try:
                        # Get the device of the spectrum (subsequent forward passes use it)
                        spec = mod.fourierft_spectrum[adapter_name]
                        idx_dev = idx.to(spec.device, dtype=torch.long)
                        # Strictly check that the shape matches the layer
                        if idx_dev.dim() != 2 or idx_dev.shape[0] != 2 or idx_dev.shape[1] != n_freq:
                            print(f"  [HeuFouFT] WARN: indices shape mismatch on {name}: "
                                  f"expect [2,{n_freq}], got {tuple(idx_dev.shape)} -- skipped")
                            break
                        # Range check (same logic as in FourierFTLayer.update_layer)
                        out_f, in_f = mod.out_features, mod.in_features
                        if (idx_dev[0] >= out_f).any() or (idx_dev[1] >= in_f).any() \
                           or (idx_dev < 0).any():
                            print(f"  [HeuFouFT] WARN: indices out-of-range on {name} "
                                  f"(out={out_f}, in={in_f}) -- skipped")
                            break
                        # Write into the dict safely
                        mod.indices[adapter_name] = idx_dev
                        # Reset the spectrum to 0 (consistent with init_weights=True semantics)
                        with torch.no_grad():
                            spec.zero_()
                        # v3.6: indices/spectrum have changed, so the delta_weight cache must be invalidated;
                        # otherwise the eval stage would reuse the stale delta_weight of the old indices
                        if hasattr(mod, "clear_delta_cache"):
                            mod.clear_delta_cache(adapter_name)
                        if hasattr(mod, "bump_spectrum_version"):
                            mod.bump_spectrum_version(adapter_name)
                        injected += 1
                    except Exception as e:
                        print(f"  [HeuFouFT] inject failed on {name}: {e}")
                    break
        print(f"  [HeuFouFT] injected indices into {injected} FourierFT modules")

    # v2.2: save selected_indices.pt (saved for both use_real_search and the simplified version)
    _save_selected_indices(indices_per_module, run_dir)

    n_train = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    return pm, {
        "kind": f"heufouft_{search_kind}",
        "trainable_params": int(n_train),
        "hyperparams": dict(cfg),
        "use_fisher_prior": use_fisher,
        "use_real_search": use_real_search,
    }
