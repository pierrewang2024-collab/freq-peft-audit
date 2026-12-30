# ============================================================================
# File: baselines/random_uniform.py
# Purpose: [ablation control] FourierFT with fully uniform random indices (equivalent to vanilla_fourierft, but with explicit accounting)
# Input: model, cfg (with random_seed)
# Output: (model, meta)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
def apply(model, cfg):
    from fourier_ft.config import FourierFTConfig
    from fourier_ft.model import FourierFTModel
    # Same as vanilla_fourierft: init_weights=True starts the spectrum from all zeros
    # Fix: in NLU settings the classification head must stay trainable (see the note of the same name in vanilla_fourierft.py)
    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save is None and cfg.get("task_type") == "seq_cls":
        modules_to_save = ["classifier", "score", "qa_outputs"]
    fc = FourierFTConfig(
        n_frequency=cfg.get("n_frequency", 1000),
        scaling=cfg.get("scaling", 150.0),
        target_modules=cfg.get("target_modules", ["c_attn"]),
        random_loc_seed=cfg.get("random_loc_seed", 0),
        init_weights=cfg.get("init_weights", True),
        modules_to_save=modules_to_save,
    )
    pm = FourierFTModel(model, fc, adapter_name=cfg.get("adapter_name", "default"))
    n = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    return pm, {"kind": "random_uniform", "trainable_params": int(n), "hyperparams": dict(cfg)}
