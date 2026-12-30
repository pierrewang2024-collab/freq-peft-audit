# ============================================================================
# File: baselines/vanilla_fourierft.py
# Purpose: Vanilla FourierFT baseline (the in-repo fourier_ft package with the default randperm indices)
# Input: model, cfg
# Output: (model, meta)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
def apply(model, cfg):
    from fourier_ft.config import FourierFTConfig
    from fourier_ft.model import FourierFTModel
    # Fix for NLU (task_type=seq_cls): the classification head newly created by AutoModelForSequenceClassification
    # (called score in GPT-2 and classifier in RoBERTa) was frozen together with the adapters by
    # FourierFTModel._mark_only_adapters_as_trainable (because its parameter names lack the "fourierft_" prefix),
    # so the head stayed at its random initialization and NLU accuracy degraded to chance. The modules_to_save whitelist natively supported by FourierFTConfig
    # keeps the head trainable and lets it be counted and saved together with the adapter.
    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save is None and cfg.get("task_type") == "seq_cls":
        modules_to_save = ["classifier", "score", "qa_outputs"]
    # This project uses init_weights=True by default so that the spectrum starts from all zeros; this helps short smoke runs and makes
    # the effective updates stable to observe in bf16/NPU environments; the PEFT default remains False (randn start) and can be overridden in yaml for the real comparisons.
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
    if modules_to_save:
        n_head = sum(p.numel() for name, p in pm.named_parameters()
                     if p.requires_grad and any(k in name for k in modules_to_save))
        print(f"  [vanilla_fourierft] seq_cls head fix: {n_head} head params trainable "
              f"(modules_to_save={modules_to_save}); total trainable={n}")
    return pm, {"kind": "vanilla_fourierft", "trainable_params": int(n), "hyperparams": dict(cfg)}
