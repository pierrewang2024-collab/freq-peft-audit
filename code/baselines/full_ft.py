# ============================================================================
# File: baselines/full_ft.py
# Purpose: full fine-tuning baseline (no parameter is frozen)
# Input: model, cfg
# Output: (model, meta); meta holds trainable_params/kind/hyperparams
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
def apply(model, cfg):
    for p in model.parameters():
        p.requires_grad = True
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"kind": "full_ft", "trainable_params": int(n), "hyperparams": dict(cfg)}
