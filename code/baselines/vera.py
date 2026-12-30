# ============================================================================
# File: baselines/vera.py
# Purpose: VeRA baseline (peft.VeraConfig)
# Input: model, cfg
# Output: (peft_model, meta)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
def apply(model, cfg):
    from peft import VeraConfig, get_peft_model, TaskType
    vc = VeraConfig(
        r=cfg.get("r", 256),
        target_modules=cfg.get("target_modules", ["c_attn"]),
        vera_dropout=cfg.get("vera_dropout", 0.0),
        d_initial=cfg.get("d_initial", 0.1),
        save_projection=cfg.get("save_projection", True),
        bias=cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM if cfg.get("task_type", "causal_lm") == "causal_lm" else TaskType.SEQ_CLS,
    )
    pm = get_peft_model(model, vc)
    n = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    return pm, {"kind": "vera", "trainable_params": int(n), "hyperparams": dict(cfg)}
