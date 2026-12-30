# ============================================================================
# File: baselines/lora_baseline_adapter.py
# Purpose: wraps peft.LoraConfig in the unified apply interface of BASELINE_REGISTRY['lora']
# Input: model, cfg (with r/alpha/dropout/target_modules)
# Output: (peft_model, meta)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
def apply(model, cfg):
    from peft import LoraConfig, get_peft_model, TaskType
    lc = LoraConfig(
        r=cfg.get("r", 8),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.0),
        target_modules=cfg.get("target_modules", ["c_attn"]),
        bias=cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM if cfg.get("task_type", "causal_lm") == "causal_lm" else TaskType.SEQ_CLS,
    )
    pm = get_peft_model(model, lc)
    n = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    return pm, {"kind": "lora", "trainable_params": int(n), "hyperparams": dict(cfg)}
