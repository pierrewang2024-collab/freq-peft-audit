# ============================================================================
# File: baselines/__init__.py
# Purpose: baseline factory (wraps 8 baselines + 2 ablation controls behind one interface)
# Upstream dependencies: peft, transformers; the in-repo fourier_ft package
# Downstream users: experiments/run.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Unified baseline factory. BASELINE_REGISTRY[<name>](model, cfg) -> wrapped_model."""
from .full_ft import apply as apply_full_ft
from .dora import apply as apply_dora
from .vera import apply as apply_vera
from .adalora import apply as apply_adalora
from .vanilla_fourierft import apply as apply_vanilla_fourierft
from .loca import apply as apply_loca
from .foura import apply as apply_foura
# v4.0: added the wavelet-domain method for the audit of whether frequency-domain methods actually help
from .waveft import apply as apply_waveft
from .random_uniform import apply as apply_random_uniform
from .gaussian_bandpass import apply as apply_gaussian_bandpass

# lora_baseline.py was migrated from v1 and provides an apply() adapter
from .lora_baseline_adapter import apply as apply_lora

# v2.1: simplified HeuFou-FT (three search_kinds share one adapter, selected by cfg.search_kind)
from .heufouft_simple import apply as apply_heufouft, set_runtime_ctx as heufouft_set_ctx


def _make_heufouft_apply(search_kind):
    def _apply(model, cfg):
        c = dict(cfg)
        c.setdefault("search_kind", search_kind)
        return apply_heufouft(model, c)
    return _apply


BASELINE_REGISTRY = {
    "full_ft":            apply_full_ft,
    "lora":               apply_lora,
    "dora":               apply_dora,
    "vera":               apply_vera,
    "adalora":            apply_adalora,
    "vanilla_fourierft":  apply_vanilla_fourierft,
    "loca":               apply_loca,
    "foura":              apply_foura,
    "waveft":             apply_waveft,
    # HeuFou-FT, three variants (v2.1 simplified: Fisher prior + top-K selection; the three search_kinds share one base)
    "heufouft_ga_sa":     _make_heufouft_apply("ga_sa"),
    "heufouft_pso":       _make_heufouft_apply("pso"),
    "heufouft_cs":        _make_heufouft_apply("cs"),
    "heufouft_gaussian_es": _make_heufouft_apply("gaussian_es"),
    # Ablation controls
    "random_uniform":     apply_random_uniform,
    "gaussian_bandpass":  apply_gaussian_bandpass,
}

__all__ = ["BASELINE_REGISTRY", "heufouft_set_ctx"]
