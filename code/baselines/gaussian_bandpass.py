# ============================================================================
# File: baselines/gaussian_bandpass.py
# Purpose: [ablation control] FourierFT with Gaussian band-pass sampled indices (one of the controls in the paper)
# Indices are sampled with 2D Gaussian weights on (u-d/2)^2+(v-d/2)^2, favoring the mid-frequency band
# Input: model, cfg (with n_frequency / target_modules / sigma_ratio / band_radius_ratio)
# Output: (model, meta)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
import math


def _gaussian_bandpass_indices(out_features, in_features, n_freq, sigma_ratio=0.15,
                               band_radius_ratio=0.30, seed=0):
    """Generate a [2, n_freq] LongTensor of indices sampled from a Gaussian band-pass-shaped distribution."""
    import numpy as np
    import torch
    rng = np.random.default_rng(seed)
    H, W = out_features, in_features
    cy, cx = H / 2.0, W / 2.0
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    R0 = band_radius_ratio * min(H, W)
    sigma = sigma_ratio * min(H, W)
    weight = np.exp(-((r - R0) ** 2) / (2.0 * sigma ** 2))
    flat_w = weight.flatten()
    flat_w /= flat_w.sum() + 1e-30
    chosen = rng.choice(H * W, size=n_freq, replace=False, p=flat_w)
    rows = chosen // W
    cols = chosen % W
    return torch.from_numpy(np.stack([rows, cols], axis=0)).long()


def apply(model, cfg):
    """Build a FourierFT layer for every matched nn.Linear in target_modules and inject Gaussian band-pass indices."""
    import torch.nn as nn
    from fourier_ft.layer import FourierFTLinear

    target_modules = cfg.get("target_modules", ["c_attn"])
    n_freq = int(cfg.get("n_frequency", 1000))
    scaling = cfg.get("scaling", 150.0)
    seed = int(cfg.get("random_loc_seed", 0))

    # Walk the model and wrap every nn.Linear whose name contains any target_modules keyword
    import torch.nn as nn
    matched = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(t in name for t in target_modules):
            matched.append((name, module))
    for name, mod in matched:
        idx = _gaussian_bandpass_indices(
            mod.out_features, mod.in_features, n_freq,
            sigma_ratio=cfg.get("sigma_ratio", 0.15),
            band_radius_ratio=cfg.get("band_radius_ratio", 0.30),
            seed=seed + hash(name) % 1000,
        )
        new_layer = FourierFTLinear(
            base_layer=mod, adapter_name="default", n_frequency=n_freq,
            scaling=scaling, init_weights=True, random_loc_seed=seed,
        )
        new_layer.update_layer(
            adapter_name="default", n_frequency=n_freq, scaling=scaling,
            init_weights=True, random_loc_seed=seed, external_indices=idx,
        )
        # Replace the parent module
        parts = name.split(".")
        parent = model
        for tok in parts[:-1]:
            parent = getattr(parent, tok)
        setattr(parent, parts[-1], new_layer)

    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"kind": "gaussian_bandpass", "trainable_params": int(n),
                   "n_layers_wrapped": len(matched), "hyperparams": dict(cfg)}
