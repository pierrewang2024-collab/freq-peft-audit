# ============================================================================
# File: fourier_ft/layer.py
# Purpose: custom FourierFT layer (random or externally injected indices, IDFT reconstruction of ΔW, merged forward with the original Linear)
# Input: the nn.Linear layer to replace, FourierFTConfig
# Output: a new FourierFTLinear layer (n_frequency parameters)
# Upstream dependencies: torch, math
# Downstream users: fourier_ft/model.py (injected into the target Transformer layers)
# Version: v2.0 (external_indices added later)
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
# Copyright 2024-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from typing import Any, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
try:
    from peft.utils.other import transpose
except Exception:  # Compatible with older PEFT versions
    def transpose(weight: torch.Tensor, fan_in_fan_out: bool) -> torch.Tensor:
        return weight.T if fan_in_fan_out else weight


class FourierFTLayer(BaseTunerLayer):
    # All names of layers that may contain (trainable) adapter weights
    adapter_layer_names = ("fourierft_spectrum",)
    # All names of other parameters that may contain adapter-related parameters
    other_param_names = ("fourierft_n_frequency", "fourierft_scaling", "fourierft_random_loc_seed")

    def __init__(self, base_layer: nn.Module, **kwargs) -> None:
        self.base_layer = base_layer
        self.fourierft_n_frequency = {}
        self.fourierft_scaling = {}
        self.fourierft_spectrum = nn.ParameterDict({})
        self.indices = {}
        self.fourierft_random_loc_seed = {}
        # Mark the weight as unmerged
        self._disable_adapters = False
        self.merged_adapters = []
        self.kwargs = kwargs
        # ====================================================================
        # Performance optimization (v3.6): delta_weight cache
        # Problem: the original version performed scatter + IFFT2 on every forward pass (at the scale of 768×2304),
        # which is wasted in eval/NLG generation (beam=5, 48 tokens = 240 forward passes) and in the val stage of fitness
        # evaluation (128 batches), since the spectrum does not change at all in these two settings.
        # Idea: when the spectrum has not changed (typically eval mode / the fitness val loop / inside merge),
        # reuse the previously computed delta_weight instead of repeating scatter+IFFT2.
        # Policy: the cache is enabled only when self.training=False (eval mode). During training the
        # spectrum is updated by the optimizer at every step, so the hit rate would be ~0% while memory grows.
        # Invalidation: callers (e.g. the HeuFouFT heuristic search) must clear the cache explicitly after switching indices/scaling;
        # the clear_delta_cache() method is provided for this. update_layer / merge / unmerge
        # also invalidate it automatically when they finish.
        # ====================================================================
        self._delta_cache: dict = {}            # adapter_name -> Tensor
        self._delta_cache_version: dict = {}  # adapter_name -> int (version number of the spectrum)
        self._spectrum_version: dict = {}  # adapter_name -> int (incremented on every update_layer / manual invalidation)

        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.Linear):
            self.in_features, self.out_features = base_layer.in_features, base_layer.out_features
        elif isinstance(base_layer, Conv1D):
            self.in_features, self.out_features = (
                base_layer.weight.ds_shape if hasattr(base_layer.weight, "ds_shape") else base_layer.weight.shape
            )
        else:
            raise ValueError(f"Unsupported layer type {type(base_layer)}")

    def update_layer(self, adapter_name, n_frequency, scaling, init_weights, random_loc_seed,
                     external_indices=None):
        """v2 extension: external_indices lets an external procedure (e.g. the HeuFouFT search) specify the frequency locations.

        external_indices: optional LongTensor of shape [2, n_frequency]; row 0 is the row (out dimension)
                          and row 1 the column (in dimension). When provided it overrides the default random draw.
        """
        if n_frequency <= 0:
            raise ValueError(f"`n_frequency` should be a positive integer value but the value passed is {n_frequency}")
        if n_frequency > self.in_features * self.out_features:
            raise ValueError(
                f"`n_frequency` should be less than or equal to the product of the input and output dimensions "
                f"but the value passed is {n_frequency} and the product is {self.in_features * self.out_features}"
            )
        self.fourierft_n_frequency[adapter_name] = n_frequency
        self.fourierft_random_loc_seed[adapter_name] = random_loc_seed
        if external_indices is not None:
            ext = torch.as_tensor(external_indices, dtype=torch.long)
            if ext.dim() != 2 or ext.shape[0] != 2 or ext.shape[1] != n_frequency:
                raise ValueError(
                    f"external_indices must be a LongTensor[2, n_frequency={n_frequency}], "
                    f"got shape={tuple(ext.shape)}"
                )
            # Range check
            if (ext[0] >= self.out_features).any() or (ext[1] >= self.in_features).any() \
               or (ext < 0).any():
                raise ValueError("external_indices out of range (need 0 <= row < out_features and 0 <= col < in_features)")
            self.indices[adapter_name] = ext.clone()
        else:
            self.indices[adapter_name] = torch.randperm(
                self.out_features * self.in_features,
                generator=torch.Generator().manual_seed(self.fourierft_random_loc_seed[adapter_name]),
            )[:n_frequency]
            self.indices[adapter_name] = torch.stack(
                [self.indices[adapter_name] // self.in_features, self.indices[adapter_name] % self.in_features], dim=0
            )
        self.fourierft_scaling[adapter_name] = scaling
        # Actual trainable parameters
        # Important: the spectrum must stay fp32!
        # base_layer is often bf16 (bf16 training on 910B/A100), and peft's _move_adapter_to_device_of_base_layer
        # converts the spectrum to base_layer.dtype (bf16). But bf16 has only a 7-bit mantissa:
        # the O(1) loss gradient is shared by 1000 frequency points, so the per-point gradient is of order 1e-3,
        # and one `param.add_(grad * lr=2e-4)` step updates by about 1e-7, far below the smallest
        # increment bf16 can represent near 0 (≈ 2^-7 ≈ 8e-3). Every update is rounded away, the spectrum stays at 0,
        # and the loss plateaus at 4.6. The spectrum is therefore declared fp32 explicitly and
        # corrected again after _move_adapter_to_device_of_base_layer.
        self.fourierft_spectrum[adapter_name] = nn.Parameter(
            torch.randn(n_frequency, dtype=torch.float32), requires_grad=True
        )

        if init_weights:
            self.reset_fourier_parameters(adapter_name)

        self._move_adapter_to_device_of_base_layer(adapter_name)
        # Defensive correction: make sure the spectrum is still fp32 after the device transfer (base_layer may be bf16)
        spec = self.fourierft_spectrum[adapter_name]
        if spec.dtype != torch.float32:
            self.fourierft_spectrum[adapter_name] = nn.Parameter(
                spec.detach().to(torch.float32), requires_grad=True
            )
        self.set_adapter(self.active_adapters)

        # v3.6: invalidate the old cache after injecting new indices/scaling
        self.clear_delta_cache(adapter_name)
        self.bump_spectrum_version(adapter_name)

    @torch.no_grad()
    def reset_fourier_parameters(self, adapter_name):
        if adapter_name in self.fourierft_spectrum.keys():
            nn.init.zeros_(self.fourierft_spectrum[adapter_name])

    def get_delta_weight(self, adapter) -> torch.Tensor:
        spectrum = self.fourierft_spectrum[adapter]  # Force fp32 (see the note in update_layer)
        # ----------------------------------------------------------------
        # Performance optimization (v3.6): use the cache in eval mode
        # Only when (a) the module is in eval mode (self.training=False)
        # and (b) the light fingerprint of the spectrum (data_ptr, sum) matches the cache.
        # During training the spectrum is updated by the optimizer at every step,
        # so the cache is bypassed (it would also be broken by the backward graph and would waste memory).
        #
        # The fingerprint uses (data_ptr, float(spectrum.sum())) rather than a version counter:
        # after N training steps, switching to eval, the sum changes whenever the spectrum has changed and the cache is invalidated automatically;
        # during NLG generation (240 forward passes with the same spectrum) the sum is unchanged, so every call hits.
        # The O(n_freq) cost of sum() is far below one IFFT2 (O(out*in*log)).
        # ----------------------------------------------------------------
        if (not self.training) and (adapter in self._delta_cache):
            cached = self._delta_cache[adapter]
            if cached.device == spectrum.device:
                # Check that it is still the same spectrum data and that the values are unchanged
                # Use sum() as a low-cost checksum; also sensitive when the spectrum is all zeros with occasional non-zero updates
                cached_fp = self._delta_cache_version.get(adapter, None)
                cur_fp = (spectrum.data_ptr(),
                          self._spectrum_version.get(adapter, 0),
                          float(spectrum.detach().sum().item()))
                if cached_fp == cur_fp:
                    return cached

        indices = self.indices[adapter].to(spectrum.device)
        # The spectrum always stays fp32:
        # - it avoids the limitation that aclnnFft on Ascend 910B does not support bf16
        # - it prevents the 7-bit bf16 mantissa from rounding updates of order lr*grad ~ 1e-7 to zero
        # delta_weight is also returned in fp32; forward performs the necessary dtype conversion itself.
        dense_spectrum = torch.zeros(
            self.out_features, self.in_features,
            device=spectrum.device, dtype=torch.float32,
        )
        dense_spectrum[indices[0, :], indices[1, :]] = spectrum
        delta_weight = torch.fft.ifft2(dense_spectrum).real * self.fourierft_scaling[adapter]

        # Write to the cache only in eval mode; do not cache during training, to avoid a dangling autograd graph
        if not self.training:
            self._delta_cache[adapter] = delta_weight.detach()
            # Use (data_ptr, version, sum) as the fingerprint
            self._delta_cache_version[adapter] = (
                spectrum.data_ptr(),
                self._spectrum_version.get(adapter, 0),
                float(spectrum.detach().sum().item()),
            )

        return delta_weight

    # ---------------- v3.6 cache-invalidation helpers ----------------
    def bump_spectrum_version(self, adapter: Optional[str] = None) -> None:
        """Declare explicitly that the spectrum has changed (call after modifying spectrum.data or indices externally).

        The normal training path does not need this: after optimizer.step() the cache is bypassed because self.training=True.
        It is needed when the heuristic search injects new indices, on merge/unmerge, or after manual edits of the spectrum.
        """
        if adapter is None:
            for a in self.fourierft_spectrum.keys():
                self._spectrum_version[a] = self._spectrum_version.get(a, 0) + 1
        else:
            self._spectrum_version[adapter] = self._spectrum_version.get(adapter, 0) + 1

    def clear_delta_cache(self, adapter: Optional[str] = None) -> None:
        """Clear the delta_weight cache. Call after merge/unmerge/injection of external_indices."""
        if adapter is None:
            self._delta_cache.clear()
            self._delta_cache_version.clear()
        else:
            self._delta_cache.pop(adapter, None)
            self._delta_cache_version.pop(adapter, None)


class FourierFTLinear(nn.Module, FourierFTLayer):
    # FourierFT implemented in a dense layer
    def __init__(
        self,
        base_layer,
        adapter_name: str,
        n_frequency: int = 1000,
        scaling: float = 150.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        init_weights: Union[bool, str] = False,
        random_loc_seed: int = 777,
        **kwargs,
    ) -> None:
        super().__init__()
        FourierFTLayer.__init__(self, base_layer, **kwargs)
        self.fan_in_fan_out = fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, n_frequency, scaling, init_weights, random_loc_seed)

    def merge(self, safe_merge: bool = False, adapter_names: Optional[List[str]] = None) -> None:
        """
        Merge the active adapter weights into the base weights

        Args:
            safe_merge (`bool`, *optional*):
                If True, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`List[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # no adapter to merge
            return

        for active_adapter in adapter_names:
            if active_adapter in self.fourierft_spectrum.keys():
                base_layer = self.get_base_layer()
                delta_weight = transpose(self.get_delta_weight(active_adapter), self.fan_in_fan_out)
                if safe_merge:
                    # Note that safe_merge will be slower than the normal merge
                    # because of the copy operation.
                    orig_weights = base_layer.weight.data.clone()
                    orig_weights += delta_weight

                    if not torch.isfinite(orig_weights).all():
                        raise ValueError(
                            f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                        )

                    base_layer.weight.data = orig_weights
                else:
                    base_layer.weight.data += delta_weight
                self.merged_adapters.append(active_adapter)
        # v3.6: after merge, base.weight already contains delta; clear the cache so that the next unmerge does not use a stale delta
        self.clear_delta_cache()
        self.bump_spectrum_version()

    def unmerge(self) -> None:
        """
        This method unmerges all merged adapter layers from the base weights.
        """
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.fourierft_spectrum.keys():
                delta_weight = transpose(self.get_delta_weight(active_adapter), self.fan_in_fan_out)
                self.get_base_layer().weight.data -= delta_weight
        # v3.6: after unmerge, base.weight is back to the original; clear the cache (its value is the stale pre-merge delta)
        self.clear_delta_cache()
        self.bump_spectrum_version()

    def get_delta_weight(self, adapter) -> torch.Tensor:
        return super().get_delta_weight(adapter)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        previous_dtype = x.dtype

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.fourierft_spectrum.keys():
                    continue

                delta_w = self.get_delta_weight(active_adapter)
                x = x.to(delta_w.dtype)
                result = result + F.linear(x, delta_w)

        result = result.to(previous_dtype)
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "fourierft." + rep
