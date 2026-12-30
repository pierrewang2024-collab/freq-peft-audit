# ============================================================================
# File: fourier_ft/__init__.py
# Purpose: public entry of the FourierFT package (exposes FourierFTConfig / FourierFTModel / FourierFTLayer)
# Input: package import
# Output: package-level symbols
# Upstream dependencies: config.py / model.py / layer.py in this directory
# Downstream users: code/train.py, code/evaluate.py, code/heuristics/*
# Version: v2.0 (derived from HuggingFace PEFT; the original copyright is retained)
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

from .config import FourierFTConfig
from .layer import FourierFTLayer, FourierFTLinear
from .model import FourierFTModel


__all__ = ["FourierFTConfig", "FourierFTLayer", "FourierFTLinear", "FourierFTModel"]

# Compatibility: register_peft_method exists only in peft >= 0.13
# It only lets the PEFT framework recognize the "fourierft" method name (for automatic dispatch via get_peft_model),
# while the baseline code here (vanilla_fourierft.py / heufouft_simple.py) instantiates
# FourierFTModel(model, config) directly and does not depend on the registry. So training works even with older peft
# versions that lack this API.
try:
    from peft.utils import register_peft_method
    register_peft_method(name="fourierft", model_cls=FourierFTModel, config_cls=FourierFTConfig)
except ImportError:
    # peft < 0.13 has no register_peft_method; direct instantiation of FourierFTModel is unaffected
    pass
except KeyError:
    # peft >= 0.18 ships its own official fourierft tuner, which occupies this name. The
    # vanilla_fourierft / heufouft / fisher paths in this repository all instantiate FourierFTModel(model, config) directly
    # and bypass get_peft_method dispatch; the registry is only a compatibility layer, so the name is yielded to the official implementation.
    # Note: never call get_peft_model with the name "fourierft" and expect it to dispatch to this repository's implementation.
    pass
