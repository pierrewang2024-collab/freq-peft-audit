# ============================================================================
# File: code/utils_device.py
# Purpose: automatic device selection (one of NPU/CUDA/CPU) and common helpers:
# - get_device(prefer): return the highest-priority available device
# - device_str_for_hf: return the string 'npu'/'cuda'/'cpu' (for the HF Trainer)
# - empty_cache: cross-platform cache clearing
# - peak_memory_gb: cross-platform peak memory (GB)
# - sync_device: cross-platform synchronization
# - resolve_npu_id: parse the currently visible NPU id from the environment variable ASCEND_RT_VISIBLE_DEVICES
# Input: optional prefer argument ('auto'/'npu'/'cuda'/'cpu')
# Output: torch.device or string
# Upstream dependencies: torch; optionally torch_npu
# Downstream users: experiments/run.py, code/baselines/*.py, code/heuristics/*.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Cross-device helpers with a unified NPU / CUDA / CPU interface."""
from __future__ import annotations

import os
from typing import Optional

import torch

# The npu backend is imported only when torch_npu is installed; the try-except lets CUDA environments run too
_HAS_NPU = False
try:
    import torch_npu  # noqa: F401
    _HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    _HAS_NPU = False


def has_npu() -> bool:
    return _HAS_NPU


def has_cuda() -> bool:
    return torch.cuda.is_available()


def get_device(prefer: str = "auto") -> torch.device:
    """Return the highest-priority available device.

    prefer:
      - "auto": prefer NPU > CUDA > CPU
      - "npu" / "cuda" / "cpu": forced (falls back to CPU with a warning if unavailable)
    """
    prefer = prefer.lower()
    if prefer == "npu" and _HAS_NPU:
        return torch.device("npu")
    if prefer == "cuda" and has_cuda():
        return torch.device("cuda")
    if prefer == "cpu":
        return torch.device("cpu")
    # auto
    if _HAS_NPU:
        return torch.device("npu")
    if has_cuda():
        return torch.device("cuda")
    return torch.device("cpu")


def device_str() -> str:
    """Return the string 'npu' / 'cuda' / 'cpu' (compatible with device_map of the HF Trainer)."""
    d = get_device()
    return d.type


def empty_cache():
    """Cross-platform cache clearing."""
    if _HAS_NPU:
        try:
            torch.npu.empty_cache()
        except Exception:
            pass
    if has_cuda():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def sync_device(device: Optional[torch.device] = None):
    """Cross-platform synchronize."""
    device = device or get_device()
    if device.type == "npu" and _HAS_NPU:
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def peak_memory_gb(device: Optional[torch.device] = None) -> float:
    """Return the peak memory of the current device in GB; 0 on CPU."""
    device = device or get_device()
    try:
        if device.type == "npu" and _HAS_NPU:
            b = torch.npu.max_memory_allocated()
        elif device.type == "cuda":
            b = torch.cuda.max_memory_allocated()
        else:
            return 0.0
        return float(b) / (1024 ** 3)
    except Exception:
        return 0.0


def reset_peak_memory(device: Optional[torch.device] = None):
    device = device or get_device()
    try:
        if device.type == "npu" and _HAS_NPU:
            torch.npu.reset_peak_memory_stats()
        elif device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def resolve_npu_id() -> int:
    """Parse the id of the first card visible to the current process from ASCEND_RT_VISIBLE_DEVICES (Ascend) / CUDA_VISIBLE_DEVICES (NVIDIA)."""
    for k in ("ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        v = os.environ.get(k, "")
        if v:
            try:
                return int(v.split(",")[0].strip())
            except Exception:
                pass
    return 0


def describe() -> str:
    """Print the current device state (for debugging)."""
    d = get_device()
    parts = [f"device={d}"]
    try:
        if d.type == "npu" and _HAS_NPU:
            parts.append(f"name={torch.npu.get_device_name(0)}")
            parts.append(f"count={torch.npu.device_count()}")
        elif d.type == "cuda":
            parts.append(f"name={torch.cuda.get_device_name(0)}")
            parts.append(f"count={torch.cuda.device_count()}")
    except Exception:
        pass
    return "  ".join(parts)
