#!/usr/bin/env python3
"""Print the key package versions of HeuFouFT on the training machine and AMP compatibility diagnostics."""
from __future__ import annotations

import inspect
import os


def _version(module):
    return getattr(module, "__version__", "unknown")


def main():
    import torch
    import transformers
    import accelerate
    import torch_npu

    print("[versions]")
    for name, module in (
        ("torch", torch),
        ("torch_npu", torch_npu),
        ("transformers", transformers),
        ("accelerate", accelerate),
    ):
        print(f"{name}={_version(module)} path={getattr(module, '__file__', 'unknown')}")
    print("[environment]")
    for key in (
        "ACCELERATE_MIXED_PRECISION",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_VISIBLE_DEVICES",
        "RANK",
        "WORLD_SIZE",
    ):
        print(f"{key}={os.environ.get(key)}")
    print("[optimizer signatures]")
    print(f"torch.optim.Adam.step{inspect.signature(torch.optim.Adam.step)}")
    print(f"torch.optim.AdamW.step{inspect.signature(torch.optim.AdamW.step)}")
    npu_adamw = getattr(getattr(torch_npu, "optim", None), "NpuFusedAdamW", None)
    if npu_adamw is not None:
        print(f"torch_npu.optim.NpuFusedAdamW.step{inspect.signature(npu_adamw.step)}")
    else:
        print("torch_npu.optim.NpuFusedAdamW=unavailable")
    has_npu = hasattr(torch, "npu") and torch.npu.is_available()
    print(f"[npu] available={has_npu} count={torch.npu.device_count() if has_npu else 0}")
    if has_npu:
        print(f"[npu] device0={torch.npu.get_device_name(0)}")
    print("[assessment]")
    if "grad_scaler" not in str(inspect.signature(torch.optim.Adam.step)):
        print("torch.optim.Adam.step does not accept grad_scaler; NPU GradScaler must not call it in this environment.")
    print("Use npu_disable_amp: true for the immediate FP32 workaround. "
          "For BF16, install an Ascend-supported matched torch + torch_npu + CANN + Transformers/Accelerate stack.")


if __name__ == "__main__":
    main()
