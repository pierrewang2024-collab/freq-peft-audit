#!/bin/bash
# ============================================================================
# File: scripts/setup_env.sh
# Purpose: initialize the experiment environment variables on the training machine in one step
# - put the HF cache on a large disk, to avoid filling the home directory
# - fall back to a mirror (hf-mirror.com)
# - inject HF_TOKEN (read from ~/.huggingface/token if available)
# - check NPU visibility
# Usage: source scripts/setup_env.sh
# Note: it must be sourced (not run with bash), otherwise the exports do not reach the current shell
# Version: v2.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================

ROOT=$(cd "$(dirname "$BASH_SOURCE[0]")/.." && pwd)

# ---- HF cache paths ----
HF_CACHE_BASE="${HF_CACHE_BASE:-${ROOT}/.hf_cache}"
mkdir -p "$HF_CACHE_BASE/hub" "$HF_CACHE_BASE/datasets" "$HF_CACHE_BASE/transformers"
export HF_HOME="$HF_CACHE_BASE"
export TRANSFORMERS_CACHE="$HF_CACHE_BASE/transformers"
export HF_DATASETS_CACHE="$HF_CACHE_BASE/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE_BASE/hub"

echo "[env] HF_HOME=$HF_HOME"

# ---- HF token ----
if [ -z "$HF_TOKEN" ]; then
  if [ -f "$HOME/.huggingface/token" ]; then
    export HF_TOKEN="$(cat $HOME/.huggingface/token)"
    echo "[env] HF_TOKEN loaded from ~/.huggingface/token"
  else
    echo "[env] WARN: HF_TOKEN is not set; downloading gated repos (e.g. Llama) will fail"
    echo "      run 'huggingface-cli login' or 'export HF_TOKEN=hf_xxx'"
  fi
fi

# ---- Mirror (if huggingface.co is slow or unreachable) ----
# Disabled by default; uncomment the following line if needed
# export HF_ENDPOINT="https://hf-mirror.com"

# ---- Disable wandb ----
export WANDB_DISABLED=true
export TRANSFORMERS_VERBOSITY=warning

# ---- Disable tokenizer fork warnings ----
export TOKENIZERS_PARALLELISM=false

# ---- NPU visibility check ----
python3 - <<'PYEOF'
import sys
try:
    import torch, torch_npu
    n = torch.npu.device_count() if torch.npu.is_available() else 0
    print(f"[env] torch={torch.__version__}  torch_npu={torch_npu.__version__}  NPU x{n}")
    if n > 0:
        print(f"[env] device_name={torch.npu.get_device_name(0)}")
except Exception as e:
    print(f"[env] NPU check skipped: {e}")
PYEOF

echo "[env] ready. now you can run e.g."
echo "      python3 experiments/run.py --config experiments/configs/gpt2_medium_e2e_lora.yaml --seed 42"
