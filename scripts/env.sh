#!/usr/bin/env bash
# ============================================================================
# File: scripts/env.sh
# Usage: source scripts/env.sh        (it must be sourced, not executed)
# Purpose:
# - set the HF environment variables needed by the project in one place
# - by default point to the in-project .hf_cache/ (models + datasets pre-downloaded by the prefetch script)
# - enable offline mode (*_OFFLINE=1) by default, to prevent hangs caused by network timeouts
# - users can export their own values before sourcing to override the defaults
# Note:
# experiments/run.py already contains the same logic in _setup_hf_env(),
# so running run.py alone does not require sourcing this script. It is provided for:
# - the surrounding scripts (inspect / aggregate / dataset exploration)
# - users who prefer to source it before calling python
# Version: v2.1
# Last updated: 2026-06-05
# ============================================================================

# Project root (the script may be sourced from any location; fall back to BASH_SOURCE)
_HEUFOU_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"

# HF cache variables (kept if the user has already exported them)
export HF_HOME="${HF_HOME:-${_HEUFOU_ROOT}/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${_HEUFOU_ROOT}/.hf_cache/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${_HEUFOU_ROOT}/.hf_cache/hub}"

# Offline mode (on by default; to download a new model online, export HF_HUB_OFFLINE=0 before sourcing)
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# Noise reduction (fewer progress bars when running 100+ runs)
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
export HF_DATASETS_TRUST_REMOTE_CODE="${HF_DATASETS_TRUST_REMOTE_CODE:-1}"

# Suppress tokenizer parallelism warnings (often raised by the HF Trainer with multiple workers)
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# Python path: lets `python -m experiments.run` find the modules under code/
export PYTHONPATH="${_HEUFOU_ROOT}/code:${_HEUFOU_ROOT}/experiments:${PYTHONPATH:-}"

# Friendly reminder
echo "[env] HEUFOU_ROOT       = ${_HEUFOU_ROOT}"
echo "[env] HF_HOME           = ${HF_HOME}"
echo "[env] HF_DATASETS_CACHE = ${HF_DATASETS_CACHE}"
echo "[env] TRANSFORMERS_CACHE= ${TRANSFORMERS_CACHE}"
echo "[env] HF_HUB_OFFLINE    = ${HF_HUB_OFFLINE}"
echo "[env] HF_DATASETS_OFFLINE = ${HF_DATASETS_OFFLINE}"
echo "[env] TRANSFORMERS_OFFLINE= ${TRANSFORMERS_OFFLINE}"
echo "[env] PYTHONPATH        = ${PYTHONPATH%%:*}:..."
echo "[env] OK. (use \`unset HF_HUB_OFFLINE\` to allow online fetch)"
