#!/usr/bin/env python3
# ============================================================================
# File: scripts/prefetch_models_and_datasets.py
# Purpose: on a machine with internet access, pre-download all HF models + datasets needed by the experiments into a large shared directory.
# The training machines (without direct access to hf.co) read them through the mounted shared directory, so they need no network.
#
# Usage:
# # (optional) use a mirror to speed up the download
#   export HF_ENDPOINT=https://hf-mirror.com
# export HF_TOKEN=hf_xxx   # required for gated repositories (Llama)
#   python3 scripts/prefetch_models_and_datasets.py
#
# # download only a subset
#   python3 scripts/prefetch_models_and_datasets.py --models gpt2-medium --datasets e2e_nlg
#
# Output:
# <ROOT>/.hf_cache/hub/                   <- HF model cache (snapshots + blobs)
# <ROOT>/.hf_cache/datasets/              <- HF datasets cache
# <ROOT>/local_models/<safe_name>/        <- a copy of the model snapshots, so that the yaml files can point to them directly
#                                             （e.g. gpt2-medium → local_models/gpt2-medium/）
#
# Input arguments:
# --models      "gpt2-medium,meta-llama/Llama-3-8B" or "all" (default all)
# --datasets    "e2e_nlg,glue/sst2,glue/rte,..." or "all" (default all)
# --skip_models   download only the datasets
# --skip_datasets download only the models
#
# Upstream dependencies: huggingface_hub, datasets
# Downstream users: experiments/configs/*.yaml (model.name points to the local path)
# Version: v2.4.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Pre-download all models/datasets needed by the experiments into a large shared directory."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Apply the compatibility patch before importing datasets
sys.path.insert(0, str(ROOT / "code"))
try:
    from _hf_compat import apply_hf_compat
    apply_hf_compat()
except Exception:
    pass

# ---- Models + datasets to download by default ----
DEFAULT_MODELS = [
    "gpt2-medium",
    # Llama-3-8B (gated; requires HF_TOKEN); comment out this line to skip it
    "meta-llama/Meta-Llama-3-8B",
]

# Dataset format: (hf_path, hf_config or None)
DEFAULT_DATASETS = [
    ("e2e_nlg",  None),
    ("web_nlg",  "release_v3.0_en"),
    ("dart",     None),
    ("glue",     "sst2"),
    ("glue",     "mnli"),
    ("glue",     "qnli"),
    ("glue",     "rte"),
]


def _safe_name(name: str) -> str:
    return name.replace("/", "__").replace(":", "_")


def _ensure_env(cache_base: Path):
    cache_base.mkdir(parents=True, exist_ok=True)
    (cache_base / "hub").mkdir(exist_ok=True)
    (cache_base / "datasets").mkdir(exist_ok=True)
    (cache_base / "transformers").mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(cache_base)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_base / "transformers")
    os.environ["HF_DATASETS_CACHE"] = str(cache_base / "datasets")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_base / "hub")
    print(f"[env] HF_HOME = {cache_base}")
    if "HF_ENDPOINT" in os.environ:
        print(f"[env] HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")
    if os.environ.get("HF_TOKEN"):
        print(f"[env] HF_TOKEN = ****{os.environ['HF_TOKEN'][-4:]}")


def _download_model(repo_id: str, local_dir_root: Path) -> Path:
    """Download one HF model into the hub cache and create a snapshot link under local_models/<safe_name>/."""
    from huggingface_hub import snapshot_download

    print(f"\n[model] {repo_id} ...")
    t0 = time.time()
    token = os.environ.get("HF_TOKEN") or None
    # Download all weights + config + tokenizer files
    snap_path = snapshot_download(
        repo_id=repo_id,
        token=token,
        local_files_only=False,
        # Skip .ot / .msgpack files (large and unused)
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.tflite", "*.onnx", "*.gguf"],
    )
    snap_path = Path(snap_path)
    elapsed = time.time() - t0
    print(f"  -> snapshot: {snap_path}")
    print(f"  -> elapsed:  {elapsed:.1f}s")

    # Create a stable path local_models/<safe_name>/ so that the yaml can point to "local_models/gpt2-medium" directly
    local_link = local_dir_root / _safe_name(repo_id)
    if local_link.exists() or local_link.is_symlink():
        if local_link.is_symlink() or local_link.is_dir():
            try:
                if local_link.is_symlink():
                    local_link.unlink()
                else:
                    shutil.rmtree(local_link)
            except Exception:
                pass
    try:
        local_link.symlink_to(snap_path, target_is_directory=True)
        print(f"  -> symlink:  {local_link}  ->  {snap_path}")
    except OSError:
        # Fall back to copying on file systems without symlink support
        shutil.copytree(snap_path, local_link)
        print(f"  -> copied:   {local_link}")
    return local_link


def _download_dataset(hf_path: str, hf_config):
    """Download one HF dataset into the datasets cache."""
    from datasets import load_dataset
    tag = f"{hf_path}/{hf_config}" if hf_config else hf_path
    print(f"\n[dataset] {tag} ...")
    t0 = time.time()
    try:
        if hf_config:
            ds = load_dataset(hf_path, hf_config, trust_remote_code=True)
        else:
            ds = load_dataset(hf_path, trust_remote_code=True)
        print(f"  -> splits: {list(ds.keys())}")
        for split, sub in ds.items():
            print(f"     {split:12s} n={len(sub):>7d}")
        print(f"  -> elapsed: {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"  [ERROR] failed: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_base", default=str(ROOT / ".hf_cache"))
    p.add_argument("--local_models_dir", default=str(ROOT / "local_models"))
    p.add_argument("--models", default="all")
    p.add_argument("--datasets", default="all")
    p.add_argument("--skip_models", action="store_true")
    p.add_argument("--skip_datasets", action="store_true")
    args = p.parse_args()

    cache_base = Path(args.cache_base)
    local_dir = Path(args.local_models_dir); local_dir.mkdir(parents=True, exist_ok=True)
    _ensure_env(cache_base)

    # --- Models ---
    if not args.skip_models:
        if args.models == "all":
            models = DEFAULT_MODELS
        else:
            models = [m.strip() for m in args.models.split(",") if m.strip()]
        print(f"\n=== models to fetch ({len(models)}) ===")
        results = []
        for m in models:
            try:
                local = _download_model(m, local_dir)
                results.append((m, str(local), "OK"))
            except Exception as e:
                msg = str(e)[:200]
                print(f"  [ERROR] {m}: {msg}")
                results.append((m, "", f"FAIL: {msg}"))
        print("\n[summary models]")
        for m, p_, s in results:
            print(f"  {s:8s} {m:48s} -> {p_}")

    # --- Datasets ---
    if not args.skip_datasets:
        if args.datasets == "all":
            datasets = DEFAULT_DATASETS
        else:
            datasets = []
            for tok in args.datasets.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "/" in tok:
                    p, c = tok.split("/", 1)
                    datasets.append((p, c))
                else:
                    datasets.append((tok, None))
        print(f"\n=== datasets to fetch ({len(datasets)}) ===")
        for path, cfg in datasets:
            _download_dataset(path, cfg)

    print("\n[DONE] prefetch complete.")
    print(f"        models -> {local_dir}/")
    print(f"        datasets cache -> {cache_base}/datasets/")
    print("        On the training machine, source scripts/setup_env.sh and use the local_models paths.")


if __name__ == "__main__":
    sys.exit(main())
