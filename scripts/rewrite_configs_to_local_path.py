#!/usr/bin/env python3
# ============================================================================
# File: scripts/rewrite_configs_to_local_path.py
# Purpose: rewrite model.name in experiments/configs/*.yaml from the HF Hub name (e.g. 'gpt2-medium')
# to a local path (e.g. '<project>/local_models/gpt2-medium').
# The training machines (without direct access to hf.co) then read the models from the local path, so they need no network.
# Usage:
# # dry-run: show what would change
#   python3 scripts/rewrite_configs_to_local_path.py --dry_run
# # apply
#   python3 scripts/rewrite_configs_to_local_path.py
# # revert with git checkout
#   git checkout experiments/configs/
# Upstream dependencies: none (plain text replacement)
# Downstream users: experiments/configs/*.yaml
# Version: v2.4.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Rewrite model.name in all yaml files to local paths."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Mapping from HF Hub name to local directory name (consistent with _safe_name in prefetch_models_and_datasets.py)
HUB_TO_LOCAL = {
    "gpt2-medium":                 "gpt2-medium",
    "meta-llama/Meta-Llama-3-8B":  "meta-llama__Meta-Llama-3-8B",
    "meta-llama/Llama-3-8B":       "meta-llama__Llama-3-8B",
}

# Reverse: local path -> detect that it has already been rewritten
LOCAL_TO_HUB = {v: k for k, v in HUB_TO_LOCAL.items()}


def rewrite_one(yaml_path: Path, local_root: Path, dry_run: bool):
    text = yaml_path.read_text()
    new_text = text
    changes = []
    for hub, local_name in HUB_TO_LOCAL.items():
        # Match the 'name: <hub>' line (quotes and trailing whitespace allowed)
        pattern = re.compile(rf'(^\s*name:\s*)["\']?{re.escape(hub)}["\']?\s*$', re.MULTILINE)
        local_full = (local_root / local_name).resolve()
        replacement = rf'\g<1>{local_full}'
        if pattern.search(new_text):
            new_text = pattern.sub(replacement, new_text)
            changes.append(f"{hub} -> {local_full}")
    if changes and not dry_run:
        yaml_path.write_text(new_text)
    return changes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs_dir", default=str(ROOT / "experiments" / "configs"))
    p.add_argument("--local_models_dir", default=str(ROOT / "local_models"))
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    cfg_dir = Path(args.configs_dir)
    local_root = Path(args.local_models_dir)
    files = sorted(cfg_dir.glob("*.yaml"))
    print(f"[scan] {len(files)} yaml files in {cfg_dir}")
    print(f"[scan] local_models_dir = {local_root}")
    if args.dry_run:
        print("[mode] DRY-RUN (no file written)")

    n_changed = 0
    for f in files:
        ch = rewrite_one(f, local_root, args.dry_run)
        if ch:
            n_changed += 1
            print(f"  [{'DRY' if args.dry_run else 'EDIT'}] {f.name}")
            for c in ch:
                print(f"      {c}")

    print(f"\n[DONE] {n_changed}/{len(files)} files {'would be' if args.dry_run else ''} changed.")


if __name__ == "__main__":
    main()
