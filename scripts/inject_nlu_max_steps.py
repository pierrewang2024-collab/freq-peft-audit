#!/usr/bin/env python3
# ============================================================================
# File: scripts/inject_nlu_max_steps.py
# Purpose: inject a max_steps field into every NLU yaml (aligned with the LoRA / FourierFT papers)
# epochs is left unchanged (as a fallback); max_steps only truncates the training
# Basis:
# - mnli  : the LoRA paper trains 10 epochs at batch size 32; with bs=8 this is about 1500 steps
# - qnli  : about 500 steps in the LoRA paper (bs=32), about 2000 at bs=8; conservatively 1500
# - sst2  : about 500 steps in the LoRA paper (bs=32), about 2000 at bs=8; conservatively 1000
# - rte   : small (2.5k); the full 10 epochs are about 3125 steps, no truncation needed
# Usage: python3 scripts/inject_nlu_max_steps.py [--dry-run]
# Version: v1.0
# Last updated: 2026-06-06
# ============================================================================
"""Inject the max_steps truncation field into every NLU yaml config."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG_DIR = ROOT / "experiments" / "configs"

# Aligned with the NLU benchmark of the LoRA paper (converted to bs=8)
NLU_MAX_STEPS = {
    "mnli":  1500,    # 393k samples, 491k steps for the full 10 epochs; truncated to 1500, about 0.3 epoch
    "qnli":  1500,    # 105k samples, 131k steps for the full 10 epochs; truncated to 1500, about 1.1 epochs
    "sst2":  1000,    # 67k  samples, 84k  steps for the full 10 epochs; truncated to 1000, about 1.2 epochs
    # rte is not truncated: 2.5k x 10 epochs / 8 = 3125 steps, about 8 min
}

NLU_TASKS = ("sst2", "mnli", "qnli", "rte")


def patch_yaml(path: Path, task: str, max_steps: int, dry: bool) -> bool:
    """Inject max_steps under the training section; overwrite it if it already exists."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    # Find the training: section
    out = []
    in_training = False
    has_max_steps = False
    injected = False
    for i, line in enumerate(lines):
        # Inside the training section
        if line.startswith("training:"):
            in_training = True
            out.append(line)
            continue
        # Already inside the training section: exit at the next top-level key (without indentation)
        if in_training and line and not line.startswith((" ", "\t")) and ":" in line:
            # Inject first if not yet done before exiting
            if not injected:
                out.append(f"  max_steps: {max_steps}    # auto-injected by inject_nlu_max_steps.py")
                injected = True
            in_training = False
            out.append(line)
            continue
        # An existing max_steps line inside the training section: replace it
        if in_training and line.strip().startswith("max_steps:"):
            out.append(f"  max_steps: {max_steps}    # auto-injected by inject_nlu_max_steps.py")
            has_max_steps = True
            injected = True
            continue
        out.append(line)
    # Still inside the training section at the end of the file (no following top-level key) and not yet injected
    if in_training and not injected:
        out.append(f"  max_steps: {max_steps}    # auto-injected by inject_nlu_max_steps.py")
        injected = True

    new_text = "\n".join(out)
    if not new_text.endswith("\n"):
        new_text += "\n"

    if new_text == text:
        return False

    if dry:
        print(f"  [DRY] would patch {path.name}  (had_max_steps={has_max_steps})")
    else:
        path.write_text(new_text, encoding="utf-8")
        print(f"  [PATCH] {path.name}  max_steps={max_steps}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not CFG_DIR.is_dir():
        print(f"[ERR] config dir not found: {CFG_DIR}")
        sys.exit(1)

    total = 0
    patched = 0
    for ymlpath in sorted(CFG_DIR.glob("*.yaml")):
        name = ymlpath.stem
        # Parse <model>_<task>_<method>
        for task in NLU_TASKS:
            if f"_{task}_" in name and task in NLU_MAX_STEPS:
                total += 1
                ok = patch_yaml(ymlpath, task, NLU_MAX_STEPS[task], args.dry_run)
                if ok:
                    patched += 1
                break

    print(f"\n[done] scanned={total}, patched={patched}, dry_run={args.dry_run}")


if __name__ == "__main__":
    main()
