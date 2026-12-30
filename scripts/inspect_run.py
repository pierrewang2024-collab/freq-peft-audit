# ============================================================================
# File: scripts/inspect_run.py
# Purpose: print the paths of all artifacts of one experiment, given its run_id
# Input: --run_id <run_id>  --results_root results
# Output: terminal output (list of paths + existence + file size)
# Upstream dependencies: standard library only
# Downstream users: manual inspection / CI
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""List all artifact paths under results/<run_id>/ for a run_id."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", required=True)
    p.add_argument("--results_root", default="results")
    args = p.parse_args()

    rd = Path(args.results_root) / args.run_id
    if not rd.exists():
        print(f"[ERR] run_dir does not exist: {rd}")
        return

    print(f"[run_id]  {args.run_id}")
    print(f"[dir]     {rd}")
    print(f"")
    expected = [
        "config_snapshot.json",
        "seeds.json",
        "train.log",
        "metrics.json",
    ]
    for name in expected:
        f = rd / name
        if f.exists():
            print(f"  [✓] {f}    ({f.stat().st_size} bytes)")
        else:
            print(f"  [×] {f}    (missing)")

    # Other files
    print("\n[other files]")
    others = [p for p in rd.iterdir() if p.name not in expected]
    for p in sorted(others):
        if p.is_dir():
            print(f"  [dir]  {p}/")
        else:
            print(f"  [file] {p}    ({p.stat().st_size} bytes)")

    # Look it up in master_table.csv
    mt = Path(args.results_root) / "master_table.csv"
    if mt.exists():
        print(f"\n[rows in master_table.csv matching {args.run_id}]")
        text = mt.read_text().splitlines()
        if not text:
            print("  (none)")
        else:
            header = text[0]
            print(f"  {header}")
            for ln in text[1:]:
                if args.run_id in ln:
                    print(f"  {ln}")
    else:
        print("\n[master_table.csv does not exist]")


if __name__ == "__main__":
    main()
