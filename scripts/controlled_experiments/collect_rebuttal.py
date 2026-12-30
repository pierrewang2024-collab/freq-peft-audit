#!/usr/bin/env python3
"""Summarize the additional controlled experiments (produced by scripts/controlled_experiments/run_rebuttal.sh).

Only runs whose directory name ends with __<TAG>_<name>_lr<lr>_s<seed> are counted (default TAG=REB).
If several directories share a (name, lr, seed) (a training-free re-evaluation creates a new directory with the same tag),
the one with a non-null primary metric is preferred. Grouped by (name, lr), the script prints the per-seed values, the mean, and the standard deviation,
and marks the best lr of each name. Diverged/failed runs are listed separately and must be reported as they are.

Usage:
  python3 scripts/controlled_experiments/collect_rebuttal.py [--results_root results] [--tag REB]
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

DIR_PAT = re.compile(
    r"__(?P<tag>[A-Za-z0-9]+)_(?P<name>[a-z0-9_]+)_lr(?P<lr>[0-9eE.+-]+)_s(?P<seed>\d+)$"
)

# The primary metric is BLEU for NLG and accuracy for NLU; each field name is probed for compatibility.
METRIC_KEYS = ("BLEU", "bleu", "eval_bleu", "accuracy", "eval_accuracy", "acc", "eval_acc")
PARAM_KEYS = ("trainable_params", "trainable_parameters", "num_trainable_params", "params_trainable")


def read_metrics(run_dir: Path):
    mf = run_dir / "metrics.json"
    if not mf.exists():
        return None
    try:
        return json.loads(mf.read_text())
    except json.JSONDecodeError:
        return None


def pick(d: dict, keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)):
            return k, float(v)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--tag", default="REB")
    args = ap.parse_args()

    raw = []  # (name, lr, seed, dir_name, data or None)
    for run_dir in sorted(Path(args.results_root).glob("*")):
        if not run_dir.is_dir():
            continue
        m = DIR_PAT.search(run_dir.name)
        if not m or m.group("tag") != args.tag:
            continue
        raw.append((m.group("name"), m.group("lr"), int(m.group("seed")),
                    run_dir.name, read_metrics(run_dir)))

    # First pass: for each (name, lr, seed) take the directory with a non-null primary metric (directories are ordered by time; later wins)
    by_key = {}
    for name, lr, seed, dname, data in raw:
        if data is None:
            continue
        mk, mv = pick(data, METRIC_KEYS)
        if mk is not None:
            pk, pv = pick(data, PARAM_KEYS)
            by_key[(name, lr, seed)] = (mk, mv, f"{pk}={pv:.0f}" if pk else "?")

    # Second pass: anything not covered by a valid directory goes to the incomplete list
    incomplete = []
    for name, lr, seed, dname, data in raw:
        if (name, lr, seed) not in by_key:
            why = "no/broken metrics.json" if data is None else "primary metric is null (evaluation dependency missing or training failed)"
            incomplete.append((dname, why))

    if not by_key and not incomplete:
        print(f"[empty] no run with TAG={args.tag} under {args.results_root}")
        return

    groups = defaultdict(list)   # (name, lr) -> [(seed, value, metric_key, params)]
    for (name, lr, seed), (mk, mv, params) in by_key.items():
        groups[(name, lr)].append((seed, mv, mk, params))

    by_name = defaultdict(list)
    for (name, lr), rows in groups.items():
        by_name[name].append((lr, rows))

    for name in sorted(by_name):
        print(f"\n== {name} ==")
        best_lr, best_mean = None, None
        for lr, rows in sorted(by_name[name], key=lambda x: x[0]):
            vals = [r[1] for r in rows]
            mean = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            mk = rows[0][2]
            seeds = " ".join(f"s{r[0]}={r[1]:.2f}" for r in sorted(rows))
            params = rows[0][3]
            print(f"  lr={lr:<8} {mk} mean={mean:.2f} ± {sd:.2f}  ({seeds})  [{params}]")
            if best_mean is None or mean > best_mean:
                best_lr, best_mean = lr, mean
        if best_lr is not None:
            print(f"  --> current best lr={best_lr} (mean={best_mean:.2f}); if it lies on the grid edge without diverging, extend the grid by the same rule")

    if incomplete:
        print("\n== incomplete / primary metric missing (must be reported; never dropped silently) ==")
        for d, why in incomplete:
            print(f"  {d}: {why}")


if __name__ == "__main__":
    main()
