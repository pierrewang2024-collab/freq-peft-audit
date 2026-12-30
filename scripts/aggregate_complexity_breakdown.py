#!/usr/bin/env python3
# ============================================================================
# File: scripts/aggregate_complexity_breakdown.py
# Purpose: complexity accounting. Aggregate the probe/train/eval wall-clock phases, throughput, peak memory, adapter disk
# usage, and accelerator-hours into a complexity comparison table for the paper.
#
# Background: before the split-phase timing was added, experiments/run.py only printed the train_phase/eval_phase time,
# never timed the "probe" stage (Fisher heatmap backward / heuristic search / peft adapter injection) separately,
# and never wrote the adapter checkpoint size or the HF Trainer throughput (train_samples_per_second)
# to metrics.json in a structured way. Later runs record all of these fields.
#   method_apply_phase_min / train_phase_min / eval_phase_min /
#   throughput_train_samples_per_sec / adapter_size_mb / accelerator_hours
# For old runs (where these fields are missing) this script falls back to the time_min already in metrics.json plus
# a direct stat() of the adapter file size; for new runs it reads the fine-grained fields directly.
#
# Usage:
#   python3 scripts/aggregate_complexity_breakdown.py --glob "results/roberta_base_*_seed*__*" --group-by task,method
#   python3 scripts/aggregate_complexity_breakdown.py --glob "results/*_B64_*" --group-by task,method,budget
# ============================================================================
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict


def load_run(run_dir: str) -> dict | None:
    mpath = os.path.join(run_dir, "metrics.json")
    if not os.path.isfile(mpath):
        return None
    with open(mpath) as f:
        m = json.load(f)
    adapter_path = os.path.join(run_dir, "final_adapter.pt")
    if m.get("adapter_size_mb") is None and os.path.isfile(adapter_path):
        m["adapter_size_mb"] = round(os.path.getsize(adapter_path) / 1e6, 4)
    if m.get("accelerator_hours") is None and m.get("time_min") is not None:
        m["accelerator_hours"] = round(m["time_min"] / 60.0, 4)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="glob pattern of run directories, e.g. results/roberta_base_*_seed*__*")
    ap.add_argument("--task-method-regex", default=r"roberta_base_(?P<task>[a-z0-9]+)_(?P<method>.+?)_seed(?P<seed>\d+)__",
                     help="regular expression that extracts task/method/seed from the run-directory basename; must contain these three named groups")
    ap.add_argument("--fields", default="time_min,method_apply_phase_min,train_phase_min,eval_phase_min,"
                                         "throughput_train_samples_per_sec,adapter_size_mb,accelerator_hours,peak_mem_gb,trainable_params",
                     help="comma-separated list of metrics.json fields to aggregate")
    args = ap.parse_args()

    fields = args.fields.split(",")
    pattern = re.compile(args.task_method_regex)

    rows = []
    for d in sorted(glob.glob(args.glob)):
        if not os.path.isdir(d):
            continue
        base = os.path.basename(d)
        mo = pattern.match(base)
        if not mo:
            continue
        m = load_run(d)
        if m is None:
            continue
        row = {"task": mo.group("task"), "method": mo.group("method"), "seed": mo.group("seed"), "run_dir": d}
        for f in fields:
            row[f] = m.get(f)
        rows.append(row)

    print(f"[info] matched {len(rows)} runs")
    agg = defaultdict(list)
    for r in rows:
        agg[(r["task"], r["method"])].append(r)

    header = ["task", "method", "n"] + [f"{f}(mean)" for f in fields] + [f"{f}(sd)" for f in fields]
    print(",".join(header))
    for (task, method), grp in sorted(agg.items()):
        line = [task, method, str(len(grp))]
        means, sds = [], []
        for f in fields:
            vals = [g[f] for g in grp if g.get(f) is not None]
            if not vals:
                means.append("")
                sds.append("")
                continue
            mean = st.mean(vals)
            sd = st.stdev(vals) if len(vals) > 1 else 0.0
            means.append(f"{mean:.4f}")
            sds.append(f"{sd:.4f}")
        line += means + sds
        print(",".join(line))


if __name__ == "__main__":
    main()
