#!/usr/bin/env python3
# ============================================================================
# File: scripts/aggregate_main_results.py
# Purpose: aggregate the experiment data from results/master_table.csv and the per-run metrics.json
# into results/_v3_full/aggregated/main_results.csv (the unified data source for the paper's tables).
# into results/_v3_full/aggregated/main_results.csv (the unified data source for the main tables).
#
# Output columns (standardized):
#   run_id, run_tag, model, task, method, search_kind, config_label,
#   seed, BLEU, NIST, METEOR, ROUGE_L, CIDEr, TER,
#   trainable_params, peak_mem_gb, time_min, status
#
# where config_label is used to separate small-budget configurations from others
#                       llama3_p0, llama3_p1, ...}
# in the LaTeX tables.
#
# Usage:
#   python3 scripts/aggregate_main_results.py
# # Output: results/_v3_full/aggregated/main_results.csv
#
# Version: v1.0
# ============================================================================
"""Unified aggregation of the main-table data (compatible with several run-name generations)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MASTER = RESULTS / "master_table.csv"
OUT_DIR = RESULTS / "_v3_full" / "aggregated"
OUT_CSV = OUT_DIR / "main_results.csv"

# Mapping from run_id prefix to config_label
PREFIX2LABEL = {
    "U3_": "v3uni",
    "SOTA3_": "v3sota",
    "PA_": "paper_aligned",
    "SOTA_": "sota_v1",
    "SMOKE_": "smoke",
    "LLAMA3_": "llama3",
}


def parse_run_id(run_id: str) -> Dict[str, Optional[str]]:
    """Parse model / task / method / search_kind / config_label / seed from run_id.

    Typical run_id forms:
      U3_gpt2_medium_dart_lora_seed42__20260609-185313__bec983__v3uni
      SOTA3_gpt2_medium_webnlg_heufouft_pso_seed42__20260609-181806__0c294b__v3sota
      gpt2_medium_e2e_lora_seed42__20260605-230504__99941b           (old)
      gpt2_medium_webnlg_vera_seed42__20260607-225148__267d73__makeup
    """
    rid = run_id
    config_label = "legacy"
    # 1) Split off the prefix
    for prefix, label in PREFIX2LABEL.items():
        if rid.startswith(prefix):
            config_label = label
            rid = rid[len(prefix):]
            break

    # 2) A trailing __<tag> (e.g. __makeup / __v3uni / __paper_aligned), if present, overrides the label
    parts = rid.split("__")
    if len(parts) >= 4:
        # parts[0]=core, parts[1]=YYYYMMDD-HHMMSS, parts[2]=hash, parts[3]=tag
        tag = parts[-1]
        if tag and not re.match(r"^[0-9]{8}-[0-9]{6}$", tag) and not re.match(r"^[0-9a-f]{6}$", tag):
            config_label = tag
        core = parts[0]
    else:
        core = parts[0]

    # 3) Parse the core: gpt2_medium_<task>_<method...>_seedXX
    tokens = core.split("_")
    seed_idx = next((i for i, t in enumerate(tokens) if t.startswith("seed")), -1)
    seed = tokens[seed_idx][4:] if seed_idx >= 0 else None
    method_tokens = tokens[3:seed_idx] if seed_idx > 3 else tokens[3:]
    method_full = "_".join(method_tokens) if method_tokens else "unknown"

    # search_kind: heufouft_pso -> search_kind=pso; None for non-heufouft methods
    search_kind = None
    method = method_full
    if method_full.startswith("heufouft_"):
        search_kind = method_full[len("heufouft_"):]
        # method is kept as "heufouft_<kind>" for grouping

    return {
        "model": f"{tokens[0]}_{tokens[1]}" if len(tokens) >= 2 else (tokens[0] if tokens else "unknown"),
        "task": tokens[2] if len(tokens) >= 3 else "unknown",
        "method": method,
        "search_kind": search_kind,
        "config_label": config_label,
        "seed": seed,
    }


def _safe_float(x) -> Optional[float]:
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_master_rows() -> list:
    """Read all rows of master_table.csv and return list[dict]."""
    if not MASTER.exists():
        print(f"[err] master_table.csv does not exist: {MASTER}")
        return []
    with MASTER.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_metrics_json(run_id: str) -> Dict[str, Any]:
    """Try to read results/<run_id>/metrics.json; return an empty dict on failure."""
    p = RESULTS / run_id / "metrics.json"
    if not p.exists():
        return {}
    try:
        with p.open(encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def merge_one(master_row: Dict[str, str]) -> Dict[str, Any]:
    """One row of master_table.csv + metrics.json + parsed run_id -> standardized row."""
    rid = master_row["run_id"]
    parsed = parse_run_id(rid)
    mj = load_metrics_json(rid)

    # Numbers are taken from metrics.json first, then from master_table.csv
    def _v(key, master_key=None):
        master_key = master_key or key
        v = _safe_float(mj.get(key))
        if v is None:
            v = _safe_float(master_row.get(master_key))
        return v

    return {
        "run_id": rid,
        "config_label": parsed["config_label"],
        "model": parsed["model"] or master_row.get("model"),
        "task": parsed["task"] or master_row.get("task"),
        "method": parsed["method"] or master_row.get("method"),
        "search_kind": parsed["search_kind"],
        "seed": parsed["seed"] or master_row.get("seed"),
        "BLEU":   _v("BLEU"),
        "NIST":   _v("NIST"),
        "METEOR": _v("METEOR"),
        "ROUGE_L": _v("ROUGE_L"),
        "CIDEr":  _v("CIDEr"),
        "TER":    _v("TER"),
        "trainable_params": _v("trainable_params"),
        "peak_mem_gb":     _v("peak_mem_gb"),
        "time_min":        _v("time_min"),
        "status": "ok" if mj else ("master_only" if master_row.get("BLEU") else "missing"),
    }


def main():
    rows_master = load_master_rows()
    print(f"[info] master_table.csv: {len(rows_master)} rows")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merged = [merge_one(r) for r in rows_master]
    # Sort by (config_label, task, method) for reuse in LaTeX
    merged.sort(key=lambda r: (r["config_label"] or "", r["task"] or "", r["method"] or ""))

    cols = [
        "run_id", "config_label", "model", "task", "method", "search_kind", "seed",
        "BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr", "TER",
        "trainable_params", "peak_mem_gb", "time_min", "status",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in merged:
            w.writerow(r)
    print(f"[ok] wrote {OUT_CSV}  ({len(merged)} rows)")

    # Short summary: counts grouped by config_label
    from collections import Counter
    cnt = Counter(r["config_label"] for r in merged)
    print("[summary] rows by config_label:")
    for k, v in cnt.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
