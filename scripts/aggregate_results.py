# ============================================================================
# scripts/aggregate_results.py
# Purpose: master_table.csv -> the six sub-tables of the results section (mean±std)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Aggregate mean±std over >=3 seeds by (model, task, method)."""
from __future__ import annotations
import argparse, csv, statistics
from collections import defaultdict
from pathlib import Path

NLG_M = ["BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr", "TER"]
NLU_M = ["accuracy", "f1"]
COST = ["trainable_params", "peak_mem_gb", "time_min"]
NLG_T = {"e2e", "webnlg", "dart"}
NLU_T = {"sst2", "mnli", "qnli", "rte"}


def _load(p):
    return list(csv.DictReader(p.open())) if p.exists() else []


def _f(s):
    try:
        return float(s) if s not in ("", None) else None
    except Exception:
        return None


def _ms(vs):
    vs = [v for v in vs if v is not None]
    if not vs: return None, None
    mu = statistics.fmean(vs)
    sd = statistics.pstdev(vs) if len(vs) > 1 else 0.0
    return mu, sd


def _fmt(mu, sd):
    return "" if mu is None else f"{mu:.4f}±{sd:.4f}"


def _agg(rows, keys, metrics):
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = tuple(r.get(x, "") for x in keys)
        for m in metrics:
            g[k][m].append(_f(r.get(m)))
    out = []
    for k, mv in g.items():
        rec = {x: v for x, v in zip(keys, k)}
        rec["n_seeds"] = len(next(iter(mv.values())))
        for m in metrics:
            mu, sd = _ms(mv[m])
            rec[m] = _fmt(mu, sd)
        out.append(rec)
    return out


def _w(p, rows, fields):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"[write] {p}  ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    args = ap.parse_args()
    root = Path(args.results_root)
    rows = _load(root / "master_table.csv")
    if not rows:
        print(f"[ERR] {root/'master_table.csv'} does not exist or is empty")
        return

    abl = [r for r in rows if str(r["run_id"]).startswith("abl_")]
    main_rows = [r for r in rows if not str(r["run_id"]).startswith("abl_")]

    def fr(fam, tasks):
        return [r for r in main_rows if r["model"] == fam and r["task"] in tasks]

    for name, sub, ms in [
        ("gpt2_nlg",  fr("gpt2",  NLG_T), NLG_M),
        ("gpt2_nlu",  fr("gpt2",  NLU_T), NLU_M),
        ("llama_nlg", fr("llama", NLG_T), NLG_M),
        ("llama_nlu", fr("llama", NLU_T), NLU_M),
    ]:
        a = _agg(sub, ["task", "method"], ms)
        _w(root / "tables" / f"{name}.csv", a, ["task", "method", "n_seeds"] + ms)

    cost_agg = _agg(main_rows, ["model", "task", "method"], COST)
    _w(root / "tables" / "cost.csv", cost_agg, ["model", "task", "method", "n_seeds"] + COST)

    for r in abl:
        parts = str(r["run_id"]).split("__")[0].split("_")
        r["abl_kind"] = "_".join(parts[:3]) if len(parts) >= 3 else parts[0]
        r["abl_variant"] = "_".join(parts[3:-1]) if len(parts) >= 4 else ""
    a = _agg(abl, ["abl_kind", "abl_variant"], NLG_M)
    _w(root / "tables" / "ablation.csv", a, ["abl_kind", "abl_variant", "n_seeds"] + NLG_M)

    print("[DONE] 6 sub-tables written to results/tables/")


if __name__ == "__main__":
    main()
