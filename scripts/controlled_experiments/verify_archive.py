#!/usr/bin/env python3
"""Archive and protocol verification of the additional controlled experiments.

Scan results/*__REB_* (excluding SMOKE), deduplicate by (name, lr, seed) (keeping the latest directory with a primary metric),
read metrics.json + config_snapshot.json of every run, and output:
  1) a CSV archive (one row per run: metrics + the resolved key configuration) -> results/rebuttal_runs.csv
  2) protocol verification (checked item by item against the protocol of the paper; WARN on mismatch)

Protocol reference (Table 1 / Appendix A of the paper):
  GPT-2 WebNLG:  10 epochs, batch 64, warmup 25, FP32, greedy b1/nr0, seeds 42/43/44,
                 24 c_attn matrices, 98,304 parameters (172,032 for DoRA including the magnitude vectors)
  RoBERTa classification: batch 8, warmup 100, query/value, head 592,130;
                 RTE 10 epochs, SST-2 1000 steps; 36K tier 36,864 / 294K tier 294,912 adapter parameters
Intended differences (part of the experimental design, not deviations): the learning rate follows an extended ladder; the
  target_modules of the frequency-domain methods change from full coverage to c_attn (this is the matched-coverage experiment itself).

Usage: python3 scripts/controlled_experiments/verify_archive.py [--csv output path]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

DIR_PAT = re.compile(r'__REB_(?P<name>[a-z0-9_]+)_lr(?P<lr>[0-9eE.+-]+)_s(?P<seed>\d+)$')

EXPECT = {
    "webnlg": dict(batch=64, epochs=10, warmup=25, beams=1, nr=0,
                   target=["c_attn"], params_ok={98304, 172032}),
    "e2e":    dict(batch=64, epochs=10, warmup=25, beams=5, nr=2,
                   target=["c_attn"], params_ok={98304, 172032}),
    "rte":    dict(batch=8, warmup=100, target=["query", "value"],
                   params_ok={628994, 887042}),
    "sst2":   dict(batch=8, warmup=100, target=["query", "value"],
                   params_ok={628994, 887042}),
}


def task_of(name):
    for k in ("webnlg_", "e2e_", "rte_", "sst2_"):
        if name.startswith(k):
            return k[:-1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/rebuttal_runs.csv")
    args = ap.parse_args()

    rows = []
    for d in glob.glob("results/*__REB_*"):
        m = DIR_PAT.search(d)
        if not m or "_SMOKE" in d:
            continue
        mp, cp = f"{d}/metrics.json", f"{d}/config_snapshot.json"
        if not os.path.exists(mp) or not os.path.exists(cp):
            continue
        try:
            met = json.load(open(mp))
            snap = json.load(open(cp))
        except Exception:
            continue
        val = met.get("BLEU") if met.get("BLEU") is not None else met.get("accuracy")
        if val is None:
            continue
        tr = snap.get("training", {}) or {}
        mh = snap.get("method_hyperparams", {}) or {}
        # Effective precedence in run.py: training.warmup_steps > top-level warmup_steps (the RoBERTa chain uses the top-level value 100)
        warmup_eff = tr.get("warmup_steps")
        if warmup_eff is None:
            warmup_eff = snap.get("warmup_steps")
        rows.append(dict(
            mtime=os.path.getmtime(d), dir=os.path.basename(d),
            name=m.group("name"), lr=m.group("lr"), seed=int(m.group("seed")),
            metric="BLEU" if met.get("BLEU") is not None else "acc",
            value=round(float(val), 4), meteor=met.get("METEOR"),
            rouge=met.get("ROUGE_L"), ter=met.get("TER"),
            params=met.get("trainable_params"),
            method=snap.get("method"),
            cfg_lr=tr.get("lr"), epochs=tr.get("epochs"), warmup=warmup_eff,
            max_steps=tr.get("max_steps"), batch=snap.get("batch_size"),
            grad_accum=snap.get("grad_accum_steps"),
            beams=snap.get("num_beams"), nr=snap.get("no_repeat_ngram_size"),
            target=mh.get("target_modules") or tr.get("target_modules"),
            K=mh.get("n_frequency"), rank=mh.get("r"), alpha=mh.get("lora_alpha"),
            scaling=mh.get("scaling"),
            eval_only=bool(snap.get("eval_only")),
        ))

    # Deduplication: for each (name, lr, seed) keep the latest valid directory (re-eval creates a new directory with the same tag)
    best = {}
    for r in sorted(rows, key=lambda r: r["mtime"]):
        best[(r["name"], r["lr"], r["seed"])] = r
    rows = sorted(best.values(), key=lambda r: (r["name"], float(r["lr"]), r["seed"]))

    # Protocol verification
    warns = []
    for r in rows:
        t = task_of(r["name"])
        if t is None:
            continue
        e = EXPECT[t]
        pre = f"{r['name']}@{r['lr']}/s{r['seed']}"
        if r["batch"] != e["batch"]:
            warns.append(f"{pre}: batch={r['batch']} (expected {e['batch']})")
        if e.get("epochs") and r["epochs"] != e["epochs"]:
            warns.append(f"{pre}: epochs={r['epochs']} (expected {e['epochs']})")
        if r["warmup"] != e["warmup"]:
            warns.append(f"{pre}: warmup={r['warmup']} (expected {e['warmup']})")
        if e.get("beams") and (r["beams"], r["nr"]) != (e["beams"], e["nr"]):
            warns.append(f"{pre}: decoding=({r['beams']},{r['nr']}) (expected ({e['beams']},{e['nr']}))")
        if sorted(r["target"] or []) != sorted(e["target"]):
            # Skip the full-coverage reference points (fisher_ext/fisher_r1/waveft_full cover all 96 projections by design)
            if r["name"] not in {"webnlg_fisher_ext", "webnlg_fisher_r1", "webnlg_waveft_full"}:
                warns.append(f"{pre}: target={r['target']} (expected {e['target']})")
        if r["params"] not in e["params_ok"]:
            warns.append(f"{pre}: params={r['params']} (expected {sorted(e['params_ok'])})")
        if t == "sst2" and r["max_steps"] != 1000:
            warns.append(f"{pre}: max_steps={r['max_steps']} (expected 1000)")
        if t == "rte" and r["max_steps"] not in (None, 0):
            warns.append(f"{pre}: RTE must not set max_steps, got {r['max_steps']}")
        # The lr in the snapshot must match the tag (guards against a failed lr override).
        # Exception: re-eval directories (eval_only) do not pass --lr; the snapshot records the YAML base value, and the training directory is the source of truth for the lr.
        if (not r["eval_only"] and r["cfg_lr"] is not None
                and abs(float(r["cfg_lr"]) - float(r["lr"])) > 1e-12):
            warns.append(f"{pre}: snapshot lr={r['cfg_lr']} differs from the tag lr={r['lr']}!")

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["empty"])
        w.writeheader()
        for r in rows:
            r2 = dict(r)
            r2.pop("mtime")
            w.writerow(r2)

    n3 = defaultdict(int)
    for r in rows:
        n3[(r["name"], r["lr"])] += 1
    print(f"[archive] {len(rows)} valid runs ({sum(1 for v in n3.values() if v >= 3)} configurations with 3 seeds)")
    print(f"[archive] CSV written: {args.csv}")
    if warns:
        print(f"[verify] {len(warns)} mismatches:")
        for w in warns:
            print("  WARN:", w)
        sys.exit(1)
    print("[verify] all protocol checks passed (batch/epochs/warmup/decoding/target/parameter count/lr consistency)")


if __name__ == "__main__":
    main()
