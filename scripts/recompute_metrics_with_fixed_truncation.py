"""Offline approximate evaluation: recompute the six metrics on all nlg_samples.jsonl files with the fixed truncation logic."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def truncate_v2(text: str) -> str:
    text = (text or "").strip()
    for stop in ("\ninput:", "\noutput:", "input:", "output:",
                 "\n\n", "<|endoftext|>"):
        i = text.find(stop)
        if i > 0:
            text = text[:i]
    if "\n" in text:
        text = text.split("\n", 1)[0].strip()
    m = re.search(r"[.!?](?:\s|$)", text)
    if m and m.end() >= 5:
        text = text[:m.end()].strip()
    return text


def compute_metrics(preds: List[str], refs: List[List[str]]) -> Dict[str, float]:
    out = {"BLEU": None, "NIST": None, "METEOR": None,
           "ROUGE_L": None, "CIDEr": None, "TER": None}
    ref_grid = None
    try:
        import sacrebleu
        max_refs = max(len(r) for r in refs) if refs else 1
        ref_grid = [[(r[i] if i < len(r) else "") for r in refs]
                    for i in range(max_refs)]
        out["BLEU"] = float(sacrebleu.corpus_bleu(preds, ref_grid).score)
    except Exception as e:
        print(f"  [BLEU] failed: {e}")
    if ref_grid is not None:
        try:
            import sacrebleu
            out["TER"] = float(sacrebleu.corpus_ter(preds, ref_grid).score)
        except Exception as e:
            print(f"  [TER] failed: {e}")
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rg = []
        for p, r_list in zip(preds, refs):
            best = max(scorer.score(r, p)["rougeL"].fmeasure
                       for r in (r_list or [""]))
            rg.append(best)
        out["ROUGE_L"] = 100.0 * (sum(rg) / max(1, len(rg)))
    except Exception as e:
        print(f"  [ROUGE_L] failed: {e}")
    try:
        import nltk
        proj_nltk = ROOT / ".nltk_data"
        if str(proj_nltk) not in nltk.data.path:
            nltk.data.path.insert(0, str(proj_nltk))
        from nltk.translate.meteor_score import meteor_score
        scores = []
        for p, r_list in zip(preds, refs):
            tok_refs = [r.split() for r in (r_list or [""])]
            scores.append(meteor_score(tok_refs, p.split()))
        out["METEOR"] = 100.0 * (sum(scores) / max(1, len(scores)))
    except Exception as e:
        print(f"  [METEOR] failed: {e}")
    try:
        from nltk.translate.nist_score import corpus_nist
        list_of_refs = [[r.split() for r in (rs or [""])] for rs in refs]
        hyps = [p.split() for p in preds]
        out["NIST"] = float(corpus_nist(list_of_refs, hyps, n=4))
    except Exception as e:
        print(f"  [NIST] failed: {e}")
    try:
        from pycocoevalcap.cider.cider import Cider
        gts = {i: list(r) for i, r in enumerate(refs)}
        res = {i: [p] for i, p in enumerate(preds)}
        c, _ = Cider().compute_score(gts, res)
        out["CIDEr"] = float(c)
    except Exception as e:
        print(f"  [CIDEr] failed: {e}")
    return out


def parse_run_id(run_id: str) -> Tuple[str, str, str]:
    parts = run_id.split("_")
    # Strip tags such as PA_ / SOTA_ (several prefixes are supported)
    while parts and parts[0] in ("PA", "SOTA"):
        parts = parts[1:]
    if len(parts) >= 4 and parts[0] == "gpt2" and parts[1] == "medium":
        task = parts[2]
        method_parts = []
        for p in parts[3:]:
            if p.startswith("seed"):
                break
            method_parts.append(p)
        return ("gpt2", task, "_".join(method_parts))
    return ("?", "?", "?")


def _fmt(v):
    if v is None:
        return ""
    try:
        return f"{float(v):.2f}"
    except Exception:
        return str(v)


def main():
    sample_files = sorted(RESULTS.glob("*/nlg_samples.jsonl"))
    if not sample_files:
        print("[err] no nlg_samples.jsonl found")
        sys.exit(1)
    print(f"[info] found {len(sample_files)} runs")

    master_fp = RESULTS / "master_table.csv"
    old_metrics = {}
    if master_fp.exists():
        with master_fp.open() as f:
            for row in csv.DictReader(f):
                old_metrics[row["run_id"]] = row

    rows = []
    for sp in sample_files:
        run_id = sp.parent.name
        items = [json.loads(l) for l in sp.open()]
        preds_old = [x.get("prediction", "") for x in items]
        preds_new = [truncate_v2(x.get("prediction", "")) for x in items]
        refs = [x.get("references", []) for x in items]

        print(f"[run] {run_id}  n={len(items)}", flush=True)
        m_new = compute_metrics(preds_new, refs)
        # OLD metrics: only BLEU is computed (reference; ROUGE/METEOR are too slow)
        try:
            import sacrebleu
            max_refs = max(len(r) for r in refs) if refs else 1
            ref_grid = [[(r[i] if i < len(r) else "") for r in refs]
                        for i in range(max_refs)]
            bleu_old = float(sacrebleu.corpus_bleu(preds_old, ref_grid).score)
        except Exception:
            bleu_old = None
        m_old = {"BLEU": bleu_old}

        (sp.parent / "metrics_fixed.json").write_text(json.dumps({
            "n_samples_used": len(items),
            "truncation": "v2.2 first-sentence",
            "metrics_fixed_50sample": m_new,
            "metrics_old_50sample": m_old,
        }, indent=2))

        model, task, method = parse_run_id(run_id)
        master_row = old_metrics.get(run_id, {})
        rows.append({
            "run_id": run_id,
            "model": model,
            "task": task,
            "method": method,
            "n_samples": len(items),
            "BLEU_old_train":   master_row.get("BLEU", ""),
            "METEOR_old_train": master_row.get("METEOR", ""),
            "ROUGE_old_train":  master_row.get("ROUGE_L", ""),
            "BLEU_old_50":      _fmt(m_old.get("BLEU")),
            "BLEU_new_50":      _fmt(m_new.get("BLEU")),
            "NIST_new_50":      _fmt(m_new.get("NIST")),
            "METEOR_new_50":    _fmt(m_new.get("METEOR")),
            "ROUGE_new_50":     _fmt(m_new.get("ROUGE_L")),
            "CIDEr_new_50":     _fmt(m_new.get("CIDEr")),
            "TER_new_50":       _fmt(m_new.get("TER")),
        })

    out_csv = RESULTS / "_fixed_eval_table.csv"
    with out_csv.open("w", newline="") as f:
        cols = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print()
    print("=" * 135)
    print("== FIXED-TRUNCATION ESTIMATED METRICS (n=50 samples per run) ==")
    print("=" * 135)
    print(f"{'task':8s} {'method':22s} {'BLEU_old50':>10s} "
          f"{'BLEU_new50':>10s} {'METEOR':>8s} {'ROUGE_L':>8s} "
          f"{'NIST':>7s} {'CIDEr':>6s} {'TER':>7s}")
    for r in sorted(rows, key=lambda x: (x["task"], x["method"],
                                         -float(x["BLEU_new_50"] or 0))):
        print(f"{r['task']:8s} {r['method']:22s} "
              f"{r['BLEU_old_50']:>10s} {r['BLEU_new_50']:>10s} "
              f"{r['METEOR_new_50']:>8s} {r['ROUGE_new_50']:>8s} "
              f"{r['NIST_new_50']:>7s} {r['CIDEr_new_50']:>6s} "
              f"{r['TER_new_50']:>7s}")
    print(f"\n[done] wrote {out_csv}")


if __name__ == "__main__":
    main()
