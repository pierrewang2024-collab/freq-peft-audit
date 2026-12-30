# ============================================================================
# File: code/eval_runner.py
# Purpose: final evaluation of the model after training
# - NLG: generate from the prompts of raw_eval and compute BLEU/NIST/METEOR/ROUGE-L/CIDEr against the references
# - NLU: the built-in evaluate of the HF Trainer (accuracy + F1)
# Input: (model, tokenizer, raw_eval_ds or eval_ds, info)
# Output: metrics dict
# Upstream dependencies: transformers, evaluate, nltk, sacrebleu (optional)
# Downstream users: experiments/run.py
# Version: v2.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Unified evaluation entry (NLG/NLU)."""
from __future__ import annotations

from typing import Any, Dict, List

import torch


# ---------------------- public API ----------------------

def evaluate_model(model, tokenizer, info: Dict[str, Any], *,
                   raw_eval_ds=None, eval_ds=None,
                   max_new_tokens: int = 48, batch_size: int = 8,
                   device=None, max_eval_samples=None,
                   num_beams: int = 1, length_penalty: float = 1.0,
                   no_repeat_ngram_size: int = 3,
                   run_dir=None) -> Dict[str, float]:
    kind = info.get("kind", "nlg")
    if kind == "nlg":
        # Pass the task config through to _eval_nlg so that it can take max_length from it (for Llama,
        # tokenizer.model_max_length=131072 would overflow on int conversion, so the task length must be used explicitly)
        task_cfg = info.get("task", {})
        return _eval_nlg(model, tokenizer, raw_eval_ds,
                         max_new_tokens=max_new_tokens, batch_size=batch_size,
                         device=device, max_eval_samples=max_eval_samples,
                         num_beams=num_beams, length_penalty=length_penalty,
                         no_repeat_ngram_size=no_repeat_ngram_size,
                         run_dir=run_dir, task_cfg=task_cfg)
    elif kind == "nlu":
        return _eval_nlu(model, eval_ds, tokenizer=tokenizer, batch_size=batch_size, device=device)
    raise ValueError(f"unknown kind: {kind}")


# ---------------------- NLG ----------------------

def _eval_nlg(model, tokenizer, raw_eval_ds, *,
              max_new_tokens, batch_size, device, max_eval_samples,
              num_beams=1, length_penalty=1.0, no_repeat_ngram_size=3,
              run_dir=None, task_cfg=None) -> Dict[str, float]:
    """Generate from the prompts, then compute BLEU/NIST/METEOR/ROUGE-L/CIDEr.

    Generation settings:
      - num_beams=1 (greedy): BLEU is 1-2 points lower than with beam=5, but this avoids the deadlock of
        multi-layer ifft2 with beam search in the NPU + FourierFT setting (a known issue with the kernel and transformers 5.x)
      - max_new_tokens=48: E2E references average 23 words (~35 BPE tokens); 90 is too long and leads to repetitive continuations
      - no_repeat_ngram_size=3: mitigates GPT-2 repetition
      - progress is printed every 10 batches (important for telling an NPU deadlock from normal operation)
    """
    if raw_eval_ds is None:
        return {"BLEU": None, "NIST": None, "METEOR": None, "ROUGE_L": None, "CIDEr": None, "TER": None}
    if max_eval_samples:
        n = min(max_eval_samples, len(raw_eval_ds))
        raw_eval_ds = raw_eval_ds.select(range(n))

    model.eval()
    device = device or next(model.parameters()).device

    # Generation with a decoder-only model requires left padding; otherwise the outputs of shorter items in a batch are misaligned (BLEU 1-3 points lower)
    _orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        preds: List[str] = []
        refs:  List[List[str]] = []
        inputs_all = list(raw_eval_ds)
        n_batches = (len(inputs_all) + batch_size - 1) // batch_size
        print(f"  [eval/nlg] start: {len(inputs_all)} samples, {n_batches} batches, "
              f"batch_size={batch_size}, num_beams={num_beams}, max_new_tokens={max_new_tokens}",
              flush=True)
        import time as _time
        _t_start = _time.time()

        for i in range(0, len(inputs_all), batch_size):
            batch = inputs_all[i:i + batch_size]
            prompts = [b["prompt"] for b in batch]
            # Fix for the Llama overflow: max_length was previously taken as tokenizer.model_max_length//2,
            # which happened to work for GPT-2 (1024 -> 512) but gave 65536 for Llama (model_max_length=131072),
            # and the int conversion in the C layer of the Rust tokenizer raised OverflowError.
            # The input max_length at evaluation must match training (from the task config) and must not rely on
            # the tokenizer's global model_max_length (which is the context-window limit of the model, not the
            # sequence length of this task). Take it from the task config; fall back to 512 (the historical GPT-2 value) when absent.
            task_max_len = (task_cfg or {}).get("max_length") or 512
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                            max_length=int(task_max_len))
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    early_stopping=True if num_beams > 1 else False,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            # Cut off the prompt part (with left padding, input_ids.shape[1] is the longest prompt length, which is the correct cut point)
            gen = out[:, enc["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for b, d in zip(batch, decoded):
                # Post-processing: keep the first complete sentence (aligned with the NLG evaluation of the LoRA/FourierFT papers)
                # Important fix (v2.2): previously the text was cut only at "\ninput:" / "\noutput:" / the first newline,
                # but GPT-2 in batched generation often continues with the next sentence right after a period, without a newline, so
                # the decoded text contained 4-5 repeated sentences and BLEU/METEOR/ROUGE were heavily diluted.
                # Fix (standard practice):
                # 1) Prefer cutting at the trace of a following prompt (input:/output:/newline)
                # 2) Otherwise stop right after the first sentence-ending punctuation
                # 3) If the result is very short (<5 characters), keep the whole text so that BLEU stays valid
                txt = d.strip()
                # (a) cut at a newline / a following prompt continuation
                for stop in ("\ninput:", "\noutput:", "input:", "output:",
                             "\n\n", "<|endoftext|>"):
                    idx = txt.find(stop)
                    if idx > 0:
                        txt = txt[:idx]
                # (b) also cut at the first newline (keep a single line)
                if "\n" in txt:
                    txt = txt.split("\n", 1)[0].strip()
                # (c) keep the first complete sentence: period/question mark/exclamation mark + whitespace, or end of text
                # Note: avoid cutting decimals such as "2702.0" by requiring \s|$ instead of a bare .
                import re as _re
                m = _re.search(r"[.!?](?:\s|$)", txt)
                if m and m.end() >= 5:  # Accept the truncation only if at least 5 characters remain
                    txt = txt[:m.end()].strip()
                preds.append(txt)
                r = b.get("references") or [b.get("target", "")]
                if isinstance(r, str):
                    r = [r]
                refs.append([str(x) for x in r if str(x).strip()])
            # Progress printing (a key diagnostic point): every 10 batches, always flushed
            _bi = i // batch_size
            if (_bi + 1) % 10 == 0 or (_bi + 1) == n_batches:
                _elapsed = _time.time() - _t_start
                _eta = _elapsed / (_bi + 1) * (n_batches - _bi - 1)
                print(f"  [eval/nlg] batch {_bi + 1}/{n_batches}  "
                      f"elapsed={_elapsed:.0f}s  eta={_eta:.0f}s  "
                      f"preds={len(preds)}  last_pred={preds[-1][:60]!r}",
                      flush=True)
    finally:
        tokenizer.padding_side = _orig_padding_side

    if run_dir is not None:
        try:
            import json
            from pathlib import Path
            sample_path = Path(run_dir) / "nlg_samples.jsonl"
            with sample_path.open("w", encoding="utf-8") as f:
                for item, pred, ref_list in zip(inputs_all[:50], preds[:50], refs[:50]):
                    f.write(json.dumps({
                        "prompt": item.get("prompt", ""),
                        "prediction": pred,
                        "references": ref_list,
                    }, ensure_ascii=False) + "\n")
            empty = sum(1 for p in preds if not p.strip())
            print(f"  [eval/samples] saved={sample_path} empty_preds={empty}/{len(preds)}")
        except Exception as e:
            print(f"  [eval/samples] save failed: {e}")

    return _compute_nlg_metrics(preds, refs)


def _compute_nlg_metrics(preds: List[str], refs: List[List[str]]) -> Dict[str, float]:
    """BLEU / NIST / METEOR / ROUGE-L / CIDEr / TER, all returned as scalars in the 0-100 range.

    TER (Translation Edit Rate): lower is better; a standard NLG metric in the LoRA paper.
    """
    out = {"BLEU": None, "NIST": None, "METEOR": None, "ROUGE_L": None, "CIDEr": None, "TER": None}

    # --- BLEU + TER (sacrebleu) ---
    # The SacreBLEU corpus API requires refs to be a rectangular matrix of shape [num_refs, num_examples];
    # per-example ragged refs cannot be passed directly. Padding with empty strings previously let an empty prediction treat the empty string as its
    # "closest reference", which rewarded it unfairly on multi-reference datasets such as DART.
    # Fix: after filtering empty references, pad by repeating the last valid reference of that example; every cell of the matrix
    # is then a valid natural-language reference, which preserves max-match semantics over multiple references and does not reward empty predictions.
    ref_grid = None
    try:
        import sacrebleu
        clean_refs = []
        for sent_refs in refs:
            valid = [str(r) for r in sent_refs if str(r).strip()]
            clean_refs.append(valid or [""])
        max_refs = max(len(r) for r in clean_refs) if clean_refs else 1
        ref_grid = [
            [sent_refs[min(i, len(sent_refs) - 1)] for sent_refs in clean_refs]
            for i in range(max_refs)
        ]
        out["BLEU"] = float(sacrebleu.corpus_bleu(preds, ref_grid).score)
    except Exception as e:
        print(f"  [eval/BLEU] failed: {e}")

    # --- TER (sacrebleu.corpus_ter) ---
    # TER needs a strict ref shape; reuse ref_grid. Skip if the ref_grid cannot be built.
    if ref_grid is not None:
        try:
            import sacrebleu
            out["TER"] = float(sacrebleu.corpus_ter(preds, ref_grid).score)
        except Exception as e:
            print(f"  [eval/TER] failed: {e}")

    # --- ROUGE-L (evaluate or rouge_score) ---
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = []
        for p, r_list in zip(preds, refs):
            best = max(scorer.score(r, p)["rougeL"].fmeasure for r in (r_list or [""]))
            scores.append(best)
        out["ROUGE_L"] = 100.0 * (sum(scores) / max(1, len(scores)))
    except Exception as e:
        print(f"  [eval/ROUGE_L] failed: {e}")

    # --- METEOR (nltk) ---
    # Data lookup order: env NLTK_DATA > project .nltk_data > default path
    # In offline mode (HF_HUB_OFFLINE=1) nothing is downloaded automatically; the metric is computed only if the data already exists
    try:
        import os as _os
        import nltk
        # Add the in-project .nltk_data to the search path
        from pathlib import Path as _Path
        _proj_nltk = _Path(__file__).resolve().parent.parent / ".nltk_data"
        if str(_proj_nltk) not in nltk.data.path:
            nltk.data.path.insert(0, str(_proj_nltk))
        # Also add NLTK_DATA from the environment
        if _os.environ.get("NLTK_DATA"):
            for p in _os.environ["NLTK_DATA"].split(":"):
                if p and p not in nltk.data.path:
                    nltk.data.path.insert(0, p)

        from nltk.translate.meteor_score import meteor_score
        # Check that the required resources are present; if one is missing, behave according to offline mode
        _missing = []
        for _r in ("corpora/wordnet", "corpora/omw-1.4"):
            try:
                nltk.data.find(_r)
            except LookupError:
                _missing.append(_r)
        if _missing:
            offline = _os.environ.get("HF_HUB_OFFLINE", "0") == "1" or \
                      _os.environ.get("NLTK_OFFLINE", "0") == "1"
            if offline:
                raise RuntimeError(f"nltk data missing in offline mode: {_missing}; "
                                   f"please prefetch to {_proj_nltk}")
            for r in ("wordnet", "omw-1.4", "punkt"):
                nltk.download(r, download_dir=str(_proj_nltk), quiet=True)

        scores = []
        for p, r_list in zip(preds, refs):
            # METEOR does not need the punkt tokenizer (.split() also works, as in the LoRA paper)
            tokenized_refs = [r.split() for r in (r_list or [""])]
            scores.append(meteor_score(tokenized_refs, p.split()))
        out["METEOR"] = 100.0 * (sum(scores) / max(1, len(scores)))
    except Exception as e:
        print(f"  [eval/METEOR] failed: {e}")

    # --- NIST + CIDEr (pycocoevalcap) ---
    try:
        from pycocoevalcap.cider.cider import Cider
        gts = {i: list(r) for i, r in enumerate(refs)}
        res = {i: [p] for i, p in enumerate(preds)}
        cider_score, _ = Cider().compute_score(gts, res)
        out["CIDEr"] = float(cider_score)
    except Exception as e:
        print(f"  [eval/CIDEr] failed: {e}")

    try:
        from nltk.translate.nist_score import corpus_nist
        list_of_refs = [[r.split() for r in (rs or [""])] for rs in refs]
        hypotheses = [p.split() for p in preds]
        out["NIST"] = float(corpus_nist(list_of_refs, hypotheses, n=4))
    except Exception as e:
        print(f"  [eval/NIST] failed: {e}")

    return out


# ---------------------- NLU ----------------------

def _eval_nlu(model, eval_ds, *, batch_size, device, tokenizer=None) -> Dict[str, float]:
    if eval_ds is None:
        return {"accuracy": None, "f1": None}
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    model.eval()
    device = device or next(model.parameters()).device
    # Fix: evaluate_model() received a tokenizer argument but never forwarded it to _eval_nlu,
    # and the model (wrapped by FourierFT/peft) never had a .tokenizer/._tokenizer attribute,
    # so the getattr fallback always returned None and a DataLoader without a collate_fn was used; default_collate on variable-length
    # input_ids then failed with a RuntimeError because of inconsistent sequence lengths. Now a DataCollatorWithPadding is built from the
    # explicitly passed tokenizer whenever available, with the fallback used only when it is missing.
    if tokenizer is None:
        tokenizer = getattr(model, "tokenizer", None) or getattr(model, "_tokenizer", None)
    if tokenizer is not None:
        collator = DataCollatorWithPadding(tokenizer)
        loader = DataLoader(eval_ds, batch_size=batch_size, collate_fn=collator)
    else:
        # If eval_ds was already padded to max_length in data_loaders, no collator is needed
        loader = DataLoader(eval_ds, batch_size=batch_size)
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            out = model(**{k: v for k, v in batch.items() if k != "labels"})
            logits = out.logits if hasattr(out, "logits") else out[0]
            preds.extend(logits.argmax(dim=-1).detach().cpu().tolist())
            labels.extend(batch["labels"].detach().cpu().tolist())

    acc = sum(int(p == l) for p, l in zip(preds, labels)) / max(1, len(labels))
    # macro-F1
    try:
        from sklearn.metrics import f1_score
        f1 = float(f1_score(labels, preds, average="macro"))
    except Exception:
        f1 = None
    return {"accuracy": float(acc), "f1": f1}
