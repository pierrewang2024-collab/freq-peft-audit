# ============================================================================
# File: code/data_loaders.py
# Purpose: load the NLG (E2E/WebNLG/DART) and NLU (GLUE: SST-2/MNLI/QNLI/RTE) datasets and
# return HF Dataset objects plus the tokenized train / validation / test sets.
# Input: task_cfg dict (with dataset/name/kind/max_length/num_labels), tokenizer
# Output: (train_ds, eval_ds, test_ds, raw_eval_ds); for NLG, raw_eval_ds keeps the raw
# references used for BLEU computation.
# Upstream dependencies: datasets, transformers
# Downstream users: experiments/run.py
# Version: v2.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Unified loading entry for HF datasets + tokenization (NLG / NLU)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# With datasets 2.21 + huggingface_hub 0.24+, script-based datasets (e2e_nlg/dart/web_nlg)
# trigger the HfFileSystem.open decoding bug; a monkey-patch is installed before importing datasets.
try:
    from _hf_compat import apply_hf_compat
    apply_hf_compat()
except Exception:
    pass


# ---------------------- public API ----------------------

def load_task(task_cfg: Dict[str, Any], tokenizer, *,
              cache_dir: Optional[str] = None,
              max_train_samples: Optional[int] = None,
              max_eval_samples: Optional[int] = None):
    """Unified entry.

    Returns (train_ds, eval_ds, test_ds, raw_eval_ds, data_collator, info)
      - train_ds / eval_ds / test_ds: tokenized HF Dataset
      - raw_eval_ds: NLG only; keeps the raw input / references for BLEU after model.generate
      - data_collator: the matching DataCollator (CausalLM / SeqCls)
      - info: dict with metadata such as num_labels / label_list / kind
    """
    kind = task_cfg.get("kind", "nlg")
    if kind == "nlg":
        return _load_nlg(task_cfg, tokenizer,
                         cache_dir=cache_dir,
                         max_train_samples=max_train_samples,
                         max_eval_samples=max_eval_samples)
    elif kind == "nlu":
        return _load_nlu(task_cfg, tokenizer,
                         cache_dir=cache_dir,
                         max_train_samples=max_train_samples,
                         max_eval_samples=max_eval_samples)
    else:
        raise ValueError(f"unknown task.kind: {kind}")


# ---------------------- NLG ----------------------

# Rules for mapping the input fields of NLG tasks to text
# The dataset schema may differ slightly across HF versions; keep this robust
_NLG_TEMPLATES = {
    "e2e_nlg":  {"src_field": "meaning_representation", "tgt_field": "human_reference"},
    "web_nlg":  {"src_field": None, "tgt_field": None},  # see _format_webnlg
    "dart":     {"src_field": None, "tgt_field": None},  # see _format_dart
}


def _format_webnlg(example):
    """WebNLG's modified_triple_sets / lex fields."""
    triples = example.get("modified_triple_sets", {}).get("mtriple_set", [[]])
    if isinstance(triples, list) and triples and isinstance(triples[0], list):
        triples = triples[0]
    src = " | ".join(str(t) for t in triples) if triples else ""
    lex = example.get("lex", {})
    refs = lex.get("text", []) if isinstance(lex, dict) else []
    tgt = refs[0] if refs else ""
    return src, tgt, refs


def _format_dart(example):
    """DART's tripleset / annotations.text fields."""
    tripleset = example.get("tripleset", [])
    src = " | ".join([" : ".join(t) for t in tripleset]) if tripleset else ""
    ann = example.get("annotations", {})
    refs = ann.get("text", []) if isinstance(ann, dict) else []
    tgt = refs[0] if refs else ""
    return src, tgt, refs


def _format_e2e(example):
    src = example.get("meaning_representation", "")
    tgt = example.get("human_reference", "")
    refs = [tgt]
    return src, tgt, refs


def _format_alpaca(example):
    """Alpaca-Cleaned. Fields: instruction / input / output.

    The NLG eval framework expects (src, tgt, refs):
      src = "<instruction>\\n\\n<input>" (only the instruction if input is empty)
      tgt = output; refs = [output] (alpaca provides no multiple references)
    """
    instr = (example.get("instruction") or "").strip()
    inp = (example.get("input") or "").strip()
    out = (example.get("output") or "").strip()
    src = instr if not inp else f"{instr}\n\n{inp}"
    return src, out, [out]


def _format_samsum(example):
    """SAMSum dialogue summarization. Fields: dialogue / summary. Single reference."""
    src = (example.get("dialogue") or "").strip()
    tgt = (example.get("summary") or "").strip()
    return src, tgt, [tgt]


_NLG_FORMATTERS = {
    "e2e_nlg": _format_e2e,
    "web_nlg": _format_webnlg,
    "dart":    _format_dart,
    "samsum":  _format_samsum,
}


def _resolve_nlg_dataset(name: str):
    """name -> (hf_path, hf_config, formatter, eval_split)"""
    name = name.lower()
    if name in ("e2e", "e2e_nlg"):
        return ("e2e_nlg", None, _format_e2e, "validation")
    if name in ("webnlg", "web_nlg"):
        return ("web_nlg", "release_v3.0_en", _format_webnlg, "dev")
    if name in ("dart",):
        return ("dart", None, _format_dart, "validation")
    if name in ("samsum",):
        # The original authors removed samsum from the Hub in 2024; try the official renamed repository and a parquet mirror in turn.
        # _load_nlg tries the candidate list in order and uses the first one that works (same schema: dialogue/summary).
        return (["samsum", "Samsung/samsum", "knkarthick/samsum", "gimmaru/samsum"],
                None, _format_samsum, "validation")
    if name in ("alpaca", "alpaca_cleaned", "yahma/alpaca-cleaned"):
        # Cache the dataset to .hf_cache/datasets beforehand
        return ("yahma/alpaca-cleaned", None, _format_alpaca, "train")
    raise ValueError(f"unknown NLG dataset: {name}")


def _load_nlg(task_cfg, tokenizer, *, cache_dir, max_train_samples, max_eval_samples):
    from datasets import load_dataset
    from transformers import default_data_collator

    ds_name = task_cfg.get("dataset", task_cfg.get("name", "e2e_nlg"))
    hf_path, hf_cfg, formatter, eval_split = _resolve_nlg_dataset(ds_name)
    max_length = int(task_cfg.get("max_length", 128))

    # hf_path may be a list of candidates (e.g. several mirrors after the original samsum repository was removed); they are tried in order
    candidates = hf_path if isinstance(hf_path, (list, tuple)) else [hf_path]
    ds = None
    last_err = None
    for cand in candidates:
        try:
            if hf_cfg:
                ds = load_dataset(cand, hf_cfg, cache_dir=cache_dir, trust_remote_code=True)
            else:
                ds = load_dataset(cand, cache_dir=cache_dir, trust_remote_code=True)
            print(f"  [data] loaded dataset from: {cand}")
            break
        except Exception as e:
            last_err = e
            print(f"  [data] candidate failed: {cand} ({type(e).__name__}); trying next...")
    if ds is None:
        raise RuntimeError(f"all candidate data sources failed: {candidates}; last error: {last_err}")

    train_split = "train" if "train" in ds else list(ds.keys())[0]
    # Datasets with a single split (e.g. alpaca has only "train") are split 90/5/5 (train/val/test) automatically
    if len(ds.keys()) == 1:
        full = ds[train_split]
        # A fixed seed makes the split reproducible; shuffle before splitting
        full = full.shuffle(seed=42)
        n = len(full)
        n_train = int(n * 0.90)
        n_val = int(n * 0.05)
        ds = {
            "train":      full.select(range(0, n_train)),
            "validation": full.select(range(n_train, n_train + n_val)),
            "test":       full.select(range(n_train + n_val, n)),
        }
        train_split, eval_split, test_split = "train", "validation", "test"
        print(f"  [data] single-split dataset auto-split → train={len(ds['train'])} "
              f"val={len(ds['validation'])} test={len(ds['test'])}")
    else:
        if eval_split not in ds:
            eval_split = "validation" if "validation" in ds else \
                         "valid" if "valid" in ds else \
                         "test" if "test" in ds else list(ds.keys())[-1]
        test_split = "test" if "test" in ds else eval_split

    def _to_text(example):
        src, tgt, refs = formatter(example)
        prompt = f"input: {src}\noutput: "
        full   = prompt + str(tgt) + tokenizer.eos_token
        return {"prompt": prompt, "full_text": full, "target": str(tgt), "references": refs}

    raw_train = ds[train_split].map(_to_text, remove_columns=ds[train_split].column_names)
    raw_eval  = ds[eval_split].map(_to_text,  remove_columns=ds[eval_split].column_names)
    raw_test  = ds[test_split].map(_to_text,  remove_columns=ds[test_split].column_names)

    if max_train_samples:
        raw_train = raw_train.select(range(min(max_train_samples, len(raw_train))))
    if max_eval_samples:
        raw_eval  = raw_eval.select(range(min(max_eval_samples,  len(raw_eval))))
        raw_test  = raw_test.select(range(min(max_eval_samples,  len(raw_test))))

    def _tokenize_train(ex):
        # Tokenize the full text; the prompt part gets label = -100 and is excluded from the loss
        enc = tokenizer(ex["full_text"], truncation=True, max_length=max_length,
                        padding="max_length", return_tensors=None)
        input_ids = enc["input_ids"]
        labels = list(input_ids)
        # Compute the prompt length and set the labels of the prompt part to -100
        prompt_ids = tokenizer(ex["prompt"], truncation=True, max_length=max_length,
                               return_tensors=None)["input_ids"]
        plen = min(len(prompt_ids), len(labels))
        labels[:plen] = [-100] * plen
        # The pad part is also -100
        pad_id = tokenizer.pad_token_id
        labels = [-100 if t == pad_id else l for t, l in zip(input_ids, labels)]
        enc["labels"] = labels
        return enc

    def _tokenize_eval(ex):
        # At evaluation time only the prompt is tokenized (the model continues it with generate)
        enc = tokenizer(ex["prompt"], truncation=True, max_length=max_length,
                        padding="max_length", return_tensors=None)
        return enc

    train_ds = raw_train.map(_tokenize_train,
                             remove_columns=[c for c in raw_train.column_names if c != "references"])
    eval_ds  = raw_eval.map(_tokenize_eval,
                            remove_columns=[c for c in raw_eval.column_names
                                            if c not in ("references", "target", "prompt")])
    test_ds  = raw_test.map(_tokenize_eval,
                            remove_columns=[c for c in raw_test.column_names
                                            if c not in ("references", "target", "prompt")])

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # Important: default_data_collator must be used, not DataCollatorForLanguageModeling(mlm=False).
    # The latter unconditionally overwrites batch["labels"] with input_ids.clone() (only pad positions set to -100),
    # which discards the "prompt labels = -100" set up in _tokenize_train; the model would then treat the prompt
    # as a training target too. This matters little for a high-capacity adapter such as LoRA but is fatal for the 0.048M FourierFT:
    # the training target fills with repetitions of "input: ... output: ", and after a few hundred steps the generations consist only of tokens such as *** / ---.
    collator = default_data_collator
    info = {"kind": "nlg", "dataset": ds_name}
    return train_ds, eval_ds, test_ds, raw_eval, collator, info


# ---------------------- NLU ----------------------

_GLUE_KEYS = {
    "sst2":  ("sentence", None,        2, "validation"),
    "mnli":  ("premise",  "hypothesis", 3, "validation_matched"),
    "qnli":  ("question", "sentence",  2, "validation"),
    "rte":   ("sentence1", "sentence2", 2, "validation"),
}


def _load_nlu(task_cfg, tokenizer, *, cache_dir, max_train_samples, max_eval_samples):
    from datasets import load_dataset
    from transformers import DataCollatorWithPadding

    name = task_cfg.get("name", "sst2").lower()
    if "/" in str(task_cfg.get("dataset", "")):
        # config 'glue/rte' -> ('glue', 'rte')
        sub = task_cfg["dataset"].split("/")[-1]
    else:
        sub = name

    if sub not in _GLUE_KEYS:
        raise ValueError(f"unknown NLU task: {sub}")
    s1, s2, num_labels, eval_split = _GLUE_KEYS[sub]
    max_length = int(task_cfg.get("max_length", 128))

    ds = load_dataset("glue", sub, cache_dir=cache_dir, trust_remote_code=True)
    train_split = "train" if "train" in ds else list(ds.keys())[0]
    if eval_split not in ds:
        eval_split = "validation" if "validation" in ds else list(ds.keys())[-1]

    def _tok(ex):
        if s2:
            return tokenizer(ex[s1], ex[s2], truncation=True, max_length=max_length)
        return tokenizer(ex[s1], truncation=True, max_length=max_length)

    train_ds = ds[train_split].map(_tok, batched=True)
    eval_ds  = ds[eval_split].map(_tok,  batched=True)
    test_ds  = eval_ds  # The labels of the GLUE test split are not public, so eval = test

    keep = ["input_ids", "attention_mask", "label"]
    if "token_type_ids" in train_ds.column_names: keep.append("token_type_ids")
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep])
    eval_ds  = eval_ds.remove_columns([c for c in eval_ds.column_names  if c not in keep])
    train_ds = train_ds.rename_column("label", "labels")
    eval_ds  = eval_ds.rename_column("label", "labels")

    if max_train_samples:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    if max_eval_samples:
        eval_ds  = eval_ds.select(range(min(max_eval_samples,  len(eval_ds))))
    test_ds = eval_ds

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    info = {"kind": "nlu", "dataset": sub, "num_labels": num_labels}
    return train_ds, eval_ds, test_ds, eval_ds, collator, info
