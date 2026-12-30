# ============================================================================
# File: experiments/run.py
# Purpose: unified experiment entry of the audit (driven by YAML configs).
# For a (model, task, method, seed) tuple it:
# (1) loads the base model + tokenizer
# (2) loads and tokenizes the dataset (NLG / NLU)
# (3) calls BASELINE_REGISTRY according to method (HeuFouFT uses the Fisher prior + simplified sampling)
# (4) trains with the HF Trainer and evaluates on eval/test
# (5) writes the full set of artifacts to run_dir
# (6) appends the core metrics to master_table.csv
# Input: --config experiments/configs/<...>.yaml  --seed 42
# Output: results/<run_id>/  +  results/master_table.csv
# Version: v2.1
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Unified experiment entry of the audit (real training)."""
from __future__ import annotations

import argparse
import os
import sys
import time
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "experiments"))


# ============================================================================
# Automatic HF cache environment setup
# ============================================================================
# Design goals:
# 1) users do not need to set `HF_HOME=... HF_DATASETS_CACHE=...` before every run
# 2) by default everything points to the in-project `.hf_cache/` (all models and datasets are pre-downloaded by the prefetch script)
# 3) offline mode is on by default: fail immediately instead of hanging silently when the connection drops
# 4) users can still override everything through environment variables (e.g. to download a new model online)
# ----------------------------------------------------------------------------
def _setup_hf_env():
    """Set the HF environment variables before importing datasets / transformers."""
    # Built-in cache directory of the project (output of the prefetch script)
    default_hf_home = str(ROOT / ".hf_cache")
    default_ds_cache = str(ROOT / ".hf_cache" / "datasets")
    default_hub_cache = str(ROOT / ".hf_cache" / "hub")

    # Used only when the user has not set it explicitly (overrides remain possible)
    os.environ.setdefault("HF_HOME", default_hf_home)
    os.environ.setdefault("HF_DATASETS_CACHE", default_ds_cache)
    os.environ.setdefault("TRANSFORMERS_CACHE", default_hub_cache)
    # Offline mode: if the project has been prefetched, do not try to go online (the training machines usually have no internet)
    # To download online, export HF_HUB_OFFLINE=0 to disable this temporarily
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # Disable the huggingface_hub progress bar to reduce log noise when running 100+ runs
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # Avoid datasets 3.x/4.x warnings
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")

_setup_hf_env()


# Fallback for the dataset-script decoding bug with datasets 2.21 + huggingface_hub 0.24+
try:
    from _hf_compat import apply_hf_compat
    apply_hf_compat()
except Exception:
    pass

from utils import (
    load_yaml_with_inherit, generate_run_id, make_run_dir,
    save_config_snapshot, save_metrics, append_master_table,
)


# ---------------------- step 1: model & tokenizer ----------------------

def _load_base_model_and_tokenizer(cfg: dict, num_labels=None):
    """Load the HF model according to cfg.model.family + cfg.task.kind.

    Returns (model, tokenizer, device).
    NPU is enabled automatically: the highest-priority device is chosen by utils_device.get_device().
    """
    import torch
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification,
    )
    from utils_device import get_device, describe, empty_cache, reset_peak_memory

    device = get_device()
    print(f"  [device] {describe()}")

    name = cfg["model"]["name"]
    family = cfg["model"]["family"]
    task_kind = cfg["task"]["kind"]
    # cache_dir of transformers should point to the HF hub cache (not the HF_HOME root)
    # _setup_hf_env() already sets TRANSFORMERS_CACHE by default; just read it here
    cache_dir = (os.environ.get("TRANSFORMERS_CACHE")
                 or (os.environ.get("HF_HOME", "") + "/hub" if os.environ.get("HF_HOME") else None)
                 or None)

    # tokenizer
    print(f"  [model] loading tokenizer: {name}  cache_dir={cache_dir}")
    tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Note: keep the default padding_side during training ('right' for GPT-2); otherwise, in bf16,
    # a decoder-only model with prefix padding makes the loss jump above 10 around step 50 and the grad norm explodes.
    # When evaluation needs left padding, eval_runner switches temporarily around generate (already implemented).

    # Choose the dtype (NPU 910B / A100 / H100 all support bf16 natively; the portable first choice)
    use_bf16 = bool(cfg.get("bf16", False))
    use_fp16 = bool(cfg.get("fp16", False)) and not use_bf16  # bf16 has higher priority
    if device.type == "cpu":
        dtype = torch.float32
    elif use_bf16:
        dtype = torch.bfloat16
    elif use_fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32

    # Load the base model
    print(f"  [model] loading model: {name}  task_kind={task_kind}  dtype={dtype}")
    # Enable low_cpu_mem_usage automatically for Llama / large models (8B needs ~16GB of CPU memory);
    # other families (gpt2, etc.) keep the previous behavior
    is_large = family.lower() in ("llama", "llama2", "llama3", "qwen", "mistral")
    extra_kwargs = {"low_cpu_mem_usage": True} if is_large else {}
    if task_kind == "nlu":
        n_lab = int(num_labels or cfg["task"].get("num_labels", 2))
        model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=n_lab, cache_dir=cache_dir, torch_dtype=dtype,
            **extra_kwargs,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            name, cache_dir=cache_dir, torch_dtype=dtype,
            **extra_kwargs,
        )
    model.to(device)
    reset_peak_memory(device)
    return model, tokenizer, device


# ---------------------- step 2: dataset ----------------------

def _load_dataset(cfg: dict, tokenizer):
    from data_loaders import load_task
    # Cache directory of the datasets library (_setup_hf_env has already set HF_DATASETS_CACHE)
    cache_dir = os.environ.get("HF_DATASETS_CACHE") or None
    max_train = cfg.get("max_train_samples")
    max_eval  = cfg.get("max_eval_samples")
    return load_task(
        cfg["task"], tokenizer,
        cache_dir=cache_dir,
        max_train_samples=max_train,
        max_eval_samples=max_eval,
    )


# ---------------------- step 3: method ----------------------

def _apply_method(model, cfg: dict, *, train_ds=None, collator=None, device=None, run_dir=None):
    """Call BASELINE_REGISTRY according to method, or run the HeuFouFT pipeline."""
    method = cfg["method"]
    # Guard: PyYAML parses "method_hyperparams:" followed by nothing as None (typical for full_ft, which has no hyperparameters)
    _mh_raw = cfg.get("method_hyperparams", {}) or {}
    mh = dict(_mh_raw)

    # These runtime options are consumed by the unified training entry and must also be passed to the HeuFouFT adapter,
    # which needs to know, before building FourierFTModel, that search/Fisher should be skipped and checkpoint restore is allowed.
    if cfg.get("load_adapter_path"):
        mh["load_adapter_path"] = cfg["load_adapter_path"]
    if cfg.get("external_indices_path"):
        mh["external_indices_path"] = cfg["external_indices_path"]

    # Inject task_type / target_modules / run_dir into mh so that the adapter can use them
    task_kind = cfg["task"]["kind"]
    mh.setdefault("task_type", "causal_lm" if task_kind == "nlg" else "seq_cls")
    mh.setdefault("target_modules", cfg.get("training", {}).get("target_modules", ["c_attn"]))
    if run_dir is not None:
        mh.setdefault("run_dir", str(run_dir))

    # Parallel fitness evaluation requires each worker to load the base model itself (closures cannot cross processes),
    # so the model source path and cache directory are injected.
    mh.setdefault("model_source_path", cfg.get("model", {}).get("name"))
    mh.setdefault("model_cache_dir",
                  os.environ.get("TRANSFORMERS_CACHE")
                  or (os.environ.get("HF_HOME", "") + "/hub" if os.environ.get("HF_HOME") else None))

    from baselines import BASELINE_REGISTRY, heufouft_set_ctx

    if method.startswith("heufouft_"):
        # Inject train_loader / device for HeuFouFT.
        # Note: the fitness search subsets are counted in batches (default train=256, val=128).
        # With the main-training batch_size (e.g. 64), the 13,211 WebNLG examples yield only 207
        # batches, so after filling train the val subset would be empty and the search would fail. The fitness loader therefore uses
        # a fixed small batch (default 8, as in the earlier protocol), decoupled from the main-training batch_size,
        # so that the fitness evaluation conditions are identical under the batch-8 and batch-64 protocols.
        from torch.utils.data import DataLoader
        loader = None
        if train_ds is not None:
            fitness_bs = int(cfg.get("search_fitness_batch_size", 8))
            loader = DataLoader(train_ds, batch_size=fitness_bs,
                                collate_fn=collator, shuffle=False)
        heufouft_set_ctx(train_loader=loader, device=device)
        if cfg.get("search_parallel_cards"):
            mh["search_parallel_cards"] = cfg["search_parallel_cards"]

    if method not in BASELINE_REGISTRY:
        raise KeyError(f"unknown method: {method}")
    return BASELINE_REGISTRY[method](model, mh)


# ---------------------- step 4: train + eval ----------------------

def _log_fourier_diagnostics(model, stage: str, max_layers: int = 4) -> None:
    """Print the magnitude of the FourierFT parameters/ΔW to confirm that the frequency adapter actually updates and enters the forward pass."""
    try:
        rows = []
        total_spec_sq = 0.0
        total_delta_sq = 0.0
        n_layers = 0
        n_spectrum_params = 0
        module_type_counts = {}
        for name, mod in model.named_modules():
            if not hasattr(mod, "fourierft_spectrum") or not hasattr(mod, "get_delta_weight"):
                continue
            for adapter_name, spec in mod.fourierft_spectrum.items():
                n_layers += 1
                n_spectrum_params += int(spec.numel())
                suffix = ".".join(name.split(".")[-2:]) if "." in name else name
                module_type_counts[suffix] = module_type_counts.get(suffix, 0) + 1
                spec_f = spec.detach().float()
                total_spec_sq += float(spec_f.norm().item() ** 2)
                try:
                    delta = mod.get_delta_weight(adapter_name).detach().float().cpu()
                    delta_norm = float(delta.norm().item())
                    delta_absmax = float(delta.abs().max().item())
                    total_delta_sq += delta_norm ** 2
                except Exception as e:
                    delta_norm = -1.0
                    delta_absmax = -1.0
                    if len(rows) < max_layers:
                        rows.append(f"{name}:{adapter_name} delta_error={e}")
                        continue
                if len(rows) < max_layers:
                    rows.append(
                        f"{name}:{adapter_name} spec_dtype={spec.dtype} spec_numel={spec.numel()} "
                        f"spec_norm={spec_f.norm().item():.6g} spec_absmax={spec_f.abs().max().item():.6g} "
                        f"delta_norm={delta_norm:.6g} delta_absmax={delta_absmax:.6g} "
                        f"scale={getattr(mod, 'fourierft_scaling', {}).get(adapter_name, 'NA')}"
                    )
        if n_layers:
            counts = ",".join(f"{k}:{v}" for k, v in sorted(module_type_counts.items()))
            print(
                f"  [fourier_diag:{stage}] layers={n_layers} spectrum_params={n_spectrum_params} "
                f"types={{{counts}}} total_spec_norm={total_spec_sq ** 0.5:.6g} "
                f"total_delta_norm={total_delta_sq ** 0.5:.6g}"
            )
            for row in rows:
                print(f"  [fourier_diag:{stage}] {row}")
    except Exception as e:
        print(f"  [fourier_diag:{stage}] failed: {e}")


def _train_and_eval(model, tokenizer, *,
                    train_ds, eval_ds, raw_eval_ds, collator, info, cfg, run_dir, seed):
    """HF Trainer training + eval_runner evaluation. Returns a metrics dict."""
    import torch
    from utils_device import peak_memory_gb, empty_cache

    training_cfg = cfg.get("training", {})
    epochs = float(training_cfg.get("epochs", 3))
    lr = float(training_cfg.get("lr", 2e-4))
    # The FourierFT/LoRA papers use a separate lr for lm_head/score (typically lr_head=1e-3~1e-4).
    # The two-lr groups are enabled only when cfg.training.head_lr is set explicitly; by default all parameters share one lr.
    head_lr_raw = training_cfg.get("head_lr", None)
    head_lr = float(head_lr_raw) if head_lr_raw not in (None, "null", "") else None
    bs = int(cfg.get("batch_size", 4))
    grad_accum = int(cfg.get("grad_accum_steps", 1))
    warmup = int(training_cfg.get("warmup_steps", cfg.get("warmup_steps", 100)))
    label_smoothing = float(training_cfg.get("label_smoothing", cfg.get("label_smoothing", 0.0)))
    effective_batch = bs * grad_accum
    print(
        f"  [train_cfg] lr={lr:g}  epochs={epochs:g}  batch_size={bs}  "
        f"grad_accum={grad_accum}  effective_batch={effective_batch}  "
        f"warmup_steps={warmup}  label_smoothing={label_smoothing:g}"
        + (f"  head_lr={head_lr:g}" if head_lr is not None else "")
    )
    method_name = str(cfg.get("method", ""))
    is_fourier_like = ("fourier" in method_name) or method_name.startswith("heufouft_")
    if is_fourier_like and effective_batch < 128 and lr > 1e-2:
        print(
            "  [train_cfg/WARN] FourierFT paper lr=2e-2 assumes effective batch≈128; "
            f"current effective_batch={effective_batch} and lr={lr:g} > 1e-2. "
            "Consider lowering lr or accumulating gradients to enlarge effective batch."
        )

    # Avoid the CUDA-only fp16 path on NPU: prefer bf16 (supported on Ascend 910B).
    # Some torch_npu / Accelerate combinations wrongly create an NPU GradScaler even in FP32
    # and pass grad_scaler to torch.optim.Adam.step(), which does not accept it.
    # This switch disables both TrainingArguments AMP and environment-level mixed precision in Accelerate.
    import os
    npu_disable_amp = bool(cfg.get("npu_disable_amp", False))
    use_bf16 = bool(cfg.get("bf16", False))
    use_fp16 = bool(cfg.get("fp16", True)) and not use_bf16
    model_device_type = next(model.parameters()).device.type
    if model_device_type == "npu" and npu_disable_amp:
        use_bf16 = False
        use_fp16 = False
        os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
        print(
            "  [train_cfg] npu_disable_amp=True: forcing FP32 and "
            "ACCELERATE_MIXED_PRECISION=no to bypass NPU GradScaler"
        )

    # Accelerate is initialized indirectly when the Trainer imports it; it must be imported after the NPU AMP configuration above.
    from transformers import TrainingArguments, Trainer

    # ------ save_strategy guard: yaml 1.1 parses 'no' as False ------
    _ss = cfg.get("save_strategy", "no")
    if isinstance(_ss, bool):
        _ss = "no" if _ss is False else "epoch"
    if _ss not in {"no", "steps", "epoch"}:
        _ss = "no"

    # fp16 also works on NPU; let the Trainer use the device context automatically
    # max_steps precedence: cfg.training.max_steps > cfg.max_steps > -1 (unlimited)
    # Used to truncate large NLU datasets (mnli/qnli/sst2) to a fixed number of steps as in the papers (e.g. 1000/500)
    _max_steps = training_cfg.get("max_steps", cfg.get("max_steps", None))
    max_steps = int(_max_steps) if _max_steps not in (None, "null", "") else -1

    # Upper bound on the number of checkpoints: keep only 1 by default, to save disk space
    _save_total_limit = int(cfg.get("save_total_limit", 1))

    targs_kwargs = dict(
        output_dir=str(run_dir / "ckpt"),
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        max_steps=max_steps,  # -1 means use epochs; when >0, epochs is ignored
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=warmup,
        weight_decay=training_cfg.get("weight_decay", 0.01),
        logging_dir=str(run_dir / "logs"),
        logging_steps=50,
        save_strategy=_ss,
        save_total_limit=_save_total_limit,  # Avoid filling the disk
        report_to="none",
        seed=seed,
        dataloader_num_workers=int(cfg.get("dataloader_num_workers", 0)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        max_grad_norm=float(training_cfg.get("max_grad_norm", 1.0)),
        label_smoothing_factor=label_smoothing,
        bf16=use_bf16,
        fp16=use_fp16,
        # The forward signature of the FourierFTModel / HeuFouFT wrapper does not forward input_ids/labels,
        # so the "remove unused columns" step of the HF Trainer would wrongly decide that it is empty. Disable it; the collator
        # already handles input_ids/attention_mask/labels correctly. LoRA/DoRA are not affected.
        remove_unused_columns=False,
    )
    # Compatible with old and new transformers versions (including the large parameter cleanup in 5.x):
    # 1) rename: evaluation_strategy -> eval_strategy (renamed in 4.41+)
    # 2) drop: automatically remove keys that the current TrainingArguments.__init__ does not accept
    # (e.g. transformers 5.x removed overwrite_output_dir)
    import inspect
    from transformers import TrainingArguments as _TA
    _ta_params = set(inspect.signature(_TA.__init__).parameters.keys())
    # Rename old -> new
    _RENAME = {"evaluation_strategy": "eval_strategy"}
    for old, new in _RENAME.items():
        if old in targs_kwargs and old not in _ta_params and new in _ta_params:
            targs_kwargs[new] = targs_kwargs.pop(old)
    # Add eval_strategy="no" (as before: no evaluation during training, neither for smoke nor full runs)
    if "eval_strategy" in _ta_params:
        targs_kwargs.setdefault("eval_strategy", "no")
    elif "evaluation_strategy" in _ta_params:
        targs_kwargs.setdefault("evaluation_strategy", "no")
    # Drop keys that the current version does not recognize (prevents TypeError)
    _dropped = [k for k in list(targs_kwargs.keys()) if k not in _ta_params]
    for k in _dropped:
        targs_kwargs.pop(k, None)
    if _dropped:
        print(f"  [train_cfg] dropped TrainingArguments keys not in transformers v"
              f"{__import__('transformers').__version__}: {_dropped}", flush=True)
    targs = TrainingArguments(**targs_kwargs)

    class _CausalLMShiftLabelSmoothingTrainer(Trainer):
        """Force shift_labels=True of the causal LM for custom PEFT wrappers."""

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if self.label_smoother is not None and "labels" in inputs:
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                loss = self.label_smoother(outputs, labels, shift_labels=True)
                return (loss, outputs) if return_outputs else loss
            try:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            except TypeError:
                return super().compute_loss(model, inputs, return_outputs=return_outputs)

    trainer_cls = Trainer
    if info["kind"] == "nlg" and label_smoothing > 0:
        trainer_cls = _CausalLMShiftLabelSmoothingTrainer
        print("  [train_cfg] causal_lm_label_smoothing_shift_labels=True")

    # ---- Two learning rates ----
    # Enabled only when cfg.training.head_lr is set explicitly; otherwise the optimizer is built automatically by the HF Trainer
    custom_optimizers = (None, None)
    if head_lr is not None:
        wd_val = float(training_cfg.get("weight_decay", 0.01))
        head_keywords = ("lm_head", "score", "classifier", "qa_outputs")
        head_params, other_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in n for k in head_keywords):
                head_params.append(p)
            else:
                other_params.append(p)
        n_head = sum(p.numel() for p in head_params)
        n_other = sum(p.numel() for p in other_params)
        print(f"  [optim] head_lr={head_lr:g} ({n_head} params)  body_lr={lr:g} ({n_other} params)")
        if n_head == 0:
            print("  [optim/WARN] no head params matched (lm_head/score/classifier/qa_outputs); "
                  "head_lr setting is a no-op for this run")
        param_groups = []
        if other_params:
            param_groups.append({"params": other_params, "lr": lr, "weight_decay": wd_val})
        if head_params:
            param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": wd_val})
        # AdamW with HF defaults: betas=(0.9, 0.999), eps=1e-8 (the TrainingArguments defaults)
        custom_optimizer = torch.optim.AdamW(
            param_groups,
            betas=(float(training_cfg.get("adam_beta1", 0.9)),
                   float(training_cfg.get("adam_beta2", 0.999))),
            eps=float(training_cfg.get("adam_epsilon", 1e-8)),
        )
        # Let HF create the scheduler: pass (optim, None) to the Trainer, which calls
        # create_scheduler(num_training_steps, optimizer=optim) inside train() and builds it from targs.lr_scheduler_type
        # (default "linear") + warmup_steps, which matches the "Linear" schedule of the papers.
        custom_optimizers = (custom_optimizer, None)

    # Compatible with transformers 4.46+/5.x: the Trainer renamed tokenizer to processing_class
    import inspect as _ins
    _trainer_params = set(_ins.signature(trainer_cls.__init__).parameters.keys())
    _trainer_kwargs = dict(
        model=model, args=targs,
        train_dataset=train_ds, eval_dataset=eval_ds if info["kind"] == "nlu" else None,
        data_collator=collator,
        optimizers=custom_optimizers,
    )
    if "tokenizer" in _trainer_params:
        _trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in _trainer_params:
        _trainer_kwargs["processing_class"] = tokenizer
        print(f"  [train_cfg] Trainer using processing_class= (renamed from tokenizer in transformers 4.46+)", flush=True)
    else:
        # Extreme case: neither present; fall back to passing nothing, and HF infers it from the model
        print(f"  [train_cfg] WARN: Trainer accepts neither 'tokenizer' nor 'processing_class'; passing without it", flush=True)
    trainer = trainer_cls(**_trainer_kwargs)

    adapter_path = cfg.get("load_adapter_path")
    if adapter_path:
        adapter_path = Path(adapter_path)
        payload = torch.load(adapter_path, map_location="cpu")
        adapter_state = payload.get("adapter_state_dict", payload)
        incompatible = model.load_state_dict(adapter_state, strict=False)
        expected_spectra = [name for name in adapter_state if "fourierft_spectrum" in name]
        missing_spectra = [name for name in expected_spectra if name in incompatible.missing_keys]
        if missing_spectra:
            raise RuntimeError(
                f"adapter loading failed: {len(missing_spectra)} Fourier spectrum parameters are missing; "
                f"examples: {missing_spectra[:3]}"
            )
        saved_indices = payload.get("indices_by_module", {}) if isinstance(payload, dict) else {}
        restored_indices = 0
        for module_name, per_adapter in saved_indices.items():
            module = dict(model.named_modules()).get(module_name)
            if module is None or not hasattr(module, "indices"):
                raise RuntimeError(f"a Fourier layer of the adapter does not exist in the current model: {module_name}")
            for adapter_name, indices in per_adapter.items():
                module.indices[adapter_name] = indices.long().cpu().clone()
                restored_indices += 1
        print(
            f"  [adapter] loaded {len(adapter_state)} Fourier tensors and {restored_indices} index sets "
            f"from {adapter_path}; missing={len(incompatible.missing_keys)} "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )

    # Complexity accounting: record the train_phase wall-clock separately from the
    # throughput reported by the HF Trainer (train_samples_per_second), for the accelerator-hours/throughput tables.
    _train_phase_min = 0.0
    _throughput_samples_per_sec = None
    eval_only = bool(cfg.get("eval_only", False))
    _log_fourier_diagnostics(model, "before_train" if not eval_only else "before_eval_only")
    if eval_only:
        print("  [train] eval_only=True: skipping Trainer.train()")
    else:
        print(f"  [train] starting Trainer.train()  steps≈{int(epochs * len(train_ds) / bs / grad_accum)}"
              + (f"  (max_steps cap={max_steps})" if max_steps > 0 else ""))
        _t_train_start = time.time()
        trainer.train()
        _t_train_end = time.time()
        _log_fourier_diagnostics(model, "after_train")
        _train_phase_min = (_t_train_end - _t_train_start) / 60.0
        print(f"  [time] train_phase = {_train_phase_min:.2f} min")
        try:
            for _rec in reversed(trainer.state.log_history):
                if "train_samples_per_second" in _rec:
                    _throughput_samples_per_sec = float(_rec["train_samples_per_second"])
                    break
        except Exception as e:
            print(f"  [time] WARN: failed to extract throughput from log_history: {e}")

        try:
            import json
            log_history = trainer.state.log_history
            (run_dir / "log_history.json").write_text(json.dumps(log_history, indent=2))
        except Exception as e:
            print(f"  [train] log_history save failed: {e}")

    save_adapter_path = cfg.get("save_adapter_path")
    if save_adapter_path and not eval_only:
        save_adapter_path = Path(save_adapter_path)
        if not save_adapter_path.is_absolute():
            save_adapter_path = run_dir / save_adapter_path
        # Different methods use different parameter-name prefixes for their adapters (Fourier family: fourierft_; peft LoRA/DoRA/AdaLoRA
        # family: lora_; VeRA: vera_lambda_/vera_A/vera_B). The earlier hard-coded check for fourierft_spectrum only
        # made every non-Fourier baseline such as LoRA/DoRA raise "no Fourier adapter found" and
        # crash before evaluation (training had completed, but metrics.json was never written, wasting a full run).
        # Now the adapter families present are detected automatically by parameter-name prefix, and only the one that exists is saved;
        # the adapter is considered empty (and an error raised) only when no known family matches.
        # v4.0: added the parameter prefixes of the two frequency-domain methods LoCA / WaveFT.
        # * The `spectrum` / `spectrum_indices` of LoCA must be listed explicitly: its location parameters are frozen
        # at the end of training (alternating-optimization schedule), so a requires_grad condition alone would skip them,
        # and an eval-only reload would get random locations and fail to reproduce the training result.
        # * WaveFT goes through production peft, with the parameter-name prefix `waveft_`.
        _ADAPTER_PREFIXES = (
            "fourierft_", "lora_", "dora_", "vera_lambda_", "vera_A", "vera_B",
            "waveft_", "spectrum", "spectrum_indices",
        )
        # Fix: after unfreezing, the NLU classification head (score/classifier/qa_outputs) also consists of trainable parameters,
        # but its parameter names match none of _ADAPTER_PREFIXES; if it is not saved as well, an eval-only reload gets a random head
        # and cannot reproduce the training result. Parameters are collected under the double condition "known adapter prefix OR currently requires_grad=True"
        # (only parameters that are actually trainable now, rather than blind keyword matching, to avoid collecting frozen large tensors such as lm_head).
        _trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        adapter_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
            if any(p in name for p in _ADAPTER_PREFIXES) or name in _trainable_names
        }
        indices_by_module = {
            module_name: {
                adapter_name: indices.detach().cpu().long().clone()
                for adapter_name, indices in module.indices.items()
            }
            for module_name, module in model.named_modules()
            if hasattr(module, "indices") and hasattr(module, "fourierft_spectrum")
        }
        if not adapter_state:
            raise RuntimeError(
                f"no known adapter parameters found (probed prefixes={_ADAPTER_PREFIXES}), "
                f"refusing to save an empty adapter checkpoint; method={cfg.get('method')}"
            )
        matched_families = sorted({p for p in _ADAPTER_PREFIXES if any(p in n for n in adapter_state)})
        torch.save(
            {
                "adapter_state_dict": adapter_state,
                "indices_by_module": indices_by_module,
                "metadata": {
                    "method": cfg.get("method"),
                    "adapter_families": matched_families,
                    "n_frequency": cfg.get("method_hyperparams", {}).get("n_frequency"),
                    "target_modules": cfg.get("method_hyperparams", {}).get("target_modules"),
                },
            },
            save_adapter_path,
        )
        print(f"  [adapter] saved {len(adapter_state)} tensors (families={matched_families}) to {save_adapter_path}")

    # Complexity accounting: disk usage of the adapter checkpoint,
    # measured directly as the file size in bytes, which is closer to the "deployable adapter size"
    # reported in the paper than summing tensor.numel()*itemsize (it includes the real overhead of metadata such as indices_by_module).
    _adapter_size_mb = None
    if save_adapter_path and Path(save_adapter_path).exists():
        _adapter_size_mb = round(Path(save_adapter_path).stat().st_size / 1e6, 4)

    # ----------------------------------------------------------------------
    # Fix for the eval OOM of FourierFT at the Llama scale.
    # fourier_ft/layer.py v3.6 caches the dense delta_weight of every layer in
    # device memory in eval mode (self._delta_cache). For GPT-2, 96×4MB=384MB is harmless, but for Llama-3-8B the
    # 224 large matrices (q/o 4096×4096=64MB; gate/up/down 14336×4096=224MB) add up to
    # ~26.6GB, which together with the 32GB FP32 model always exceeds a 60GB card (the first Llama Fisher/Vanilla
    # grid runs and the first eval-only re-scores crashed for this reason).
    # Fix: merge delta into the base weights in place before evaluation (W += delta, lossless in FP32),
    # so that the forward pass takes the pure base path (merged branch); this removes the resident cache and is also the fastest inference path.
    # The merge only changes the weights in the memory of this process: the adapter was saved earlier, and everything is restored when the process exits.
    # ----------------------------------------------------------------------
    _merged_layers = 0
    for _module in model.modules():
        if (hasattr(_module, "fourierft_spectrum")
                and hasattr(_module, "merge")
                and not getattr(_module, "merged", False)):
            try:
                _module.merge()
                _merged_layers += 1
            except Exception as _merge_err:
                print(f"  [pre-eval merge] WARN: merge failed on {type(_module).__name__}: {_merge_err}")
    if _merged_layers:
        print(f"  [pre-eval merge] merged {_merged_layers} Fourier layers into base weights "
              f"(in-place, process-local; delta cache cleared)")
        empty_cache()
    # Explicit merge switch for the peft family (LoRA/DoRA/WaveFT),
    # for the merged-inference benchmark only. By default no merge is done (to keep the timing
    # comparable with the existing unmerged dynamic path). After the merge the forward pass takes the pure base path, and BLEU should be mathematically equivalent to the unmerged path
    # (a free correctness check of the merge).
    if cfg.get("merge_before_eval"):
        _peft_merged = 0
        for _module in model.modules():
            # Generic peft tuner layers: they wrap a base_layer and provide merge().
            # Covers the whole lora_/dora_/waveft_ family (fix: the former lora_A detection
            # missed the WaveFT tuner, so that its merged benchmark actually ran the unmerged path)
            _is_peft_adapter = (
                hasattr(_module, "merge")
                and hasattr(_module, "base_layer")
                and not getattr(_module, "merged", False)
                and not hasattr(_module, "fourierft_spectrum")
            )
            if _is_peft_adapter:
                try:
                    _module.merge()
                    _peft_merged += 1
                except Exception as _merge_err:
                    print(f"  [peft merge] WARN: merge failed on {type(_module).__name__}: {_merge_err}")
        if _peft_merged:
            print(f"  [peft merge] merged {_peft_merged} peft layers (LoRA/DoRA/WaveFT) into base weights")
            empty_cache()
        else:
            print("  [peft merge] WARN: no mergeable peft layer found (was the adapter loaded correctly?)")

    # Evaluation
    print(f"  [eval] kind={info['kind']}  running...")
    _t_eval_start = time.time()
    from eval_runner import evaluate_model
    metrics = evaluate_model(
        model, tokenizer, info,
        raw_eval_ds=raw_eval_ds, eval_ds=eval_ds,
        max_new_tokens=int(cfg.get("max_new_tokens", 48)),
        batch_size=int(cfg.get("eval_batch_size", bs)),
        device=next(model.parameters()).device,
        max_eval_samples=cfg.get("max_eval_samples"),
        num_beams=int(cfg.get("num_beams", 1)),
        length_penalty=float(cfg.get("length_penalty", 1.0)),
        no_repeat_ngram_size=int(cfg.get("no_repeat_ngram_size", 3)),
        run_dir=run_dir,
    )
    _t_eval_end = time.time()
    _eval_phase_min = (_t_eval_end - _t_eval_start) / 60.0
    print(f"  [time] eval_phase = {_eval_phase_min:.2f} min")

    # Memory
    metrics["peak_mem_gb"] = round(peak_memory_gb(), 3)
    # Complexity-accounting fields, written to metrics.json together with the metrics,
    # and aggregated into the paper tables by scripts/aggregate_complexity_breakdown.py.
    metrics["train_phase_min"] = round(_train_phase_min, 3)
    metrics["eval_phase_min"] = round(_eval_phase_min, 3)
    metrics["throughput_train_samples_per_sec"] = (
        round(_throughput_samples_per_sec, 3) if _throughput_samples_per_sec is not None else None
    )
    metrics["adapter_size_mb"] = _adapter_size_mb
    empty_cache()
    return metrics


# ---------------------- main ----------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results_root", default="results")
    p.add_argument("--dry_run", action="store_true")
    # Overrides for scheduling smoke tests / quick validation (the yaml is not modified)
    p.add_argument("--max_steps", type=int, default=None,
                   help="Override cfg.training.max_steps (scheduling smoke tests only)")
    p.add_argument("--max_eval_samples", type=int, default=None,
                   help="Override cfg.max_eval_samples (scheduling smoke tests only)")
    # Learning-rate override. Used for the LR grid search with an equal tuning budget per method
    # (every method gets the same 3-point grid, and the range is stated in the paper); it avoids generating a near-duplicate yaml for every
    # lr value, which would bloat the config directory.
    p.add_argument("--lr", type=float, default=None,
                   help="Override cfg.training.lr (LR grid search only; the yaml is not modified)")
    p.add_argument("--run_tag", type=str, default="",
                   help="Optional suffix tag appended to run_id, to separate smoke and full runs")
    p.add_argument("--external_indices_path", type=str, default=None,
                   help="Skip the frequency search and run the full training with the given candidate frequency dictionary")
    p.add_argument("--search_seed", type=int, default=None,
                   help="Override method_hyperparams.random_loc_seed to control the search randomness independently")
    p.add_argument("--save_adapter", action="store_true",
                   help="Save the Fourier adapter and the frequency indices as final_adapter.pt after training")
    p.add_argument("--load_adapter_path", type=str, default=None,
                   help="Load a previously saved Fourier adapter checkpoint")
    p.add_argument("--eval_only", action="store_true",
                   help="Skip training and only evaluate the loaded Fourier adapter")
    p.add_argument("--num_beams", type=int, default=None,
                   help="Override the number of beams for NLG generation")
    p.add_argument("--no_repeat_ngram_size", type=int, default=None,
                   help="Override the no-repeat n-gram constraint for NLG generation; 0 disables it")
    p.add_argument("--npu_disable_amp", action="store_true",
                   help="Force FP32 and disable Accelerate mixed precision, to work around the NPU GradScaler compatibility issue")
    p.add_argument("--merge_before_eval", action="store_true",
                   help="Merge the peft-family adapters (lora_/dora_/waveft_) into the base weights before evaluation; "
                        "for the merged-inference benchmark only; the FourierFT family is merged by default (OOM fix)")
    p.add_argument("--search_parallel_cards", type=str, default=None,
                   help="Comma-separated list of NPU card indices, e.g. '4,5,6,7'; "
                        "when set, Gaussian-ES candidate evaluation is distributed over these cards in parallel, "
                        "which greatly shortens the search wall-clock time. Do not include the card of the main process.")
    args = p.parse_args()

    cfg = load_yaml_with_inherit(args.config)

    # Apply the CLI overrides (the original yaml is not modified; they only affect the in-memory cfg of this run)
    if args.max_steps is not None:
        cfg.setdefault("training", {})
        cfg["training"]["max_steps"] = args.max_steps
        print(f"[override] max_steps = {args.max_steps}")
    if args.max_eval_samples is not None:
        cfg["max_eval_samples"] = args.max_eval_samples
        print(f"[override] max_eval_samples = {args.max_eval_samples}")
    if args.lr is not None:
        cfg.setdefault("training", {})
        cfg["training"]["lr"] = args.lr
        print(f"[override] lr = {args.lr}")
    if args.external_indices_path is not None:
        cfg.setdefault("method_hyperparams", {})
        cfg["method_hyperparams"]["external_indices_path"] = args.external_indices_path
        cfg["method_hyperparams"]["use_real_search"] = False
        print(f"[override] external_indices_path = {args.external_indices_path}")
    if args.search_seed is not None:
        cfg.setdefault("method_hyperparams", {})
        cfg["method_hyperparams"]["random_loc_seed"] = args.search_seed
        print(f"[override] search_seed = {args.search_seed}")
    if args.save_adapter:
        cfg["save_adapter_path"] = "final_adapter.pt"
        print("[override] save_adapter_path = final_adapter.pt")
    if args.load_adapter_path is not None:
        cfg["load_adapter_path"] = args.load_adapter_path
        # The adapter checkpoint restores the full spectrum and indices; there is no need to repeat the expensive search/Fisher step.
        cfg.setdefault("method_hyperparams", {})
        cfg["method_hyperparams"]["use_real_search"] = False
        cfg["method_hyperparams"]["use_fisher_prior"] = False
        print(f"[override] load_adapter_path = {args.load_adapter_path} (search/fisher disabled)")
    if args.eval_only:
        if not cfg.get("load_adapter_path"):
            p.error("--eval_only must be used together with --load_adapter_path")
        cfg["eval_only"] = True
        print("[override] eval_only = true")
    if args.num_beams is not None:
        if args.num_beams < 1:
            p.error("--num_beams must be >= 1")
        cfg["num_beams"] = args.num_beams
        print(f"[override] num_beams = {args.num_beams}")
    if args.no_repeat_ngram_size is not None:
        if args.no_repeat_ngram_size < 0:
            p.error("--no_repeat_ngram_size must be >= 0")
        cfg["no_repeat_ngram_size"] = args.no_repeat_ngram_size
        print(f"[override] no_repeat_ngram_size = {args.no_repeat_ngram_size}")
    if args.merge_before_eval:
        cfg["merge_before_eval"] = True
        print("[override] merge_before_eval = true (peft-family merged-inference benchmark)")
    if args.npu_disable_amp:
        cfg["npu_disable_amp"] = True
        cfg["bf16"] = False
        cfg["fp16"] = False
        print("[override] npu_disable_amp = true (bf16/fp16 disabled)")
    if args.search_parallel_cards is not None:
        cards = [c.strip() for c in args.search_parallel_cards.split(",") if c.strip()]
        if not cards or not all(c.isdigit() for c in cards):
            p.error("--search_parallel_cards must be a comma-separated list of non-negative integers, e.g. '4,5,6,7'")
        cfg["search_parallel_cards"] = [int(c) for c in cards]
        print(f"[override] search_parallel_cards = {cfg['search_parallel_cards']}")

    # Must be configured before transformers/Trainer/Accelerate are first imported, because they cache the mixed-precision state.
    # Do not defer this setting to _train_and_eval, otherwise an already created Accelerator may still hold an NPU GradScaler.
    if bool(cfg.get("npu_disable_amp", False)):
        os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
        os.environ["ACCELERATE_USE_CPU"] = "false"
        print("[override] npu_disable_amp=True -> ACCELERATE_MIXED_PRECISION=no")
    # Save the training/generation settings that actually take effect, so that when the base config and a training sub-field share a name,
    # config_snapshot.json does not show only the top-level default while the real Trainer arguments differ.
    training_cfg = cfg.get("training", {})
    cfg["resolved_runtime"] = {
        "train_batch_size": int(cfg.get("batch_size", 8)),
        "grad_accum_steps": int(cfg.get("grad_accum_steps", 1)),
        "warmup_steps": int(training_cfg.get("warmup_steps", cfg.get("warmup_steps", 100))),
        "epochs": float(training_cfg.get("epochs", cfg.get("epochs", 1))),
        "learning_rate": float(training_cfg.get("lr", cfg.get("lr", 5e-5))),
        "num_beams": int(cfg.get("num_beams", 1)),
        "no_repeat_ngram_size": int(cfg.get("no_repeat_ngram_size", 3)),
        "max_new_tokens": int(cfg.get("max_new_tokens", 48)),
    }
    run_id = generate_run_id(cfg, args.seed)
    if args.run_tag:
        # Insert the tag at the end of run_id, so that smoke and full rounds are distinguished and the resume logic does not skip runs by mistake
        run_id = f"{run_id}__{args.run_tag}"
    run_dir = make_run_dir(args.results_root, run_id)
    save_config_snapshot(run_dir, cfg, [args.seed])

    # ---- Take over stdout/stderr and tee them to run_dir/train.log ----
    # So that even if the connection drops or the terminal closes, the complete training log (including exception tracebacks) is kept on disk
    _log_path = run_dir / "train.log"
    _log_fp = open(_log_path, "a", buffering=1, encoding="utf-8")  # line-buffered

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, s):
            for st in self.streams:
                try:
                    st.write(s)
                except Exception:
                    pass
        def flush(self):
            for st in self.streams:
                try:
                    st.flush()
                except Exception:
                    pass
        def isatty(self):
            return False

    sys.stdout = _Tee(sys.__stdout__, _log_fp)
    sys.stderr = _Tee(sys.__stderr__, _log_fp)

    print(f"[run] run_id={run_id}")
    print(f"[run] run_dir={run_dir}")
    print(f"[run] log_file={_log_path}")
    print(f"[run] cfg.method={cfg['method']}, model={cfg['model']['name']}, task={cfg['task']['name']}")
    # Print the HF environment (the first thing to check when a model/dataset cannot be found)
    print(f"[env] PYTHON_EXEC={sys.executable}")
    print(f"[env] HF_HOME={os.environ.get('HF_HOME')}")
    print(f"[env] HF_DATASETS_CACHE={os.environ.get('HF_DATASETS_CACHE')}")
    print(f"[env] TRANSFORMERS_CACHE={os.environ.get('TRANSFORMERS_CACHE')}")
    print(f"[env] HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}  HF_DATASETS_OFFLINE={os.environ.get('HF_DATASETS_OFFLINE')}")
    print(f"[env] ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}")

    # Disk safety check: refuse to start when less than 10GB is free
    try:
        import shutil
        _du = shutil.disk_usage(str(run_dir))
        _free_gb = _du.free / (1024**3)
        print(f"[disk] free={_free_gb:.1f} GB  total={_du.total/(1024**3):.0f} GB  used={100*_du.used/_du.total:.1f}%")
        if _free_gb < 10:
            print(f"[disk] FATAL: free space {_free_gb:.1f} GB < 10 GB threshold, refuse to start.")
            sys.exit(2)
    except Exception as _e:
        print(f"[disk] check skipped: {_e}")

    if args.dry_run:
        print("[run] dry-run finished (only the config snapshot was written)")
        return

    # ----------------------------------------------------------------------
    # Global seed: every RNG source must be covered, otherwise the LoRA initialization on NPU
    # uses the device-side RNG (not controlled by torch.manual_seed), so that the trainable
    # weights differ between runs and, in bf16, occasionally start at a point with exploding gradients
    # ----------------------------------------------------------------------
    import random as _r
    import numpy as _np
    import torch as _t
    _r.seed(args.seed)
    _np.random.seed(args.seed)
    _t.manual_seed(args.seed)
    # CUDA / NPU device-side RNG (important!)
    if _t.cuda.is_available():
        _t.cuda.manual_seed_all(args.seed)
    try:
        import torch_npu  # noqa: F401
        _t.npu.manual_seed_all(args.seed)  # Ascend NPU device RNG
        print(f"  [seed] torch_npu.npu.manual_seed_all({args.seed})  ✓")
    except Exception as _e:
        print(f"  [seed] torch_npu seed skip: {_e}")
    # transformers.set_seed also sets random/numpy/torch/cuda internally (set them once more to be safe)
    try:
        from transformers import set_seed as _hf_set_seed
        _hf_set_seed(args.seed)
    except Exception:
        pass
    # deterministic (lightweight; cudnn benchmark stays off to avoid unnecessary warnings on NPU)
    try:
        _t.use_deterministic_algorithms(False)  # Many ops have no deterministic implementation on NPU; set to False but keep the seed control
    except Exception:
        pass
    # PYTHONHASHSEED affects the hash of dataloader workers, and hence the shuffle
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    print(f"  [seed] all RNG seeded with {args.seed}")

    t0 = time.time()

    # 1. model + tokenizer
    model, tokenizer, device = _load_base_model_and_tokenizer(
        cfg, num_labels=cfg["task"].get("num_labels"),
    )

    # 2. dataset
    train_ds, eval_ds, test_ds, raw_eval_ds, collator, info = _load_dataset(cfg, tokenizer)
    print(f"  [data] train={len(train_ds)}  eval={len(eval_ds)}  test={len(test_ds)}")

    # 3. method
    # Complexity accounting: time the "probe/adapter-construction stage" (Fisher heatmap backward,
    # heuristic search, peft adapter injection, etc.) separately from the train_phase/eval_phase. Previously only
    # train_phase/eval_phase were printed and the method_apply stage was never timed on its own, so the true cost shares of
    # "search-free Fisher (minutes)" vs "fresh GES search (hours)" vs "LoRA/DoRA injection (seconds)"
    # could not be told apart, and the complexity/efficiency discussion in the paper lacked this measurement.
    _t_method_start = time.time()
    model, meta = _apply_method(
        model, cfg, train_ds=train_ds, collator=collator, device=device, run_dir=run_dir,
    )
    _t_method_end = time.time()
    _method_apply_min = (_t_method_end - _t_method_start) / 60.0
    print(f"  [time] method_apply_phase = {_method_apply_min:.3f} min")
    print(f"  [method] kind={meta.get('kind')}  trainable={meta.get('trainable_params')}")

    # Fix: regardless of whether the underlying method (the in-repo BaseTuner of the FourierFT family or pip peft's LoRA/DoRA/
    # AdaLoRA/VeRA) handles the interaction between modules_to_save and requires_grad correctly internally
    # (it was verified that _mark_only_adapters_as_trainable in fourier_ft/model.py of this repository
    # overwrites everything with False after ModulesToSaveWrapper.update() has set requires_grad=True,
    # so that the classification head stays frozen at its random initialization even when modules_to_save is configured), this is the centralized fallback:
    # in NLU settings (task_kind=nlu), unfreeze the classification-head parameters before training, without relying on any single baseline
    # getting its internal mechanism right.
    if cfg["task"]["kind"] == "nlu":
        _head_keywords = ("classifier", "score", "qa_outputs")
        # Fix: when the underlying baseline triggers peft's ModulesToSaveWrapper (the original
        # modules_to_save mechanism), there are two copies: a permanently frozen `original_module.*` (not used in the
        # forward pass; only the fallback weights for when the adapter is disabled) and a trainable copy that actually takes part in the forward pass.
        # Keyword matching hits both; if `original_module` is not excluded, the frozen copy, which never takes part in the forward pass and whose
        # gradient updates are wasted work, is unfrozen too and counted in trainable_params, inflating the parameter count
        # (about 2x in practice: the RoBERTa classification head has 592,898 parameters and was counted as 1,184,260).
        _n_head_fixed = 0
        for _n, _p in model.named_parameters():
            if "original_module" in _n:
                continue
            if any(k in _n for k in _head_keywords) and not _p.requires_grad:
                _p.requires_grad = True
                _n_head_fixed += 1
        _n_head_total = sum(
            p.numel() for n, p in model.named_parameters()
            if p.requires_grad and any(k in n for k in _head_keywords)
            and "original_module" not in n
        )
        print(f"  [nlu_head_fix] force-unfroze {_n_head_fixed} previously-frozen head tensors; "
              f"total trainable head params={_n_head_total} (keywords={_head_keywords}, "
              f"excluding inert ModulesToSaveWrapper.original_module copies)")
        if _n_head_total == 0:
            print("  [nlu_head_fix] WARN: no head params found trainable at all — "
                  "check that classifier/score module names matched")

    # 4. train + eval
    metrics = _train_and_eval(
        model, tokenizer,
        train_ds=train_ds, eval_ds=eval_ds, raw_eval_ds=raw_eval_ds,
        collator=collator, info=info, cfg=cfg, run_dir=run_dir, seed=args.seed,
    )

    elapsed_min = (time.time() - t0) / 60.0
    metrics_full = dict(metrics)
    # Fix: in NLU settings the head-unfreezing fallback happens after meta["trainable_params"] has been computed
    # (meta is computed early inside apply()), so using meta directly would miss the head parameters and under-report the trainable count
    # (vanilla_fourierft on SST-2/RTE used to report trainable_params as 24000,
    # whereas the true total including the classification head was 24000+1,184,260). The true number of parameters with
    # requires_grad is now recounted from the model, so that it matches the parameter-efficiency numbers cited in the paper.
    _true_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Some methods such as LoCA rewrite requires_grad during training (alternating optimization of the spectrum
    # and the location parameters), so the snapshot at the end of training misses the part that was trained (2/3 for LoCA).
    # Such methods declare trainable_params_authoritative=True in meta, and then meta is authoritative.
    if meta.get("trainable_params_authoritative"):
        _true_trainable = int(meta.get("trainable_params", _true_trainable))
        print(f"  [trainable_params] using method-authoritative count={_true_trainable} "
              f"(method toggles requires_grad during training; snapshot would undercount)")
    elif _true_trainable != meta.get("trainable_params"):
        print(f"  [trainable_params/FIX] meta reported {meta.get('trainable_params')}, "
              f"actual requires_grad params={_true_trainable} — using actual count")
    metrics_full.update({
        "trainable_params": int(_true_trainable),
        "time_min": round(elapsed_min, 2),
        # Complexity-accounting fields. method_apply_phase covers the "probe" cost (Fisher heatmap backward,
        # heuristic search, peft adapter injection, etc.) and complements train_phase_min/eval_phase_min
        # (already written to metrics inside _train_and_eval); the three plus the loading/data stage sum to about time_min.
        # accelerator_hours is computed from single-card wall-clock (every run in this repository is single-card, single-process), for the summary table in the paper;
        # it is deliberately not called GPU-hours (the runs are on NPUs).
        "method_apply_phase_min": round(_method_apply_min, 3),
        "accelerator_hours": round(elapsed_min / 60.0, 4),
    })
    save_metrics(run_dir, metrics_full)

    # master_table
    row = {
        "run_id": run_id,
        "model": cfg["model"]["family"],
        "task": cfg["task"]["name"],
        "method": cfg["method"],
        "seed": args.seed,
        **metrics_full,
    }
    append_master_table(args.results_root, row)
    print(f"[run] DONE in {elapsed_min:.1f} min  metrics={metrics}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        # At this point sys.stdout may already be taken over by the Tee, so the traceback is also written to train.log
        traceback.print_exc()
        raise
