#!/usr/bin/env python3
# ============================================================================
# File: scripts/generate_v3_configs.py
# Purpose: batch-generate the experiment configs (main-table unified evaluation and ablation controls).
# Purpose: batch-generate the experiment configs (main-table unified evaluation and ablation controls).
# The script generates all files at once; verify with ls after running it.
#
# Generated yaml matrix:
#
# A. HeuFouFT search: 3 tasks x 3 search_kinds = 9 yaml files (experiments/configs/_sota_v3/)
#    - lr=0.01, epochs=10, n_freq=2000, 4 modules, use_real_search=true
# - about 10h per run
#
# B. Main-table unified evaluation:
# B1. 7 core baselines x 3 tasks = 21 yaml files (experiments/configs/_unified_v3/)
#        - lora / dora / adalora / vera / full_ft / vanilla_fourierft / foura
# - all use epochs=5 + the unified evaluation pipeline
# B2. HeuFouFT simplified version, 3 search_kinds x 3 tasks = 9 yaml files (_unified_v3/)
# - n_freq=1000, c_attn as the single module, epochs=5, use_real_search=false
# - for a fair comparison with vanilla_fourierft (same 48K parameter budget)
# B3. Ablation controls random_uniform / gaussian_bandpass x 3 tasks = 6 yaml files
#
# In total 21 + 9 + 6 = 36 unified yaml files
#
# Usage:
#   cd <PROJECT_ROOT>
#   python3 scripts/generate_v3_configs.py
# ls experiments/configs/_sota_v3/ experiments/configs/_unified_v3/ | wc -l   # should be 9+36=45
# ============================================================================
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "experiments" / "configs"
SOTA_V3_DIR = CONFIGS / "_sota_v3"
UNIFIED_V3_DIR = CONFIGS / "_unified_v3"
SOTA_V3_DIR.mkdir(parents=True, exist_ok=True)
UNIFIED_V3_DIR.mkdir(parents=True, exist_ok=True)

GPT2_MED_PATH = "local_models/gpt2-medium"

TASK_INFO = {
    "webnlg": {"dataset": "web_nlg", "max_length": 192},
    "e2e":    {"dataset": "e2e_nlg", "max_length": 128},
    "dart":   {"dataset": "dart",    "max_length": 192},
}


# -----------------------------------------------------------------------------
# A. Generation of the search configs (3 tasks x 3 search_kinds = 9 files)
# -----------------------------------------------------------------------------
SOTA_V3_TEMPLATE = """_inherit: ../_base.yaml
run_id_template: "SOTA3_gpt2_medium_{task}_heufouft_{kind}_seed{{seed}}"
model:
  name: {model_path}
  family: gpt2
task:
  name: {task}
  kind: nlg
  dataset: {dataset}
  max_length: {max_length}
method: heufouft_{kind}
training:
  lr: 0.01
  epochs: 10
  weight_decay: 0.01
  label_smoothing: 0.1
  max_grad_norm: 1.0
  warmup_steps: 200
  target_modules: [c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj]
method_hyperparams:
  n_frequency: 2000
  scaling: 300.0
  init_weights: true
  random_loc_seed: 0
  target_modules: [c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj]
  search_kind: {kind}
  use_fisher_prior: true
  fisher_n_batches: 8
  use_real_search: true
  search_n_iter: 15
  search_pop_size: 8
  search_max_steps_fitness: 80
  search_fitness_train_size: 256
  search_fitness_val_size: 128
  search_fitness_lr: 0.002
"""

def gen_sota_v3():
    n = 0
    for task in ["webnlg", "e2e", "dart"]:
        info = TASK_INFO[task]
        for kind in ["pso", "ga_sa", "cs"]:
            content = SOTA_V3_TEMPLATE.format(
                task=task, kind=kind,
                model_path=GPT2_MED_PATH,
                dataset=info["dataset"],
                max_length=info["max_length"],
            )
            path = SOTA_V3_DIR / f"gpt2_medium_{task}_heufouft_{kind}_sota_v3.yaml"
            path.write_text(content)
            n += 1
            print(f"  [SOTA-v3] {path.name}")
    return n


# -----------------------------------------------------------------------------
# B. Generation of the main-table unified-evaluation configs
# -----------------------------------------------------------------------------

# B.1 LoRA / DoRA / AdaLoRA / VeRA / Full-FT
PEFT_TEMPLATE = """_inherit: ../_base.yaml
run_id_template: "U3_gpt2_medium_{task}_{method}_seed{{seed}}"
model:
  name: {model_path}
  family: gpt2
task:
  name: {task}
  kind: nlg
  dataset: {dataset}
  max_length: {max_length}
method: {method}
training:
  lr: {lr}
  epochs: 5
  weight_decay: 0.01
  label_smoothing: 0.1
  max_grad_norm: 1.0
  warmup_steps: 100
  target_modules: [c_attn]
{method_hyperparams_block}"""

def _hp_block(method):
    """Generate the method_hyperparams block."""
    if method == "lora":
        return ("method_hyperparams:\n"
                "  r: 8\n"
                "  lora_alpha: 16\n"
                "  lora_dropout: 0.1\n"
                "  bias: none\n"
                "  target_modules: [c_attn]\n"
                "  task_type: causal_lm\n")
    if method == "dora":
        return ("method_hyperparams:\n"
                "  r: 8\n"
                "  lora_alpha: 16\n"
                "  lora_dropout: 0.1\n"
                "  use_dora: true\n"
                "  target_modules: [c_attn]\n"
                "  task_type: causal_lm\n")
    if method == "adalora":
        return ("method_hyperparams:\n"
                "  init_r: 12\n"
                "  target_r: 8\n"
                "  lora_alpha: 16\n"
                "  lora_dropout: 0.1\n"
                "  beta1: 0.85\n"
                "  beta2: 0.85\n"
                "  target_modules: [c_attn]\n"
                "  task_type: causal_lm\n")
    if method == "vera":
        # Note: d_initial=0.1 is customary for VeRA on GPT-2 NLG
        return ("method_hyperparams:\n"
                "  r: 256\n"
                "  d_initial: 0.1\n"
                "  vera_dropout: 0.0\n"
                "  target_modules: [c_attn]\n"
                "  task_type: causal_lm\n")
    if method == "full_ft":
        return "# full_ft has no adapter hyperparams\nmethod_hyperparams: {}\n"
    if method == "vanilla_fourierft":
        return ("method_hyperparams:\n"
                "  n_frequency: 1000\n"
                "  scaling: 150.0\n"
                "  init_weights: true\n"
                "  random_loc_seed: 0\n"
                "  target_modules: [c_attn]\n")
    if method == "random_uniform":
        return ("method_hyperparams:\n"
                "  n_frequency: 1000\n"
                "  scaling: 150.0\n"
                "  init_weights: true\n"
                "  random_loc_seed: 0\n"
                "  target_modules: [c_attn]\n")
    if method == "gaussian_bandpass":
        return ("method_hyperparams:\n"
                "  n_frequency: 1000\n"
                "  scaling: 150.0\n"
                "  init_weights: true\n"
                "  random_loc_seed: 0\n"
                "  target_modules: [c_attn]\n"
                "  band_low: 0.1\n"
                "  band_high: 0.4\n")
    if method.startswith("heufouft_"):
        kind = method.split("_", 1)[1]
        return (f"method_hyperparams:\n"
                f"  n_frequency: 1000\n"
                f"  scaling: 150.0\n"
                f"  init_weights: true\n"
                f"  random_loc_seed: 0\n"
                f"  target_modules: [c_attn]\n"
                f"  search_kind: {kind}\n"
                f"  use_fisher_prior: true\n"
                f"  fisher_n_batches: 8\n"
                f"  use_real_search: false\n")  # The unified main table uses the simplified version (fair 48K-parameter comparison)
    if method == "foura":
        return ("method_hyperparams:\n"
                "  rank: 8\n"
                "  foura_alpha: 16.0\n"
                "  transform_type: dct\n"
                "  target_modules: [c_attn]\n"
                "  use_gate: false\n")
    raise ValueError(f"unknown method: {method}")


# Learning rates follow the FourierFT paper and common community settings
LR_MAP = {
    "lora": 2e-4, "dora": 2e-4, "adalora": 2e-4, "vera": 1e-2,
    "full_ft": 5e-5,
    "vanilla_fourierft": 1e-2,
    "random_uniform": 1e-2, "gaussian_bandpass": 1e-2,
    "heufouft_pso": 1e-2, "heufouft_ga_sa": 1e-2, "heufouft_cs": 1e-2,
    "foura": 2e-4,
}

def gen_unified_v3():
    methods = list(LR_MAP.keys())
    n = 0
    for task in ["webnlg", "e2e", "dart"]:
        info = TASK_INFO[task]
        for method in methods:
            content = PEFT_TEMPLATE.format(
                task=task, method=method,
                model_path=GPT2_MED_PATH,
                dataset=info["dataset"],
                max_length=info["max_length"],
                lr=LR_MAP[method],
                method_hyperparams_block=_hp_block(method),
            )
            path = UNIFIED_V3_DIR / f"gpt2_medium_{task}_{method}_unified_v3.yaml"
            path.write_text(content)
            n += 1
            print(f"  [unified-v3] {path.name}")
    return n


if __name__ == "__main__":
    print(f"[gen] writing to: {SOTA_V3_DIR}")
    n_sota = gen_sota_v3()
    print(f"[gen] SOTA-v3 done: {n_sota} files\n")

    print(f"[gen] writing to: {UNIFIED_V3_DIR}")
    n_uni = gen_unified_v3()
    print(f"[gen] unified-v3 done: {n_uni} files\n")

    print(f"[gen] TOTAL: {n_sota + n_uni} files")
