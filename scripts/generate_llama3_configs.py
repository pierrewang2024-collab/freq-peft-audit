#!/usr/bin/env python3
"""Batch-generate the Llama-3-8B x Alpaca configs (10 methods).

Output: experiments/configs/_llama3/llama3_8b_alpaca_<method>_llama3.yaml
Output: experiments/configs/_llama3/llama3_8b_alpaca_<method>_llama3.yaml
 The model.name points to the local Llama-3-8B path.

The model.name points to the local Llama-3-8B path.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments" / "configs" / "_llama3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Model path of Llama-3-8B (make sure it is available in the local cache first)
LLAMA3 = os.environ.get("LLAMA3_PATH",
    "local_models/meta-llama__Meta-Llama-3-8B")

TEMPLATE = """_inherit: ../_base.yaml
run_id_template: "L3_llama3_8b_alpaca_{method}_seed{{seed}}"
model:
  name: {model}
  family: llama
task:
  name: alpaca
  kind: nlg
  dataset: alpaca
  max_length: 512
method: {method}
training:
  lr: {lr}
  epochs: 2
  weight_decay: 0.01
  label_smoothing: 0.0
  max_grad_norm: 1.0
  warmup_steps: 100
  target_modules: [q_proj, k_proj, v_proj, o_proj]
batch_size: 2
grad_accum_steps: 8
gradient_checkpointing: true
bf16: true
fp16: false
max_eval_samples: 500
num_beams: 1
max_new_tokens: 128
{hp_block}"""


def hp(method):
    if method == "lora":
        return ("method_hyperparams:\n  r: 8\n  lora_alpha: 16\n  lora_dropout: 0.05\n"
                "  bias: none\n  target_modules: [q_proj, k_proj, v_proj, o_proj]\n"
                "  task_type: causal_lm\n")
    if method == "dora":
        return ("method_hyperparams:\n  r: 8\n  lora_alpha: 16\n  lora_dropout: 0.05\n"
                "  use_dora: true\n  target_modules: [q_proj, k_proj, v_proj, o_proj]\n"
                "  task_type: causal_lm\n")
    if method == "adalora":
        return ("method_hyperparams:\n  init_r: 12\n  target_r: 8\n  lora_alpha: 16\n"
                "  lora_dropout: 0.05\n  beta1: 0.85\n  beta2: 0.85\n"
                "  target_modules: [q_proj, k_proj, v_proj, o_proj]\n  task_type: causal_lm\n")
    if method == "vera":
        return ("method_hyperparams:\n  r: 256\n  d_initial: 0.1\n  vera_dropout: 0.0\n"
                "  target_modules: [q_proj, k_proj, v_proj, o_proj]\n  task_type: causal_lm\n")
    if method in ("vanilla_fourierft", "random_uniform"):
        return ("method_hyperparams:\n  n_frequency: 3000\n  scaling: 150.0\n"
                "  init_weights: true\n  random_loc_seed: 0\n"
                "  target_modules: [q_proj, k_proj, v_proj, o_proj]\n")
    if method.startswith("heufouft_"):
        kind = method.split("_", 1)[1]
        return (f"method_hyperparams:\n  n_frequency: 3000\n  scaling: 150.0\n"
                f"  init_weights: true\n  random_loc_seed: 0\n"
                f"  target_modules: [q_proj, k_proj, v_proj, o_proj]\n"
                f"  search_kind: {kind}\n  use_fisher_prior: true\n"
                f"  fisher_n_batches: 4\n  use_real_search: false\n")
    if method == "foura":
        return ("method_hyperparams:\n  rank: 8\n  foura_alpha: 16.0\n"
                "  transform_type: dct\n"
                "  target_modules: [q_proj, k_proj, v_proj, o_proj]\n"
                "  use_gate: false\n")
    raise ValueError(method)


# Llama-3-8B is 22x larger than GPT-2, so the lr must be reduced accordingly
LR = {
    "lora": 1e-4, "dora": 1e-4, "adalora": 1e-4, "vera": 5e-3,
    "vanilla_fourierft": 5e-3, "random_uniform": 5e-3,
    "heufouft_pso": 5e-3, "heufouft_ga_sa": 5e-3, "heufouft_cs": 5e-3,
    "foura": 1e-4,
}

n = 0
for method in LR.keys():
    path = OUT_DIR / f"llama3_8b_alpaca_{method}_llama3.yaml"
    path.write_text(TEMPLATE.format(method=method, model=LLAMA3,
                                     lr=LR[method], hp_block=hp(method)))
    n += 1
    print(f"[ok] {path.name}")
print(f"\n[gen] {n} llama3 configs in {OUT_DIR}")
