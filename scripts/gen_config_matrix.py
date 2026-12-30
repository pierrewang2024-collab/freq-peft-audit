# ============================================================================
# File: scripts/gen_config_matrix.py
# Purpose: config-matrix generator; produces experiments/configs/<model>_<task>_<method>.yaml
# Purpose: config-matrix generator; produces experiments/configs/<model>_<task>_<method>.yaml
# Input: none (parameters are hard-coded in the script)
# Output: experiments/configs/*.yaml (about 2 x 7 x 11 = 154 files)
# Upstream dependencies: PyYAML (falls back to plain string concatenation if not installed)
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Generate the matrix of experiment configs."""
from __future__ import annotations

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
CFG_DIR = ROOT / "experiments" / "configs"
CFG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "gpt2_medium": {
        "model_name": "gpt2-medium",
        "model_family": "gpt2",
        "target_modules_lora_like": ["c_attn"],
        # The FourierFT paper reports 0.048M parameters for GPT-2-Medium on E2E; with n=1000 and 24 layers
        # this requires replacing 48 modules, i.e. c_attn + attn.c_proj per layer. Do not write a bare "c_proj",
        # which would also match mlp.c_proj and give 0.072M parameters, deviating from the paper's setting.
        "target_modules_fourier_like": ["c_attn", "attn.c_proj"],
        "lr": 2.0e-4,
        # The appendix of the FourierFT paper uses lr=2E-2, alpha=300,
        # The FourierFT appendix uses lr=2E-2, alpha=300, batch size=128, label smoothing=0.1, and epochs=5 (about 26,000 steps) for GPT-2-Medium + E2E.
        # The effective batch of this project's NLG pipeline is batch_size(8) * grad_accum(1) = 8; a linear batch scaling to
        # 2E-2 * 8/128 = 1.25E-3 was tried first, but within a 200-step smoke test spec_norm only grew to ~2 and ΔW stayed at ~7e-4,
        # so the model remained in the "prompt-only stage" and could not generate (outputs of ***/---). The lr is therefore set to
        # 1E-2, the same order of magnitude as the paper (half of 2E-2, leaving a 2x safety margin); this assumes that the
        # collator in data_loaders has been fixed first: DataCollatorForLanguageModeling(mlm=False) used to
        # overwrite the -100 mask of the prompt, so that at lr=2E-2 the model learned the prompt as a target and diverged.
        # NLU keeps the lr 1E-2 of the original matrix configuration.
        "fourier_lr_nlg": 1.0e-2,
        "fourier_lr_nlu": 1.0e-2,
        "fourier_scaling_nlg": 300.0,
        "fourier_label_smoothing_nlg": 0.1,
        "epochs_nlg": 5,
        "epochs_nlu": 10,
        "n_frequency": 1000,
    },
    "llama3_8b": {
        "model_name": "meta-llama/Meta-Llama-3-8B",
        "model_family": "llama",
        "target_modules_lora_like": ["q_proj", "v_proj"],
        "target_modules_fourier_like": ["q_proj", "v_proj"],
        "lr": 1.0e-4,
        "fourier_lr": 5.0e-3,
        "epochs_nlg": 3,
        "epochs_nlu": 5,
        "n_frequency": 3000,
    },
}

TASKS = {
    # NLG
    "e2e":     {"kind": "nlg", "dataset": "e2e_nlg",  "max_length": 128},
    "webnlg":  {"kind": "nlg", "dataset": "web_nlg",  "max_length": 192},
    "dart":    {"kind": "nlg", "dataset": "dart",     "max_length": 192},
    # NLU (GLUE subset)
    "sst2":    {"kind": "nlu", "dataset": "glue/sst2",  "max_length": 128, "num_labels": 2},
    "mnli":    {"kind": "nlu", "dataset": "glue/mnli",  "max_length": 128, "num_labels": 3},
    "qnli":    {"kind": "nlu", "dataset": "glue/qnli",  "max_length": 128, "num_labels": 2},
    "rte":     {"kind": "nlu", "dataset": "glue/rte",   "max_length": 128, "num_labels": 2},
}

# 11 methods (8 baselines + 3 HeuFouFT variants)
METHODS = [
    # the 8 baselines
    "full_ft", "lora", "dora", "vera", "adalora",
    "vanilla_fourierft", "loca", "foura",
    # The three HeuFouFT variants (shared FourierFT parameters, distinguished by search_kind)
    "heufouft_ga_sa", "heufouft_pso", "heufouft_cs",
]


def _yaml_dump(d, indent=0):
    """Minimal yaml dumper, to avoid a hard dependency on PyYAML."""
    out = []
    pad = "  " * indent
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (dict, list)):
                out.append(f"{pad}{k}:")
                out.append(_yaml_dump(v, indent + 1))
            else:
                out.append(f"{pad}{k}: {_scalar(v)}")
    elif isinstance(d, list):
        for v in d:
            if isinstance(v, (dict, list)):
                out.append(f"{pad}-")
                out.append(_yaml_dump(v, indent + 1))
            else:
                out.append(f"{pad}- {_scalar(v)}")
    return "\n".join(filter(None, out))


def _scalar(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v)
    if any(ch in s for ch in [":", "#", "{", "}", "[", "]", ",", "&", "*", "!"]):
        return f'"{s}"'
    return s


def make_cfg(model_key: str, task_key: str, method: str) -> dict:
    M = MODELS[model_key]
    T = TASKS[task_key]
    epochs = M["epochs_nlg"] if T["kind"] == "nlg" else M["epochs_nlu"]
    is_fourier = method in ("vanilla_fourierft", "random_uniform", "gaussian_bandpass",
                             "heufouft_ga_sa", "heufouft_pso", "heufouft_cs")
    target_modules = (M["target_modules_fourier_like"] if is_fourier
                      else M["target_modules_lora_like"])
    if is_fourier:
        lr_key = "fourier_lr_nlg" if T["kind"] == "nlg" else "fourier_lr_nlu"
        lr = M.get(lr_key, M.get("fourier_lr", M["lr"]))
    else:
        lr = M["lr"]
    fourier_scaling = M.get("fourier_scaling_nlg", 150.0) if is_fourier and T["kind"] == "nlg" else 150.0
    label_smoothing = M.get("fourier_label_smoothing_nlg") if is_fourier and T["kind"] == "nlg" else None

    cfg = {
        "_inherit": "_base.yaml",
        "run_id_template": f"{model_key}_{task_key}_{method}_seed{{seed}}",
        "model": {
            "name": M["model_name"],
            "family": M["model_family"],
        },
        "task": {
            "name": task_key,
            "kind": T["kind"],
            "dataset": T["dataset"],
            "max_length": T["max_length"],
        },
        "method": method,
        "training": {
            "lr": lr,
            "epochs": epochs,
            "target_modules": target_modules,
        },
        "method_hyperparams": _method_hyperparams(method, M, target_modules, scaling=fourier_scaling),
    }
    if label_smoothing is not None:
        cfg["training"]["label_smoothing"] = label_smoothing
    if T["kind"] == "nlu":
        cfg["task"]["num_labels"] = T["num_labels"]
    return cfg


def _method_hyperparams(method: str, M: dict, target_modules: list, scaling: float = 150.0) -> dict:
    n_freq = M["n_frequency"]
    if method == "full_ft":
        return {}
    if method == "lora":
        return {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "bias": "none",
                "target_modules": target_modules}
    if method == "dora":
        return {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "bias": "none",
                "target_modules": target_modules}
    if method == "vera":
        return {"r": 256, "vera_dropout": 0.0, "d_initial": 0.1, "save_projection": True,
                "bias": "none", "target_modules": target_modules}
    if method == "adalora":
        return {"init_r": 12, "target_r": 8, "beta1": 0.85, "beta2": 0.85,
                "tinit": 200, "tfinal": 1000, "deltaT": 10,
                "lora_alpha": 32, "lora_dropout": 0.0, "bias": "none",
                "target_modules": target_modules}
    if method in ("vanilla_fourierft", "random_uniform"):
        return {"n_frequency": n_freq, "scaling": scaling,
                "random_loc_seed": 0 if method == "vanilla_fourierft" else 999,
                "target_modules": target_modules,
                "init_weights": True}
    if method == "gaussian_bandpass":
        return {"n_frequency": n_freq, "scaling": scaling, "sigma_ratio": 0.15,
                "band_radius_ratio": 0.30, "target_modules": target_modules,
                "init_weights": True}
    if method == "loca":
        return {"rank": 8, "freq_budget": n_freq, "target_modules": target_modules}
    if method == "foura":
        return {"r": 8, "n_frequency": n_freq, "target_modules": target_modules}
    if method.startswith("heufouft_"):
        search_kind = method.replace("heufouft_", "")  # ga_sa / pso / cs
        return {
            "n_frequency": n_freq, "scaling": scaling,
            "target_modules": target_modules,
            "search_kind": search_kind,
            "init_weights": True,
            "n_iter": 30,
            "pop_size": 12,
            "max_steps_fitness": 150,
            "use_fisher_prior": True,
            "fisher_n_batches": 8,
        }
    raise ValueError(method)


def main():
    n_total = 0
    for model_key in MODELS:
        for task_key in TASKS:
            for method in METHODS:
                cfg = make_cfg(model_key, task_key, method)
                fn = CFG_DIR / f"{model_key}_{task_key}_{method}.yaml"
                fn.write_text("# ----- auto-generated by scripts/gen_config_matrix.py -----\n"
                              + _yaml_dump(cfg) + "\n")
                n_total += 1
    print(f"[OK] wrote {n_total} yaml files to {CFG_DIR}")


if __name__ == "__main__":
    main()
